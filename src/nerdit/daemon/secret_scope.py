"""Authorize and write a service's secret scope, with or without a row.

A name with no `jobs` row is authorized through its `secret_claims` row: the
first write mints a claim for the caller, and every later access is judged
against it exactly as `require_owner_or_admin` judges a row. The claim is
consumed by the row insert (`reserve_service_for_token`) and dropped by a
delete-all. The daemon-reserved shared keys (F48) are judged here too. Every
message here is value-free by construction.
"""

from __future__ import annotations

import asyncio
import contextlib
import tomllib
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request

from nerdit.config.project import SECRET_REF_RE, rewrite_vars_ref, shared_secret_keys_for
from nerdit.core.jobconfig import parse_job_config
from nerdit.core.project_identity import DEFAULT_SERVICE, PRODUCTION, service_label
from nerdit.core.secrets import (
    SHARED_SCOPE,
    InvalidSecretKey,
    InvalidSecretValue,
    InvalidServiceName,
    SecretDecryptError,
    SecretManager,
    project_storage_name,
    validate_secret_items,
)
from nerdit.core.workspaces import settled_to_thread
from nerdit.daemon.audit import audit_params
from nerdit.daemon.auth import (
    Principal,
    _owns,
    _scope_denial,
    current_principal,
    may_manage_job,
    owner_denial,
    require_owner_or_admin,
    require_project_owner_or_admin,
    require_role,
    require_service_scope,
)
from nerdit.daemon.errors import NerditError
from nerdit.daemon.project_delegation import delegation_denial, require_project_selector
from nerdit.db.models import JobKind, Project, TokenRole
from nerdit.db.queries import (
    ProjectExists,
    Queries,
    ServiceNameClaimed,
    ServiceNameComposed,
    ServiceNameTaken,
)
from nerdit.db.rows import Job
from nerdit.utils.names import DNS_LABEL_RE

if TYPE_CHECKING:
    from nerdit.config.store import ConfigStore

# User-facing name of the shared (global) secrets scope. Translated to the
# internal storage name (`SHARED_SCOPE`); a service can never take this name
# (`service.reserved_name` on create/deploy).
_SHARED_PUBLIC = "shared"


def secret_manager(request: Request) -> SecretManager:
    """The daemon's `SecretManager`, or a structured 500 when unwired."""
    mgr = getattr(request.app.state, "secret_manager", None)
    if mgr is None:  # pragma: no cover - always wired in the daemon
        raise NerditError(500, "internal", "Secret manager is not configured.")
    return mgr


def variable_write_lock(app: FastAPI) -> asyncio.Lock:
    """The one lock every (flag row, secrets file) pair is written under (D-P40-1).

    `_write_variables` orders flag and file so a CRASH fails safe; only a lock
    makes that order hold against a second writer (a plain and a secret set of
    one key interleaving to file=secret, flag=plain) or a backup snapshotting
    the two stores either side of a flip. Lives on `app.state`, not the module:
    an `asyncio.Lock` binds to the first loop it is contended on.
    """
    # ponytail: one global lock; per-project locks if write throughput ever matters.
    lock = getattr(app.state, "variable_write_lock", None)
    if lock is None:
        lock = app.state.variable_write_lock = asyncio.Lock()
    return lock


def secret_call(fn, *args):
    """Run a SecretManager operation, mapping its errors to the envelope.

    Every CRUD handler reaches `load()` internally (set/delete merge the
    existing file), so a corrupt or wrong-key `.enc` can surface anywhere —
    the structured 500 keeps the kid-bearing restore hint reaching the caller
    instead of a bare Starlette 500. Messages are hygienic by construction
    (paths, service names and kids only).
    """
    try:
        return fn(*args)
    except InvalidServiceName as exc:
        raise NerditError(422, "secret.invalid_service", str(exc)) from exc
    except InvalidSecretKey as exc:
        raise NerditError(
            422,
            "secret.invalid_key",
            str(exc),
            hint="Key names are env-var names: letters, digits and '_', not starting with a digit.",
        ) from exc
    except InvalidSecretValue as exc:
        raise NerditError(
            422,
            "secret.invalid_value",
            str(exc),
            hint="Values may not contain NUL or control characters (tab/newline/CR are allowed).",
        ) from exc
    except SecretDecryptError as exc:
        raise NerditError(500, "secret.decrypt_failed", str(exc)) from exc


async def secret_io(fn, *args):
    """`secret_call` off the loop, settled before the caller's lock releases.

    SecretManager I/O takes an RLock that a key rotation or a backup can hold
    for minutes; on the loop it would freeze the daemon, and an unsettled
    worker could still write after `variable_write_lock` is released.
    """
    return await settled_to_thread(secret_call, fn, *args)


def storage_name(service: str) -> str:
    """Translate the user-facing `shared` scope to its internal storage name."""
    return SHARED_SCOPE if service == _SHARED_PUBLIC else service


def guard_name(service: str) -> None:
    """422 on a name that is not a DNS label (before any lookup)."""
    if not DNS_LABEL_RE.fullmatch(service):
        raise NerditError(
            422,
            "secret.invalid_service",
            f"Invalid service name '{service}'.",
            hint="Service names are DNS labels (lowercase, digits, '-').",
        )


def name_claimed_error(name: str) -> NerditError:
    """The 409 a fresh row meets when another token's secrets or data reserve the name."""
    return NerditError(
        409,
        "service.name_claimed",
        f"Service name '{name}' is reserved by another token whose secrets or data survive.",
        hint=(
            "Ask that token's owner to deploy, or an admin to remove the claim with "
            f"`nerdit secrets rm {name}` (and `nerdit gc --include-orphan-data` "
            "when its data directory survives)."
        ),
    )


def composed_name_error(name: str) -> NerditError:
    """The 422 a non-admin NEW legacy name holding `--` meets (F75).

    `--` separates a declared service's label (`<service>--<project>`), so the
    name would squat a label of another token's project.
    """
    return NerditError(
        422,
        "service.name_composed",
        f"Service name '{name}' contains '--', which is reserved for project service "
        "labels (<service>--<project>).",
        hint=(
            "Pick a name without '--', or declare the service inside its project "
            "(nerdit.toml [project]/[services])."
        ),
    )


def project_owned_error(name: str) -> NerditError:
    """The 409 a fresh row meets when another token owns the project it would join.

    D-P40-5 rule 1, the sibling of `name_claimed_error`: value-free, it
    names the project and the release command, never the owner.
    """
    return NerditError(
        409,
        "project.owned",
        f"Project '{name}' belongs to another token.",
        hint=(
            "Ask that project's owner, or an admin, to release it with "
            f"`nerdit projects delete {name}`."
        ),
    )


async def claim_owned_by_caller(request: Request, name: str) -> bool:
    """Whether a claim on `name` exists and belongs to the caller (or the caller is admin)."""
    claim = await request.app.state.queries.get_secret_claim(name)
    if claim is None:
        return False
    principal = current_principal(request)
    return principal.is_admin or _owns(principal, claim.token_id)


def project_owned_by_caller(request: Request, project: Project | None) -> bool:
    """Whether `project` exists and belongs to the caller (or the caller is admin).

    The `claim_owned_by_caller` posture one scope up: this is the
    `include_project` gate of `core.variables.load_scoped` on caller-driven
    paths. A NULL-owner project is admin-only.
    """
    if project is None:
        return False
    principal = current_principal(request)
    return (principal.project_id is None or principal.project_id == project.id) and (
        principal.is_admin or _owns(principal, project.submitted_by_token)
    )


async def reject_foreign_claim(request: Request, name: str, *, declared: bool = False) -> None:
    """Pre-ingress fast path: refuse a reserved name before an upload or clone is spent.

    A legacy name holding `--` is the 422 `service.name_composed` (F75);
    `declared` marks a label composed inside a project the caller already
    judged (apply, a join). Then the secrets claim, then the project NAMED
    after the label (for a composed label that is a foreign implicit project
    literally so named, never the project it joins -- `apply_project` judges
    that one itself), in the order `reserve_service_for_token` judges them.
    An optimization only — the reserve transaction re-checks all three and is
    the security boundary.
    """
    principal = current_principal(request)
    if principal.is_admin:
        return
    if not declared and "--" in name:
        raise composed_name_error(name)
    queries = request.app.state.queries
    claim = await queries.get_secret_claim(name)
    if claim is not None and not _owns(principal, claim.token_id):
        raise name_claimed_error(name)
    project = await queries.get_project_by_name(name)
    if project is not None and not _owns(principal, project.submitted_by_token):
        raise project_owned_error(name)


def require_machine_writer(
    request: Request, *, mint: bool, target: str = _SHARED_PUBLIC
) -> Principal:
    """Gate a write that reaches every workload: `mint` admits an unscoped submitter, else admin.

    A shared value or an AI gateway alias reaches every workload, so only a
    principal whose authority spans the machine may write it: admin, or an
    UNSCOPED submitter (the node-link tunnel). A service- or project-scoped
    token stays inside its scope and gets the scope envelope naming `target`.
    """
    principal = require_role(request, *((TokenRole.submitter,) if mint else ()), TokenRole.admin)
    if principal.role != TokenRole.admin and (
        principal.scope_services is not None or principal.project_id is not None
    ):
        raise _scope_denial(principal, target)
    return principal


async def authorize_secret_scope(
    request: Request,
    service: str,
    *,
    write: bool,
    mint: bool = False,
    project: str | None = None,
) -> None:
    """Authorize secret access on `service`, checking scope before any lookup.

    A row is judged by `require_owner_or_admin`. A rowless name is judged by
    its claim: the caller's (or an admin) passes; another token's is the same
    403 as a foreign row. With no claim, a set (`mint=True`) reserves the name
    for the caller — unless an orphan secrets file is present, which a non-admin
    may not adopt (409 `secret.orphaned_scope`) — and a read or delete is a
    404 for non-admins. `write` is the mutation gate on `shared`, which skips
    row lookup: a set (`mint`) takes submitter or admin (0.8.4, D-P31-5: a
    shared value is what every deploy already receives, and a hosted box's
    console writes its AI gateway keys here through the submitter-capped
    tunnel), a delete removes what other apps use and stays admin, any
    authenticated caller reads names; refuse all shared operations if a legacy
    service owns that name.

    Raises:
        ServiceNameComposed: A label-only (`project=None`) non-admin mint of a
            NEW `--` name (F75); `set_secret_values` maps it to the 422.
    """
    guard_name(service)
    if service == _SHARED_PUBLIC:
        if getattr(request.app.state, "shared_scope_blocked", False):
            raise NerditError(
                409,
                "secret.shared_unavailable",
                "A service named 'shared' predates the reserved shared scope; "
                "shared-scope secrets are disabled.",
                hint="Rename or delete that service, then restart the daemon.",
            )
        if write:
            require_machine_writer(request, mint=mint)
        return
    # `/secrets/{service}` passes no `project` (label-only); the variables
    # routes pass the project they already judged (D-P40-7).
    require_service_scope(request, service, project=project)
    queries = request.app.state.queries
    existing = await queries.get_service_by_name(service)
    if existing is not None:
        require_owner_or_admin(request, existing)
        return
    principal = current_principal(request)
    claim = await queries.get_secret_claim(service)
    if claim is not None:
        # A NULL claimant is admin-only, like a NULL-owner row; the denial is
        # the row's envelope, so "claimed, not deployed" is no oracle.
        if principal.is_admin or _owns(principal, claim.token_id):
            return
        raise owner_denial()
    if not mint:
        if principal.is_admin:
            return
        raise NerditError(
            404,
            "not_found",
            f"No service '{service}'.",
            hint=f"Set a secret first with `nerdit secrets set {service} KEY=...`, "
            "or deploy the service.",
        )
    # A leftover file from a deleted service (predating claims, or purged without
    # `secrets`) must not be adopted by a stranger: its values would launch
    # with their fresh deploy.
    if not principal.is_admin and await secret_io(secret_manager(request).exists, service):
        # The file may be a concurrent same-token write rather than an orphan:
        # the claim read above can predate its mint.
        if await _landed_is_callers(request, principal, service):
            return
        raise NerditError(
            409,
            "secret.orphaned_scope",
            f"An earlier service's secrets remain for '{service}'.",
            hint=f"An admin can remove them with `nerdit secrets rm {service}`.",
        )
    # The mint refuses a claim OR a row that landed after the reads above, in
    # one statement under the write lock (an admin bypasses the claim anyway).
    # A `project` means the label is composed inside it (D-P40-7), so its
    # `--` is no F75 squat; label-only, the mint raises `ServiceNameComposed`.
    won = await queries.mint_secret_claim(
        service, principal.token_id, admin=principal.is_admin, declared=project is not None
    )
    if won:
        request.state.audit_params = audit_params(
            {**getattr(request.state, "audit_params", {}), "claimed": True}
        )
        return
    if not principal.is_admin and not await _landed_is_callers(request, principal, service):
        raise owner_denial()


async def _landed_is_callers(request: Request, principal: Principal, service: str) -> bool:
    """Re-judge a name that gained a row, a claim or a foreign project during this request.

    A same-token concurrent write (a retrying agent, two parallel `nerdit
    secrets set`) must merge, not be refused as foreign: a row is judged by
    `require_owner_or_admin`, a claim by the claim rule, and nothing landed
    (the loser of a claim that was deleted again) is `False` — fail closed.
    A `projects` row of that name owned by another token (D-P40-5 rule 2 —
    the mint's own predicate refused it) is the same 403 as a foreign
    claim, so a stranger cannot tell "claimed" from "project reserved".
    """
    queries = request.app.state.queries
    existing = await queries.get_service_by_name(service)
    if existing is not None:
        require_owner_or_admin(request, existing)
        return True
    project = await queries.get_project_by_name(service)
    if project is not None and not _owns(principal, project.submitted_by_token):
        raise owner_denial()
    claim = await queries.get_secret_claim(service)
    if claim is None:
        return False
    if _owns(principal, claim.token_id):
        return True
    raise owner_denial()


async def set_secret_values(
    request: Request, service: str, values: dict[str, str], *, project: str | None = None
) -> list[str]:
    """Validate, authorize (minting a claim on a rowless name) and merge `values`.

    Returns the resulting key names. Validation runs before authorization so a
    bad item never mints a claim. `project` widens the scope check to the project
    the caller already judged (a join, D-P40-7); the secrets route passes none.
    """
    secret_call(validate_secret_items, values)
    # Authorize INSIDE the lock: a verdict reached while waiting (a backup holds
    # it for minutes) could outlive the claim it judged — the owner deletes the
    # scope, a stranger claims the name, and the stale write lands in their file.
    async with variable_write_lock(request.app):
        try:
            await authorize_secret_scope(request, service, write=True, mint=True, project=project)
        except ServiceNameComposed as exc:  # a NEW label-only `--` name (F75)
            raise composed_name_error(service) from exc
        await demote_flags(request, service, values)
        return await secret_io(secret_manager(request).set, storage_name(service), values)


async def demote_flags(request: Request, service: str, keys: Iterable[str]) -> None:
    """Flag `keys` secret before a secret-only write to a label's file lands (D-P40-1).

    `/secrets` and the database credential mint only ever write secrets, so a
    key the variables API once flagged plain must stop being listable BEFORE
    its new value is on disk: flag first, then file, the secret half of
    `_write_variables`' order. Call it under `variable_write_lock`.
    """
    if service == _SHARED_PUBLIC:
        return
    queries = request.app.state.queries
    row = await queries.get_service_by_name(service)
    project_id = row.project_id if row is not None else None
    scope = (row.service if row is not None else None) or DEFAULT_SERVICE
    if project_id is None:
        # Rowless, or a model/database row (never project-stamped): the only
        # flags such a label can carry were written through the project of the
        # same NAME as its `web` label (label == project) -
        # `require_service_in_project` admits no other unstamped label.
        project = await queries.get_project_by_name(service)
        project_id, scope = (project.id if project is not None else None), DEFAULT_SERVICE
    if project_id is not None:
        await queries.upsert_variable_flags(project_id, scope, keys, False)


# --- Variables: the same store one noun up, plus a plain/secret flag ---


def name_taken_error(name: str) -> NerditError:
    """The 409 `create_project` meets when a foreign model/database row holds the label."""
    return NerditError(
        409,
        "service.name_taken",
        f"A service named '{name}' already exists.",
        hint="Choose a different name, or ask that service's owner (or an admin) to remove it.",
    )


def seat_taken_error(name: str) -> NerditError:
    """The 409 a join (deploy_into_project_v1) meets when the composed label already has a row."""
    return NerditError(
        409,
        "service.name_taken",
        f"A service named '{name}' already exists.",
        hint=f"Update it with `nerdit services redeploy {name}`, or pick another service name.",
    )


async def create_project_for_caller(request: Request, name: str) -> Project:
    """Create project `name` for the caller, mapping the D-P40-5 rule-3 refusals.

    Shared by `POST /projects`, a variable set on an absent project and a
    workspace's first write, so all refuse a foreign claim or row with one
    envelope. The owner is the caller's token and `admin` comes from the real
    principal.

    Raises:
        ProjectExists: Left to the caller; a create 409s, a variable set re-judges the row.
        NerditError: 409 `service.name_claimed` / `service.name_taken`, 422
            `service.name_composed`.
    """
    principal = current_principal(request)
    try:
        return await request.app.state.queries.create_project(
            name, principal.token_id, admin=principal.is_admin
        )
    except ServiceNameComposed as exc:
        raise composed_name_error(name) from exc
    except ServiceNameClaimed as exc:
        raise name_claimed_error(name) from exc
    except ServiceNameTaken as exc:
        raise name_taken_error(name) from exc


async def judge_project(request: Request, name: str) -> Project | None:
    """Scope before any lookup, then the owner gate on an existing project.

    Returns the row (the caller's, or any for an admin) or `None` when absent.
    A foreign project is the one `owner_denial` 403, judged on
    `projects.submitted_by_token` (NULL owner admin-only), never the actor.
    """
    project = await lookup_project(request, name)
    if project is not None:
        require_project_owner_or_admin(request, project)
    return project


async def lookup_project(request: Request, ident: str) -> Project | None:
    """Resolve a name or immutable ID, preserving name scopes and refusing retired IDs.

    Names may be created by write callers. IDs may only address an existing
    row: never translate an absent ID into a name or recreate its old name.
    """
    require_project_selector(request, ident)
    queries = request.app.state.queries
    if ident.startswith("prj_"):
        project = await queries.get_project(ident)
        if project is None:
            raise NerditError(404, "not_found", f"No project '{ident}'.")
        require_service_scope(request, project.name, display_name=ident)
        return project
    require_service_scope(request, ident)
    return await queries.get_project_by_name(ident)


async def project_for_write(request: Request, name: str, project: Project | None) -> Project:
    """The judged project, created for the caller when absent (D-P40-5 rule 3)."""
    if project is not None:
        return project
    try:
        return await create_project_for_caller(request, name)
    except ProjectExists:
        # Lost a create race: judge whoever won exactly like a row found up front.
        landed = await judge_project(request, name)
        if landed is None:
            raise owner_denial() from None  # created and deleted again: fail closed
        return landed


async def _write_variables(
    request: Request,
    project_id: str,
    service: str | None,
    storage: str,
    values: dict[str, str],
    plain: bool,
) -> list[str]:
    """Write one scope's values and flags in the order that fails safe (D-P40-1).

    `list_variables` shows a value only while its flag row says plain, so the
    flag must say secret whenever the file may hold a secret. A secret write
    therefore lands its flag FIRST (a crash leaves the old plain value hidden);
    a plain write lands the file FIRST (a crash leaves the new plain value
    hidden, never the old secret shown). Setting a key flips its flag.
    """
    queries = request.app.state.queries
    # The order below only fails safe against a crash; the caller's
    # `variable_write_lock` (held from its authorization on) is what makes it
    # hold against a concurrent writer of the opposite flag.
    if not plain:
        await queries.upsert_variable_flags(project_id, service, values, False)
    keys = await secret_io(secret_manager(request).set, storage, values)
    if plain:
        await queries.upsert_variable_flags(project_id, service, values, True)
    return keys


async def require_service_in_project(
    request: Request, row: Project | None, project: str, service: str, label: str
) -> None:
    """404 unless `label` is the project's `web` label or a row inside the judged project.

    A composed label (`api--asso`) is only addressable through a row that maps
    it back to this project: a legacy service literally named like one belongs
    to its own implicit project, and a rowless one has no mapping at all.
    Runs after `judge_project`, so the caller already passed scope and owner.
    A model/database row named like the project is NOT its `web` service (its
    `project_id` is NULL): its file holds a minted credential, which must never
    become addressable - and so listable - as a project variable.
    """
    svc = await request.app.state.queries.get_service_by_name(label)
    if label == project and svc is None:
        if current_principal(request).project_id is not None:
            raise delegation_denial()
        return
    if svc is None or row is None or svc.project_id != row.id:
        # ponytail: no variables on a composed label before its first deploy
        # (`demote_flags` could not map a rowless one back to its flags).
        # `apply_project` creates the composed row, after which the
        # label is addressable; a service that NEEDS a service-scope value at
        # first launch takes it at project scope, or is applied once first.
        # Lifting it means a label -> (project, service) map for rowless labels.
        raise NerditError(
            404,
            "not_found",
            f"No service '{service}' in project '{project}'.",
            hint="Deploy the service first, or set the variable at project scope.",
        )


async def set_project_values(
    request: Request,
    project: str,
    values: dict[str, str],
    plain: bool,
    *,
    check_new_name: Callable[[str], None],
) -> tuple[str, list[str]]:
    """Validate, authorize and merge `values` into a project's own scope.

    Scope, then the row: its owner or an admin, else the row 403; an absent
    project is created for the caller. Never touches `_shared` or a label.

    Args:
        request: The caller's request.
        project: The project name or immutable ID.
        values: `{KEY: value}`; never logged, audited or returned.
        plain: Whether the owner may read the values back.
        check_new_name: Raises the 422 for a name that may not become a project.

    Returns:
        The canonical project name and the scope's resulting key names.
    """
    secret_call(validate_secret_items, values)
    async with variable_write_lock(request.app):  # verdict and write are one section
        row = await judge_project(request, project)
        if row is None:
            check_new_name(project)  # grammar + reserved names bind only where a NEW name enters
        row = await project_for_write(request, project, row)
        keys = await _write_variables(
            request, row.id, None, project_storage_name(row.id), values, plain
        )
        return row.name, keys


async def set_service_values(
    request: Request,
    project: str,
    service: str,
    values: dict[str, str],
    plain: bool,
    *,
    check_new_name: Callable[[str], None],
) -> tuple[str, list[str]]:
    """Validate, authorize and merge `values` into one service's scope.

    The label runs the whole `authorize_secret_scope` chain `POST /secrets`
    runs (guard, scope, row owner, claim, mint, orphan 409), so a rowless label
    mints the claim. The project is judged FIRST: the claim rule alone
    cannot see that a composed label sits inside another token's project.

    Args:
        request: The caller's request.
        project: The project name or immutable ID.
        service: The service name inside the project; the route has already
            proven `service_label(project, production, service)` composes.
        values: `{KEY: value}`; never logged, audited or returned.
        plain: Whether the owner may read the values back.
        check_new_name: Raises the 422 for a name that may not become a project.

    Returns:
        The canonical project name and the scope's resulting key names.
    """
    secret_call(validate_secret_items, values)
    async with variable_write_lock(request.app):  # verdict and write are one section
        row = await judge_project(request, project)
        project = row.name if row is not None else project
        label = service_label(project, PRODUCTION, service)
        if row is None:
            check_new_name(project)  # before the mint: a refused name must not leave a claim
        await require_service_in_project(request, row, project, service, label)
        await authorize_secret_scope(request, label, write=True, mint=True, project=project)
        row = await project_for_write(request, project, row)
        keys = await _write_variables(request, row.id, service, label, values, plain)
        return row.name, keys


async def service_scope_readable(
    request: Request, label: str, *, project: str | None = None
) -> bool:
    """Whether the caller may read `label`'s scope: the `/secrets` read rule, quiet on absence.

    A foreign row or claim stays the 403; a rowless, unclaimed label (a 404 on
    `/secrets`) is simply not read, so an orphan file is never listed to a
    non-admin.
    """
    try:
        await authorize_secret_scope(request, label, write=False, project=project)
    except NerditError as exc:
        if exc.status_code == 404:
            return False
        raise
    return True


# --- Daemon-reserved shared keys (F48) ----------------------------------------
#
# A shared key the daemon consumes itself is reserved: no app-side surface may
# reference it (422 `secret.reserved_for_daemon`) and no daemon-side surface may
# take a key an app already references (409 `secret.in_use_by_app`). Models'
# HF_TOKEN goes to a model container, not the daemon, and `[hooks.*]` secrets
# never reach a container: both stay outside the two sets.

_RESERVED_BY = "an AI gateway alias, a notification target or a git token_ref"


def shared_ref_key(value: object) -> str | None:
    """The KEY of a `${secrets.shared.KEY}` (or `${vars.shared.KEY}`) reference, else None."""
    match = SECRET_REF_RE.fullmatch(rewrite_vars_ref(str(value or "")) or "")
    return match[2] if match and match[1] else None


def notification_shared_keys(section: object) -> set[str]:
    """Shared keys a `[notifications]` table names in its targets' refs."""
    targets = section.get("targets") if isinstance(section, dict) else None
    return {
        key
        for target in (targets if isinstance(targets, list) else ())
        if isinstance(target, dict)
        for field in ("secret_ref", "auth_header_ref")
        if (key := shared_ref_key(target.get(field)))
    }


def app_shared_keys(cfg: dict) -> set[str]:
    """Shared keys a stored app config hands its container or its edge.

    Env values, `[ai.*].api_key`, `[db.*].password` and `edge_auth.password`. A
    ref a scoped variable shadows still counts: the shadow can be deleted.
    """
    env = cfg.get("env")
    keys = {k for v in (env.values() if isinstance(env, dict) else ()) if (k := shared_ref_key(v))}
    keys.update(shared_secret_keys_for(cfg.get("ai"), ("api_key",)))
    keys.update(shared_secret_keys_for(cfg.get("db"), ("password",)))
    keys.update(shared_secret_keys_for({"edge": cfg.get("edge_auth")}, ("password",)))
    return keys


async def daemon_reserved_shared_keys(
    queries: Queries,
    settings: Any,
    store: ConfigStore | None = None,
    *,
    skip_owner: str | None = None,
) -> frozenset[str]:
    """Shared keys the daemon consumes: alias `api_key_ref`s, notification refs, git `token_ref`s.

    Notification refs come from the running `settings` and, given `store`, from
    the file a restart will load (every `[notifications]` change needs one); a
    file that no longer parses leaves the running ones, which the 409 mirror
    judged at their write. Every service row counts, stopped ones included.
    Aliases `skip_owner` owns do not count: that owner may delete them anyway.
    """
    # ponytail: two full scans per call (aliases, service rows); cache with
    # write-time invalidation if row counts ever make launches feel it.
    keys = {
        k
        for r in await queries.list_ai_routes()
        if skip_owner is None or r.owner_token_id != skip_owner
        if (k := shared_ref_key(r.api_key_ref))
    }
    keys |= notification_shared_keys(settings.notifications.model_dump())
    if store is not None:
        with contextlib.suppress(tomllib.TOMLDecodeError, OSError):
            keys |= notification_shared_keys(store.load_raw().get("notifications"))
    for job in await queries.list_jobs(kind=JobKind.service):
        source = parse_job_config(job).get("source")
        if isinstance(source, dict) and (k := shared_ref_key(source.get("token_ref"))):
            keys.add(k)
    return frozenset(keys)


async def app_referenced_shared_keys(queries: Queries) -> dict[str, list[Job]]:
    """Map each shared key some service row's config references to those rows (stopped included)."""
    users: dict[str, list[Job]] = {}
    for job in await queries.list_jobs(kind=JobKind.service):
        for key in app_shared_keys(parse_job_config(job)):
            users.setdefault(key, []).append(job)
    return users


async def reject_reserved_shared_refs(
    request: Request, keys: Iterable[str | None], *, skip_owner: str | None = None
) -> None:
    """Refuse an app-side reference (or a local server's) to a daemon-reserved shared key.

    Admin is not exempt here: the value would still enter a container.
    `skip_owner` as in `daemon_reserved_shared_keys`.

    Raises:
        NerditError: 422 `secret.reserved_for_daemon`, naming keys only.
    """
    wanted = {key for key in keys if key}
    if not wanted:
        return
    state = request.app.state
    reserved = await daemon_reserved_shared_keys(
        state.queries, state.settings, getattr(state, "config_store", None), skip_owner=skip_owner
    )
    if blocked := sorted(wanted & reserved):
        raise NerditError(
            422,
            "secret.reserved_for_daemon",
            f"${{secrets.shared.{blocked[0]}}} is used by the daemon ({_RESERVED_BY}); "
            "an app (or a non-admin's local server) may not receive it.",
            hint="Store a separate key for the app (`nerdit secrets set <app> KEY=...` or "
            "`nerdit secrets set --shared OTHER_KEY=...`) and reference that one.",
            keys=blocked,
        )


async def reject_app_referenced(request: Request, keys: Iterable[str | None]) -> None:
    """Refuse a daemon-side reference to a shared key an app already references.

    Names only the apps the caller may manage; the others are only counted.

    Raises:
        NerditError: 409 `secret.in_use_by_app`.
    """
    wanted = {key for key in keys if key}
    if not wanted:
        return
    users = await app_referenced_shared_keys(request.app.state.queries)
    hits = sorted(wanted & users.keys())
    if not hits:
        return
    jobs = users[hits[0]]
    apps = sorted(j.service_name for j in jobs if j.service_name and may_manage_job(request, j))
    raise NerditError(
        409,
        "secret.in_use_by_app",
        f"${{secrets.shared.{hits[0]}}} is referenced by {len(jobs)} app(s)"
        + (f" ({', '.join(apps)})" if apps else "")
        + ", so the daemon may not use it.",
        hint="Store a separate shared key for the daemon, or point the app(s) at their own "
        "key and redeploy them first.",
        apps=apps,
        app_count=len(jobs),
    )

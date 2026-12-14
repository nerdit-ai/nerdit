"""The machine AI gateway's control surface: aliases, virtual keys, usage, monthly limits.

The gateway itself is a separate listener (`core/ai_gateway`); these routes
only read and write its SQLite rows, so they answer while the gateway is off
(an agent configures aliases before an operator enables `[ai_gateway]`).

* Reads (any authenticated principal): the state view, the aliases, the key
  metadata and the usage aggregates. No view carries a secret value, a
  virtual key or its hash: an alias shows its `api_key_ref` (a name).
* The provider model list (`POST /ai-gateway/providers/models`) is gated like
  a write: it spends one provider call with a shared-scope key that never
  leaves the machine (the console's model picker).
  A POST so the ref travels in the body, not in access logs; it changes
  nothing, so no `Idempotency-Key`, but it is audited (host + ref name).
* Writes take admin or an UNSCOPED submitter (D-P31-5: a hosted box's tunnel
  principal is submitter-capped); an alias reaches every app, so a service- or
  project-scoped token gets the scope denial. An alias is owned by the token
  that created it: replacing or removing another token's alias needs admin.
  An alias from before ownership (NULL owner) stays writable by any such
  writer, and its next writer becomes its owner: a hosted box has no admin to
  rescue it. Daemon config stays admin. `PUT` needs an `Idempotency-Key`.
  Audit params carry the alias, provider, model, the base_url HOST and the
  ref name, never a value or a token id.
* Monthly token limits (D-BUD-3): raising or removing one takes admin or the
  cloud principal carrying `x-nerdit-cloud-control: ai-budget`; a submitter
  may only lower the limit in force on its own apps.
* `base_url` is the anti-SSRF gate: https to a host that resolves to public
  addresses only, or plain http to loopback / the models bridge (a local
  OpenAI-compatible server). A non-admin may only name a host in
  `[ai_gateway].allowed_provider_hosts` or a local server. Checked once, at
  write time: a stored alias is not re-checked when DNS or the list changes.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import socket
from typing import Literal
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field, StrictInt

from nerdit.config.project import AI_GATEWAY_ALIAS_HINT, AI_GATEWAY_ALIAS_RE, SECRET_REF_RE
from nerdit.config.settings import admin_tcp_port
from nerdit.core.ai_gateway.proxy import ProviderKeyError, provider_key
from nerdit.core.jobconfig import parse_job_config
from nerdit.daemon.audit import audit_params
from nerdit.daemon.auth import (
    current_principal,
    may_manage_job,
    may_raise_ai_budget,
    owner_denial,
    require_owner_or_admin,
    require_role,
)
from nerdit.daemon.errors import NerditError
from nerdit.daemon.schemas._base import StrictRequestModel
from nerdit.daemon.secret_scope import (
    reject_app_referenced,
    reject_reserved_shared_refs,
    require_machine_writer,
    secret_manager,
)
from nerdit.db.enums import JobKind
from nerdit.db.models import TokenRole
from nerdit.db.queries.ai_gateway import SQLITE_MAX_INT, ai_route_writable, utc_month
from nerdit.db.rows import AiGatewayKey, AiGatewayRoute, AiGatewayUsage

router = APIRouter()

# What a scoped token's denial names: an alias belongs to no single service.
_GATEWAY_TARGET = "ai-gateway"
# The owner an id-less admin (LOCAL, LEGACY_ADMIN) records. NULL would mark an
# alias from before ownership, which any writer may claim. No real token id
# is `admin:` (12-char ids, or `link:<node_id>`), so only an admin passes.
_ADMIN_OWNER = "admin:"


class AiGatewayView(BaseModel):
    """The gateway's state: whether it listens, where apps reach it, how many aliases."""

    enabled: bool
    listening: bool
    host: str
    port: int
    base_url: str
    routes: int


class AiRouteSetRequest(StrictRequestModel):
    """Create or replace one alias. `api_key_ref` is a reference, never a key."""

    provider: Literal["api", "ollama"]
    model: str = Field(
        min_length=1,
        max_length=200,
        pattern=r"^[\x21-\x7e]+$",
        description="The provider's model name the alias maps to (an ollama model for "
        "provider 'ollama').",
    )
    base_url: str | None = Field(
        default=None,
        max_length=2048,
        description="Provider 'api' only: the OpenAI-compatible base URL, usually ending "
        "in /v1. https, or http to loopback / the models bridge.",
    )
    api_key_ref: str | None = Field(
        default=None,
        max_length=256,
        description="Provider 'api' only: a ${secrets.shared.KEY} reference to the "
        "provider key, never the key itself.",
    )


class AiRouteWriteResponse(BaseModel):
    """The stored alias, whether it was created, and whether the gateway listens."""

    route: AiGatewayRoute
    created: bool
    enabled: bool


class AiRouteList(BaseModel):
    routes: list[AiGatewayRoute]
    enabled: bool


class AiKeyList(BaseModel):
    """Virtual-key metadata: which services hold a key (never the key)."""

    keys: list[AiGatewayKey]


class AiKeyRevokeResponse(BaseModel):
    service: str
    revoked: int


class AiUsageList(BaseModel):
    days: int
    usage: list[AiGatewayUsage]


class AiProviderModelsRequest(StrictRequestModel):
    """Which provider to ask, and with which key reference (never a key).

    A body, not a query string: a query string lands in access logs and proxy
    logs before the handler can refuse a pasted literal key.
    """

    base_url: str = Field(
        max_length=2048,
        description="The OpenAI-compatible base URL, usually ending in /v1. https, or http "
        "to loopback / the models bridge.",
    )
    api_key_ref: str = Field(
        max_length=256,
        description="A ${secrets.shared.KEY} reference to the provider key, never the key.",
    )


class AiProviderModelList(BaseModel):
    """A provider's model ids (`data[*].id` of the OpenAI `/v1/models` shape), sorted."""

    base_url_host: str
    models: list[str]


# One provider call: its answer is buffered, so bound it like the gateway does.
_PROVIDER_TIMEOUT = 15.0
# Total deadline for one provider call: httpx's per-phase timeout above does
# not bound a slow trickle of chunks, this does.
_PROVIDER_DEADLINE = 30.0
_PROVIDER_MAX_BODY = 8 * 1024 * 1024
_PROVIDER_MAX_MODELS = 2000


def _http_client() -> httpx.AsyncClient:
    """A short-lived client per provider call (a seam for tests).

    No redirects: one could carry the key to another host.
    """
    return httpx.AsyncClient(timeout=_PROVIDER_TIMEOUT, follow_redirects=False)


def _view(request: Request, routes: int) -> AiGatewayView:
    settings = request.app.state.settings
    host = settings.models.bridge_advertise_host
    port = settings.ai_gateway.port
    return AiGatewayView(
        enabled=settings.ai_gateway.enabled,
        listening=_enabled(request),
        host=host,
        port=port,
        base_url=f"http://{host}:{port}/v1",
        routes=routes,
    )


def _enabled(request: Request) -> bool:
    """Enabled in config AND actually listening (a bind failure leaves it off)."""
    enabled = bool(request.app.state.settings.ai_gateway.enabled)
    return enabled and bool(getattr(request.app.state, "ai_gateway_listening", enabled))


def _check_alias(alias: str) -> None:
    if not AI_GATEWAY_ALIAS_RE.fullmatch(alias):
        # The submitted text is not echoed: a path segment is caller-chosen.
        raise NerditError(
            422, "ai_gateway.alias_invalid", "Invalid alias.", hint=AI_GATEWAY_ALIAS_HINT
        )


def _local_ips(request: Request) -> set[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """The bridge addresses a plain-http base_url may name (loopback is checked apart)."""
    models = request.app.state.settings.models
    out: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = set()
    for host in (models.bridge_bind_ip, models.bridge_advertise_host):
        try:
            out.add(ipaddress.ip_address(host or ""))
        except ValueError:
            continue
    return out


def _names_local(request: Request, host: str) -> bool:
    """Whether `host` is an IP literal, `localhost` or the bridge host (no outside DNS answers)."""
    models = request.app.state.settings.models
    if host in ("localhost", models.bridge_bind_ip, models.bridge_advertise_host):
        return True
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _resolve(host: str, port: int) -> list[str]:
    """Every address `host` resolves to (a seam for tests)."""
    return [str(info[4][0]) for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]


def _require_provider_host(request: Request, host: str) -> None:
    """403 unless the caller is admin or `host` is in `[ai_gateway].allowed_provider_hosts`.

    A `*.` entry matches one or more labels below it, never its apex.
    """
    if current_principal(request).is_admin:
        return
    name = host.removesuffix(".")
    for entry in request.app.state.settings.ai_gateway.allowed_provider_hosts:
        if name.endswith(entry[1:]) if entry.startswith("*.") else name == entry:
            return
    raise NerditError(
        403,
        "ai_gateway.provider_host_forbidden",
        f"Provider host '{host}' is not allowed for this token.",
        hint="An admin may use any host, or add it to [ai_gateway].allowed_provider_hosts "
        "(then restart the daemon).",
    )


def _url_error(message: str) -> NerditError:
    return NerditError(
        422,
        "ai_gateway.base_url_invalid",
        message,
        hint="Use https://<public provider host>/v1, or http:// to loopback or the "
        "models bridge for a local OpenAI-compatible server.",
    )


async def _check_base_url(request: Request, url: str, ref_key: str) -> str:
    """Refuse anything but https to public addresses or http to loopback / the bridge.

    A non-admin may name a local server or an `[ai_gateway].allowed_provider_hosts`
    host only: any other host is a 403 `ai_gateway.provider_host_forbidden`
    whether it resolves or not, so the answer is no resolver oracle; a listed
    host keeps every 422 below. A non-admin's local server must be named by an
    IP literal, `localhost` or the bridge host: the proxy re-resolves on every
    call, so a name that answers loopback now could send the key to a host of
    its own later. A local server is judged by `_check_local`. Returns the host
    (the only part of the URL audit params carry). Messages name the host at
    most, never the URL (it could carry a pasted credential).
    ponytail: resolved once at write time, so DNS rebinding after the write is
    out of the SSRF check's reach; pin the resolved IPs on the route if that
    ever matters.
    """
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise _url_error("base_url is not a valid URL.") from None
    host = parts.hostname
    if parts.scheme not in ("http", "https") or not host or not url.isprintable():
        # Printable: httpx refuses control characters at request time, which
        # would turn every later app call into an unstructured 500.
        raise _url_error("base_url must be an absolute, printable http(s) URL with a host.")
    if parts.username is not None or parts.password is not None:
        raise _url_error("base_url must not embed credentials; use api_key_ref.")
    if parts.query or parts.fragment:
        raise _url_error("base_url must not carry a query or a fragment.")
    try:
        addrs = await asyncio.to_thread(
            _resolve, host, port or (443 if parts.scheme == "https" else 80)
        )
    except (OSError, UnicodeError):
        addrs = []
    local = _local_ips(request)
    ips = []
    for raw in addrs:
        ip = ipaddress.ip_address(raw.split("%", 1)[0])
        mapped = getattr(ip, "ipv4_mapped", None)
        ips.append(mapped or ip)
    named_local = current_principal(request).is_admin or _names_local(request, host)
    if named_local and ips and all(ip.is_loopback or ip in local for ip in ips):
        await _check_local(request, port or (443 if parts.scheme == "https" else 80), ref_key)
        return host
    _require_provider_host(request, host)
    if not ips:
        raise _url_error(f"base_url host '{host}' does not resolve.")
    if any(not ip.is_global for ip in ips):
        raise _url_error(
            f"base_url host '{host}' resolves to a private, link-local or reserved address."
        )
    if parts.scheme != "https":
        raise _url_error(f"base_url host '{host}' needs https.")
    return host


async def _check_local(request: Request, port: int, ref_key: str) -> None:
    """Refuse the daemon's own listeners, and a reserved key to a non-admin's local server.

    That server receives the key in clear, so a key the daemon reserves answers
    422 `secret.reserved_for_daemon` unless only the caller's own aliases name
    it (the caller could delete them and reference the key from an app).
    """
    settings = request.app.state.settings
    own = {settings.daemon.port, settings.ai_gateway.port}
    admin_port = admin_tcp_port(settings.proxy.admin_addr)  # None on the unix socket
    if admin_port is not None:
        own.add(admin_port)
    if port in own:
        raise _url_error("base_url must not point at the daemon's own listeners.")
    principal = current_principal(request)
    if not principal.is_admin:
        await reject_reserved_shared_refs(request, [ref_key], skip_owner=principal.token_id)


def _check_ref(ref: str) -> str:
    """The ref's KEY name; only `${secrets.shared.KEY}` (the gateway reads the shared scope)."""
    match = SECRET_REF_RE.fullmatch(ref)
    if match is None or match.group(1) != "shared":
        # Never echo the value: a literal provider key pasted here is the likely mistake.
        raise NerditError(
            422,
            "ai_gateway.secret_ref_invalid",
            "api_key_ref must be a ${secrets.shared.KEY} reference.",
            hint="Store the key with `nerdit secrets set --shared KEY=...` (or --prompt KEY), "
            "then pass ${secrets.shared.KEY}.",
        )
    return match.group(2)


async def _aliases_in_use(request: Request, alias: str) -> list[str]:
    """Services the daemon keeps running whose `[ai.*]` names this gateway alias."""
    jobs = await request.app.state.queries.list_jobs(kind=JobKind.service)
    users = []
    for job in jobs:
        if job.desired_state != "running":
            continue
        specs = parse_job_config(job).get("ai")
        if not isinstance(specs, dict):
            continue
        if any(
            isinstance(spec, dict)
            and spec.get("provider") == "gateway"
            and spec.get("model") == alias
            for spec in specs.values()
        ):
            users.append(job.service_name or job.name)
    return sorted(users)


@router.get("/ai-gateway", response_model=AiGatewayView, operation_id="get_ai_gateway")
async def get_ai_gateway(request: Request) -> AiGatewayView:
    """The AI gateway's state: enabled, where apps reach it, the alias count."""
    routes = await request.app.state.queries.list_ai_routes()
    return _view(request, len(routes))


@router.get("/ai-gateway/routes", response_model=AiRouteList, operation_id="list_ai_routes")
async def list_ai_routes(request: Request) -> AiRouteList:
    """Every alias (provider keys appear as their `${secrets.shared.KEY}` reference only)."""
    return AiRouteList(
        routes=await request.app.state.queries.list_ai_routes(), enabled=_enabled(request)
    )


@router.put(
    "/ai-gateway/routes/{alias}",
    response_model=AiRouteWriteResponse,
    operation_id="set_ai_route",
)
async def set_ai_route(
    request: Request, alias: str, body: AiRouteSetRequest
) -> AiRouteWriteResponse:
    """Create or replace an alias (admin or unscoped submitter; `Idempotency-Key` required).

    The creating token owns the alias; another token's alias answers the
    owner 403 unless the caller is admin (who leaves the owner as it is).
    Answers 200 with `enabled: false` while the gateway is off: the alias is
    stored and serves once `[ai_gateway]` is enabled. A key an app references
    answers 409 `secret.in_use_by_app`; a non-admin's local server on a key the
    daemon reserves, 422 `secret.reserved_for_daemon`.
    """
    principal = require_machine_writer(request, mint=True, target=_GATEWAY_TARGET)
    _check_alias(alias)
    host: str | None = None
    ref_key: str | None = None
    if body.provider == "ollama":
        if body.base_url is not None:
            raise _url_error("provider 'ollama' forbids base_url: the daemon serves the model.")
        if body.api_key_ref is not None:
            raise NerditError(
                422,
                "ai_gateway.secret_ref_invalid",
                "provider 'ollama' forbids api_key_ref: a served model needs no key.",
            )
    else:
        if body.base_url is None:
            raise _url_error("provider 'api' requires base_url.")
        if body.api_key_ref is None:
            raise NerditError(
                422,
                "ai_gateway.secret_ref_invalid",
                "provider 'api' requires api_key_ref (a ${secrets.shared.KEY} reference).",
            )
        ref_key = _check_ref(body.api_key_ref)
        host = await _check_base_url(request, body.base_url, ref_key)
    request.state.audit_params = audit_params(
        {
            "alias": alias,
            "provider": body.provider,
            "model": body.model,
            "base_url_host": host,
            "api_key_ref_name": ref_key,
        }
    )
    # F48 mirror: a key an app already reads must not become a gateway provider key.
    await reject_app_referenced(request, [ref_key])
    if not request.headers.get("Idempotency-Key"):
        raise NerditError(
            400,
            "idempotency_key_required",
            "An AI gateway route write requires an Idempotency-Key header.",
            hint="Send a unique Idempotency-Key so the write is safe to retry.",
        )
    queries = request.app.state.queries
    created = await queries.upsert_ai_route(
        alias,
        provider=body.provider,
        model=body.model,
        base_url=body.base_url,
        api_key_ref=body.api_key_ref,
        owner_token_id=principal.token_id or _ADMIN_OWNER,
        admin=principal.is_admin,
    )
    if created is None:
        raise owner_denial()
    route = await queries.get_ai_route(alias)
    if route is None:  # deleted between the upsert and the read
        raise NerditError(409, "ai_gateway.conflict", f"Alias '{alias}' changed; retry.")
    return AiRouteWriteResponse(route=route, created=created, enabled=_enabled(request))


@router.delete("/ai-gateway/routes/{alias}", operation_id="remove_ai_route")
async def remove_ai_route(
    request: Request,
    alias: str,
    force: bool = Query(False, description="Remove even if a running app uses the alias."),
) -> dict:
    """Remove an alias (admin, its owner, or any unscoped submitter if it predates ownership).

    The owner 403 comes before the in-use check, so a stranger never sees which
    apps use the alias. 409 while a running app's `[ai.*]` uses it, unless `force`.
    """
    principal = require_machine_writer(request, mint=True, target=_GATEWAY_TARGET)
    _check_alias(alias)
    request.state.audit_params = audit_params({"alias": alias, "force": force})
    queries = request.app.state.queries
    route = await queries.get_ai_route(alias)
    if route is None:
        raise NerditError(404, "not_found", f"No AI gateway alias '{alias}'.")
    token_id = principal.token_id or _ADMIN_OWNER
    if not ai_route_writable(route.owner_token_id, token_id, admin=principal.is_admin):
        raise owner_denial()
    users = await _aliases_in_use(request, alias)
    if users and not force:
        raise NerditError(
            409,
            "ai_gateway.alias_in_use",
            f"Alias '{alias}' is used by running apps: {', '.join(users)}.",
            hint="Point those apps at another alias first, or pass ?force=true "
            "(their AI calls then answer 404 alias_not_found).",
        )
    # Re-judged under the write lock: a NULL-owner alias may be claimed meanwhile.
    if await queries.delete_ai_route(alias, token_id=token_id, admin=principal.is_admin) is None:
        raise owner_denial()
    return {"alias": alias, "deleted": True, "used_by": users}


@router.get("/ai-gateway/keys", response_model=AiKeyList, operation_id="list_ai_gateway_keys")
async def list_ai_gateway_keys(
    request: Request,
    include_revoked: bool = Query(False, description="Also list revoked keys."),
) -> AiKeyList:
    """Which services hold a virtual key, and since when (never the key or its hash)."""
    return AiKeyList(
        keys=await request.app.state.queries.list_ai_gateway_keys(include_revoked=include_revoked)
    )


@router.delete(
    "/ai-gateway/keys/{service}",
    response_model=AiKeyRevokeResponse,
    operation_id="revoke_ai_gateway_keys",
)
async def revoke_ai_gateway_keys(request: Request, service: str) -> AiKeyRevokeResponse:
    """Revoke a service's virtual keys (its owner or admin).

    The app gets a new one when it restarts.
    """
    require_role(request, TokenRole.submitter, TokenRole.admin)
    queries = request.app.state.queries
    # The path value reaches the audit row and the response only once it names a
    # real service: a pasted key or a typo must not be stored or echoed.
    job = await queries.get_service_by_name(service)
    if job is None:
        raise NerditError(404, "not_found", "No such service.", hint="nerdit ai keys list")
    # A submitter revokes its own apps' keys only (a revoked app answers 401 until
    # it restarts); NULL-owner rows stay admin-only, like every service verb.
    require_owner_or_admin(request, job)
    request.state.audit_params = audit_params({"service": service})
    revoked = await queries.revoke_ai_gateway_keys(service)
    return AiKeyRevokeResponse(service=service, revoked=revoked)


def _provider_error(message: str) -> NerditError:
    return NerditError(
        502,
        "ai_gateway.provider_error",
        message,
        hint="Check base_url (usually ending in /v1) and the key stored under api_key_ref.",
    )


@router.post(
    "/ai-gateway/providers/models",
    response_model=AiProviderModelList,
    operation_id="list_ai_provider_models",
)
async def list_ai_provider_models(
    request: Request, body: AiProviderModelsRequest
) -> AiProviderModelList:
    """The model ids a provider offers (admin or unscoped submitter), before an alias exists.

    The daemon calls `GET {base_url}/models` with the referenced shared-scope
    key, so a console or agent can offer a model picker while the key stays on
    the machine. The answer carries the ids only, never the provider's body.
    A POST carrying a body (not a query string, which access logs would keep)
    that changes nothing: no `Idempotency-Key`, audited as
    `ai_gateway.provider_models_listed` with the host and the ref name.
    Refusals: 403 and 422 as `set_ai_route`, before the key is read or any call
    leaves; 503 `secret_missing` / `secret_invalid`;
    502 `ai_gateway.provider_unreachable` / `ai_gateway.provider_error`
    (naming the host or the HTTP status, never the upstream text: it could echo
    the key).
    """
    require_machine_writer(request, mint=True, target=_GATEWAY_TARGET)
    ref_key = _check_ref(body.api_key_ref)
    host = await _check_base_url(request, body.base_url, ref_key)
    request.state.audit_params = audit_params({"base_url_host": host, "api_key_ref_name": ref_key})
    try:
        key = provider_key(secret_manager(request), body.api_key_ref)
    except ProviderKeyError as exc:
        raise NerditError(
            503,
            exc.code,
            exc.message,
            hint="Store the key with `nerdit secrets set --shared KEY=...`, then retry.",
        ) from None
    headers = {"Authorization": f"Bearer {key}"}
    url = f"{body.base_url.rstrip('/')}/models"
    if host == "api.anthropic.com":
        # Anthropic answers only with these headers, 20 ids a page by default.
        # Never sent elsewhere: OpenRouter switches to its own Anthropic-shaped
        # list on `anthropic-version` (20 ids, each prefixed `anthropic/`).
        headers |= {"x-api-key": key, "anthropic-version": "2023-06-01"}
        url += "?limit=1000"
    raw = bytearray()
    try:
        async with (
            asyncio.timeout(_PROVIDER_DEADLINE),
            _http_client() as client,
            client.stream("GET", url, headers=headers) as resp,
        ):
            if not 200 <= resp.status_code < 300:
                raise _provider_error(f"The provider answered {resp.status_code}.")
            async for chunk in resp.aiter_bytes():
                raw += chunk
                if len(raw) > _PROVIDER_MAX_BODY:
                    raise _provider_error("The provider's model list is too large.")
    except (httpx.HTTPError, TimeoutError):
        raise NerditError(
            502,
            "ai_gateway.provider_unreachable",
            f"The provider at '{host}' did not answer.",
            hint="Check base_url and that this machine reaches the provider.",
        ) from None
    try:
        items = json.loads(bytes(raw))["data"]
        ids = {item["id"] for item in items if isinstance(item.get("id"), str)}
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise _provider_error("The provider did not answer an OpenAI-shaped model list.") from None
    models = sorted(m for m in ids if 0 < len(m) <= 200 and m.isascii() and m.isprintable())
    return AiProviderModelList(base_url_host=host, models=models[:_PROVIDER_MAX_MODELS])


@router.get("/ai-gateway/usage", response_model=AiUsageList, operation_id="get_ai_usage")
async def get_ai_usage(
    request: Request,
    service: str | None = Query(None, description="Only this service's usage."),
    days: int = Query(7, ge=1, le=90, description="UTC days back, today included."),
) -> AiUsageList:
    """Requests, tokens and upstream errors per (UTC day, service, alias)."""
    usage = await request.app.state.queries.list_ai_usage(service_name=service, days=days)
    return AiUsageList(days=days, usage=usage)


# --- monthly token limits (D-BUD-1..7) ---------------------------------------------


class AiBudgetView(BaseModel):
    """One app's monthly token limit in force and its use this UTC month."""

    service: str
    tokens_month: int
    used_tokens: int
    month: str = Field(description="The UTC month counted, 'YYYY-MM'.")
    state: Literal["ok", "warning", "exceeded"] = Field(
        description="'warning' from 80 % of the limit; 'exceeded' once the gateway refuses (429)."
    )
    own: bool = Field(description="False when the machine default alone applies.")


class AiBudgetList(BaseModel):
    default_tokens_month: int = Field(description="The machine default; 0 = unlimited.")
    budgets: list[AiBudgetView]


class AiBudgetSetRequest(StrictRequestModel):
    """The app's monthly token limit: prompt + completion tokens of every alias, per UTC month."""

    tokens_month: StrictInt = Field(description="An integer > 0 (422 `ai_budget.invalid`).")


class AiBudgetWriteResponse(BaseModel):
    service: str
    tokens_month: int
    used_tokens: int


class AiBudgetRemoveResponse(BaseModel):
    service: str
    removed: bool


def _budget_state(used: int, limit: int) -> Literal["ok", "warning", "exceeded"]:
    """The gateway's own thresholds (`Gateway.over_budget`)."""
    if used >= limit:
        return "exceeded"
    return "warning" if used * 5 >= limit * 4 else "ok"


def _raise_forbidden() -> NerditError:
    return NerditError(
        403,
        "ai_budget.raise_forbidden",
        "This token may only lower an app's monthly AI token limit, not raise or remove it.",
        hint="Set it in the console, or ask an admin.",
    )


def _require_idempotency_key(request: Request) -> None:
    if not request.headers.get("Idempotency-Key"):
        raise NerditError(
            400,
            "idempotency_key_required",
            "An AI token limit write requires an Idempotency-Key header.",
            hint="Send a unique Idempotency-Key so the write is safe to retry.",
        )


async def _budget_service(request: Request, service: str) -> None:
    """404 unless `service` names a service row (the path value is not echoed before)."""
    job = await request.app.state.queries.get_service_by_name(service)
    if job is None or job.kind is not JobKind.service:
        raise NerditError(
            404, "service.not_found", "No such service.", hint="nerdit ai budget list"
        )
    if not may_raise_ai_budget(request):
        # A submitter lowers its own apps' limits only, like every service verb.
        require_owner_or_admin(request, job)


@router.get("/ai-gateway/budgets", response_model=AiBudgetList, operation_id="list_ai_budgets")
async def list_ai_budgets(request: Request) -> AiBudgetList:
    """Monthly token limits in force and this UTC month's use, per app.

    An admin (or the console's cloud principal) sees every app; anyone else
    its own. With a machine default every app is listed (`own: false` where
    the default alone applies); without one, only apps with a limit.
    """
    queries = request.app.state.queries
    default = request.app.state.settings.ai_gateway.default_tokens_month
    month = utc_month()
    own = await queries.list_ai_budgets()
    used = await queries.ai_tokens_in_month(month)
    every = may_raise_ai_budget(request)
    budgets = []
    for job in await queries.list_jobs(kind=JobKind.service):
        name = job.service_name
        if name is None or (name not in own and not default):
            continue
        if not every and not may_manage_job(request, job):
            continue
        limit = own.get(name, default)
        spent = used.get(name, 0)
        budgets.append(
            AiBudgetView(
                service=name,
                tokens_month=limit,
                used_tokens=spent,
                month=month,
                state=_budget_state(spent, limit),
                own=name in own,
            )
        )
    budgets.sort(key=lambda b: b.service)
    return AiBudgetList(default_tokens_month=default, budgets=budgets)


@router.put(
    "/ai-gateway/budgets/{service}",
    response_model=AiBudgetWriteResponse,
    operation_id="set_ai_budget",
)
async def set_ai_budget(
    request: Request, service: str, body: AiBudgetSetRequest
) -> AiBudgetWriteResponse:
    """Set an app's monthly token limit (`Idempotency-Key` required).

    An admin, or the console's cloud principal, sets any value on any app. A
    submitter sets a value at or below the limit in force (its own, else the
    machine default; none in force means any value) on apps it owns, else 403
    `ai_budget.raise_forbidden`: an agent cannot lift its own ceiling.
    """
    require_role(request, TokenRole.submitter, TokenRole.admin)
    if not 0 < body.tokens_month <= SQLITE_MAX_INT:
        raise NerditError(
            422,
            "ai_budget.invalid",
            "tokens_month must be an integer above 0.",
            hint="Tokens per UTC month, prompt + completion; remove a limit with "
            "`nerdit ai budget rm` (admin).",
        )
    await _budget_service(request, service)
    request.state.audit_params = audit_params(
        {"service": service, "tokens_month": body.tokens_month, "previous": None}
    )
    _require_idempotency_key(request)
    queries = request.app.state.queries
    allowed, previous = await queries.set_ai_budget(
        service,
        body.tokens_month,
        may_raise=may_raise_ai_budget(request),
        default=request.app.state.settings.ai_gateway.default_tokens_month,
    )
    request.state.audit_params["previous"] = previous
    if not allowed:
        raise _raise_forbidden()
    used = (await queries.ai_tokens_in_month(utc_month(), service)).get(service, 0)
    return AiBudgetWriteResponse(service=service, tokens_month=body.tokens_month, used_tokens=used)


@router.delete(
    "/ai-gateway/budgets/{service}",
    response_model=AiBudgetRemoveResponse,
    operation_id="remove_ai_budget",
)
async def remove_ai_budget(request: Request, service: str) -> AiBudgetRemoveResponse:
    """Remove an app's own monthly token limit (admin or the console's cloud principal).

    The machine default, if any, applies again. `Idempotency-Key` required.
    """
    require_role(request, TokenRole.submitter, TokenRole.admin)
    if not may_raise_ai_budget(request):
        raise _raise_forbidden()
    await _budget_service(request, service)
    request.state.audit_params = audit_params(
        {"service": service, "tokens_month": None, "previous": None}
    )
    _require_idempotency_key(request)
    previous = await request.app.state.queries.remove_ai_budget(service)
    request.state.audit_params["previous"] = previous
    return AiBudgetRemoveResponse(service=service, removed=previous is not None)

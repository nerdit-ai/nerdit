"""App schedules of a deployed app: list, upsert, remove, run, runs. Mounted under /api only.

The `schedules` table is the truth (the hooks precedent). The per-service
token the daemon presents is never read, returned or audited here: a route
only checks that the running container was launched with one.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from fastapi import APIRouter, Query, Request

from nerdit.config.project import (
    HOOK_NAME_RE,
    SCHEDULE_NAME_ERROR,
    SCHEDULE_PATH_ERROR,
    schedule_path_ok,
)
from nerdit.core.schedules import (
    MAX_SCHEDULES_PER_SERVICE,
    ScheduleSpecError,
    load_schedule_token,
    next_run,
    parse_cron,
    parse_timezone,
)
from nerdit.daemon.audit import audit_params
from nerdit.daemon.auth import require_owner_or_admin, require_role
from nerdit.daemon.errors import NerditError
from nerdit.daemon.schemas.exposure import (
    NextScheduleView,
    ScheduleListView,
    ScheduleRemovedView,
    ScheduleRequest,
    ScheduleRunListView,
    ScheduleRunStartedView,
    ScheduleRunView,
    ScheduleSetView,
    ScheduleView,
)
from nerdit.daemon.views.service import _not_found, _resolve_service
from nerdit.db.models import Job, JobKind, JobStatus, TokenRole
from nerdit.db.rows import FireableSchedule, Schedule, ScheduleRun

router = APIRouter()

_REFUSED = "<refused>"
_SHAPE_HINT = (
    "cron: five fields of digits, '*', ',', '-', '/' (at most every 5 minutes); "
    "path starts with '/'; timezone an IANA name; timeout_s 5..900."
)


def _require_idempotency_key(request: Request, what: str) -> None:
    """In-route `Idempotency-Key` gate; a local copy (a route never imports a route)."""
    if not request.headers.get("Idempotency-Key"):
        raise NerditError(
            400,
            "idempotency_key_required",
            f"A {what} requires an Idempotency-Key header.",
            hint="Send a unique Idempotency-Key so the write is safe to retry.",
        )


def _run_view(run: ScheduleRun) -> ScheduleRunView:
    return ScheduleRunView(**run.model_dump())  # pydantic parses the stored ISO text


def _view(row: Schedule, last: ScheduleRun | None, now: datetime) -> ScheduleView:
    return ScheduleView(
        name=row.name,
        cron=row.cron,
        path=row.path,
        timezone=row.timezone,
        timeout_s=row.timeout_s,
        next_run_at=next_run(row.cron, row.timezone, now),
        last_run=_run_view(last) if last is not None else None,
    )


async def _owned_service(request: Request, name: str) -> Job:
    job = await _resolve_service(request.app.state.queries, name)
    if job is None:
        raise _not_found(name)
    require_owner_or_admin(request, job)
    return job


async def _live_schedule(request: Request, job: Job, schedule: str) -> Schedule:
    row = None
    if HOOK_NAME_RE.fullmatch(schedule):
        row = await request.app.state.queries.get_live_schedule(job.service_name, schedule)
    if row is None:
        raise NerditError(
            404,
            "schedule.not_found",
            f"Service '{job.service_name}' has no schedule by that name.",
            hint=f"List them: `nerdit schedules list {job.service_name}`.",
        )
    return row


async def _require_token(request: Request, job: Job) -> None:
    """409 `schedule.restart_required` while the live container predates the schedule token."""
    if job.status not in (JobStatus.running, JobStatus.degraded):
        return  # its next launch mints the token
    store = getattr(request.app.state, "secret_manager", None)
    token = await asyncio.to_thread(load_schedule_token, store, job.id) if store else None
    if token is not None:
        return
    raise NerditError(
        409,
        "schedule.restart_required",
        f"Service '{job.service_name}' was launched by an older daemon and has no schedule token.",
        hint=f"Restart it once: `nerdit restart {job.service_name}`.",
    )


def _spec_error(exc: ScheduleSpecError) -> NerditError:
    return NerditError(422, exc.code, str(exc), hint=_SHAPE_HINT)


@router.get(
    "/services/{name}/schedules", response_model=ScheduleListView, operation_id="list_schedules"
)
async def list_schedules(request: Request, name: str) -> ScheduleListView:
    """List a service's live schedules with their next run and last run; owner or admin."""
    require_role(request, TokenRole.submitter, TokenRole.admin)
    job = await _owned_service(request, name)
    service_name = job.service_name or name
    queries = request.app.state.queries
    rows = await queries.list_schedules(service_name, job_id=job.id)
    last = await queries.last_schedule_runs([r.schedule_id for r in rows])
    now = datetime.now(UTC)
    return ScheduleListView(
        service_name=service_name,
        schedules=[_view(r, last.get(r.schedule_id), now) for r in rows],
    )


@router.post(
    "/services/{name}/schedules", response_model=ScheduleSetView, operation_id="add_schedule"
)
async def add_schedule(request: Request, name: str, body: ScheduleRequest) -> ScheduleSetView:
    """Add or update a schedule by name; an identical replay answers created=false.

    Refusals: 404 unknown service, 400 idempotency_key_required, 422
    schedule.kind_unsupported / schedule.name_invalid / schedule.cron_invalid /
    schedule.too_frequent / schedule.path_invalid / schedule.timezone_unknown,
    409 schedule.limit_reached (10 live schedules per service) or
    schedule.restart_required (the running container predates the token).
    """
    require_role(request, TokenRole.submitter, TokenRole.admin)
    name_ok = bool(HOOK_NAME_RE.fullmatch(body.name))
    cron_error: ScheduleSpecError | None = None
    try:
        parse_cron(body.cron)
    except ScheduleSpecError as exc:
        cron_error = exc
    # Stamped before the refusals so a denied attempt is recorded; a value
    # that did not validate is never recorded (a mis-paste could be a secret).
    request.state.audit_params = audit_params(
        {
            "service": name,
            "name": body.name if name_ok else _REFUSED,
            "cron": _REFUSED if cron_error else body.cron,
        }
    )
    job = await _owned_service(request, name)
    _require_idempotency_key(request, "schedule write")
    if job.kind != JobKind.service:
        raise NerditError(
            422,
            "schedule.kind_unsupported",
            f"'{job.kind.value}' workloads cannot be scheduled.",
            hint="Only deployed apps (kind 'service') take schedules.",
        )
    if not name_ok:
        raise NerditError(422, "schedule.name_invalid", SCHEDULE_NAME_ERROR, hint=_SHAPE_HINT)
    if cron_error is not None:
        raise _spec_error(cron_error)
    try:
        parse_timezone(body.timezone)
    except ScheduleSpecError as exc:
        raise _spec_error(exc) from exc
    if not schedule_path_ok(body.path):
        raise NerditError(422, "schedule.path_invalid", SCHEDULE_PATH_ERROR, hint=_SHAPE_HINT)
    await _require_token(request, job)
    service_name = job.service_name or name
    queries = request.app.state.queries
    outcome, row = await queries.add_schedule(
        service_name,
        job_id=job.id,
        name=body.name,
        spec=body.model_dump(include={"cron", "path", "timezone", "timeout_s"}),
    )
    if outcome == "no_service":
        raise _not_found(name)
    if outcome == "limit_reached":
        raise NerditError(
            409,
            "schedule.limit_reached",
            f"Service '{service_name}' already has {MAX_SCHEDULES_PER_SERVICE} schedules, "
            "the limit.",
            hint=f"Remove one first: `nerdit schedules rm {service_name} <name>`.",
        )
    assert row is not None
    last = await queries.last_schedule_runs([row.schedule_id])
    return ScheduleSetView(
        schedule=_view(row, last.get(row.schedule_id), datetime.now(UTC)),
        created=outcome == "inserted",
    )


@router.delete(
    "/services/{name}/schedules/{schedule}",
    response_model=ScheduleRemovedView,
    operation_id="remove_schedule",
)
async def remove_schedule(request: Request, name: str, schedule: str) -> ScheduleRemovedView:
    """Revoke a schedule and its run history; idempotent (200 removed=false)."""
    require_role(request, TokenRole.submitter, TokenRole.admin)
    valid = bool(HOOK_NAME_RE.fullmatch(schedule))
    request.state.audit_params = audit_params(
        {"service": name, "name": schedule if valid else _REFUSED}
    )
    job = await _owned_service(request, name)
    _require_idempotency_key(request, "schedule removal")
    service_name = job.service_name or name
    removed = valid and await request.app.state.queries.remove_schedule(
        service_name, schedule, job_id=job.id
    )
    return ScheduleRemovedView(
        service_name=service_name, name=schedule if valid else _REFUSED, removed=removed
    )


@router.post(
    "/services/{name}/schedules/{schedule}/run",
    response_model=ScheduleRunStartedView,
    status_code=202,
    operation_id="run_schedule",
)
async def run_schedule(request: Request, name: str, schedule: str) -> ScheduleRunStartedView:
    """Call the schedule's path now (a `manual` run) and answer 202 at once.

    Read the outcome with `list_schedule_runs`. Refusals: 404 schedule.not_found,
    409 schedule.service_not_running or schedule.restart_required.
    """
    require_role(request, TokenRole.submitter, TokenRole.admin)
    valid = bool(HOOK_NAME_RE.fullmatch(schedule))
    request.state.audit_params = audit_params(
        {"service": name, "name": schedule if valid else _REFUSED, "trigger": "manual"}
    )
    job = await _owned_service(request, name)
    _require_idempotency_key(request, "schedule run")
    row = await _live_schedule(request, job, schedule)
    request.state.audit_params = audit_params(
        {"service": name, "name": row.name, "cron": row.cron, "trigger": "manual"}
    )
    runner = getattr(request.app.state, "schedule_runner", None)
    controller = getattr(request.app.state, "service_controller", None)
    endpoint = await request.app.state.queries.get_service_endpoint(row.service_name)
    if (
        job.status != JobStatus.running
        or endpoint is None
        or runner is None
        or (controller is not None and controller.has_active_cutover(job.id))
    ):
        raise NerditError(
            409,
            "schedule.service_not_running",
            f"Service '{row.service_name}' is not running and healthy; nothing was called.",
            hint=f"Check it: `nerdit diagnose {row.service_name}`.",
        )
    await _require_token(request, job)
    port = endpoint.active_host_port or endpoint.host_port
    started = await runner.run_now(
        FireableSchedule(
            **row.model_dump(), job_id=job.id, host_port=port, container_id=job.container_id
        )
    )
    if started is None:
        raise _not_found(name)  # revoked, or the row changed hands, mid-request
    run_id, outcome = started
    return ScheduleRunStartedView(run_id=run_id, outcome=outcome)  # type: ignore[arg-type]


@router.get(
    "/services/{name}/schedules/{schedule}/runs",
    response_model=ScheduleRunListView,
    operation_id="list_schedule_runs",
)
async def list_schedule_runs(
    request: Request,
    name: str,
    schedule: str,
    limit: int = Query(20, ge=1, le=50, description="Runs to return, newest first"),
) -> ScheduleRunListView:
    """A schedule's runs, newest first; owner or admin."""
    require_role(request, TokenRole.submitter, TokenRole.admin)
    job = await _owned_service(request, name)
    row = await _live_schedule(request, job, schedule)
    runs = await request.app.state.queries.list_schedule_runs(row.schedule_id, limit)
    return ScheduleRunListView(runs=[_run_view(r) for r in runs])


@router.get("/schedules/next", response_model=NextScheduleView, operation_id="get_next_schedule")
async def get_next_schedule(request: Request) -> NextScheduleView:
    """The earliest next occurrence on this machine; any role (it names no service)."""
    require_role(request, TokenRole.readonly, TokenRole.submitter, TokenRole.admin)
    now = datetime.now(UTC)
    times = [
        moment
        for row in await request.app.state.queries.list_all_live_schedules()
        if (moment := next_run(row.cron, row.timezone, now)) is not None
    ]
    return NextScheduleView(next_run_at=min(times, default=None))

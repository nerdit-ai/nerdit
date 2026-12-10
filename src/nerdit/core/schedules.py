"""App schedules: a 5-field cron matcher, the schedule token and the firing runner.

A schedule is an HTTP `POST` from the daemon to a running app (D-SCH-1). The
daemon launches nothing, queues nothing and never retries a call that reached
the app: a refused connection (the app still starting, as after a machine
wake) is redialled for `CONNECT_WAIT_S`. One call per due minute,
`skipped_overlap` while the previous run is still out, one `catchup`
run after downtime when the missed occurrence is under 24 h old (D-SCH-4).

Trust model:
    - The call carries `X-Nerdit-Schedule-Token`, a per-service random value
      the app reads from `NERDIT_SCHEDULE_TOKEN` and compares in constant time.
      A bridge neighbour can reach the app port directly, so the other headers
      alone prove nothing. The three headers are stripped from every inbound
      app request (Caddy routes and the tunnel mux).
    - The token lives in the encrypted secret store under a daemon-only scope
      no route can address, keyed by job id, so a same-name successor never
      inherits it. It never reaches a log line, audit row, event or response.
    - The app's response body is never read; no redirect is followed; the
      loopback dial ignores environment proxies (D-F95).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import secrets
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import httpx

from nerdit.core.eventlog import get_recorder
from nerdit.core.secrets import SCHEDULE_TOKEN_SCOPE

if TYPE_CHECKING:
    from nerdit.core.secrets import SecretManager

logger = logging.getLogger(__name__)

SCHEDULE_HEADER = "x-nerdit-schedule"
RUN_HEADER = "x-nerdit-schedule-run"
TOKEN_HEADER = "x-nerdit-schedule-token"
#: The app env var carrying the token; daemon-owned (injected after app env).
TOKEN_ENV = "NERDIT_SCHEDULE_TOKEN"

#: D-SCH-3: the 5-minute floor and the per-service cap.
MIN_INTERVAL_MIN = 5
MAX_SCHEDULES_PER_SERVICE = 10
#: D-SCH-4: a missed occurrence older than this is never caught up.
CATCHUP_WINDOW = timedelta(hours=24)
#: `next_run_at` looks this far ahead; a rarer expression shows null.
NEXT_RUN_HORIZON = timedelta(days=8)
FAILED_OUTCOMES = frozenset({"failed", "timeout", "unreachable"})
#: A refused connection is redialled this long before the run is `unreachable`:
#: after a machine wake the app's container came back up to 3 min after its
#: due minute (measured 2026-11-15). Refused means the app never saw the call.
CONNECT_WAIT_S = 300.0
CONNECT_RETRY_S = 5.0

_MINUTE = timedelta(minutes=1)
_EXPR_RE = re.compile(r"[0-9*,/ -]{1,100}")
_ITEM_RE = re.compile(r"(\*|[0-9]{1,2}(?:-[0-9]{1,2})?)(?:/([0-9]{1,2}))?")
_TZ_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+-]*(?:/[A-Za-z0-9_+-]+){0,2}")
# minute, hour, day of month, month, day of week (7 folds to 0, Sunday).
_BOUNDS = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))
_FIELD_NAMES = ("minute", "hour", "day of month", "month", "day of week")


class ScheduleSpecError(ValueError):
    """A refused schedule field; `code` is the REST error code, the message is value-free."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class Cron:
    """A parsed 5-field expression; `*_restricted` follow vixie cron (field not starting '*')."""

    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]
    day_restricted: bool
    weekday_restricted: bool

    def day_matches(self, local: datetime) -> bool:
        """Day of month and day of week: either fires when both are restricted (standard cron)."""
        if local.month not in self.months:
            return False
        dom = local.day in self.days
        dow = local.isoweekday() % 7 in self.weekdays
        if self.day_restricted and self.weekday_restricted:
            return dom or dow
        return dom and dow

    def matches(self, local: datetime) -> bool:
        """Whether this local wall-clock minute is due."""
        return local.minute in self.minutes and local.hour in self.hours and self.day_matches(local)


def _field(text: str, index: int) -> frozenset[int]:
    lo, hi = _BOUNDS[index]
    values: set[int] = set()
    for item in text.split(","):
        match = _ITEM_RE.fullmatch(item)
        if match is None:
            raise _invalid_field(index)
        base, step = match.groups()
        if base == "*":
            first, last = lo, hi
        elif "-" in base:
            first, last = (int(part) for part in base.split("-"))
        elif step is not None:
            raise _invalid_field(index)  # `a/n`: only `*/n` and `a-b/n` step
        else:
            first = last = int(base)
        stride = int(step) if step is not None else 1
        if not lo <= first <= last <= hi or stride < 1:
            raise _invalid_field(index)
        values.update(range(first, last + 1, stride))
    if index == 4 and 7 in values:
        values = (values - {7}) | {0}
    return frozenset(values)


def _invalid_field(index: int) -> ScheduleSpecError:
    lo, hi = _BOUNDS[index]
    return ScheduleSpecError(
        "schedule.cron_invalid",
        f"Invalid schedule cron: the {_FIELD_NAMES[index]} field takes digits {lo}-{hi}, "
        "'*', lists 'a,b', ranges 'a-b' and steps '*/n' or 'a-b/n'.",
    )


def _min_gap_minutes(cron: Cron) -> int:
    """Shortest gap between two firings within a day and across midnight (conservative)."""
    times = sorted(h * 60 + m for h in cron.hours for m in cron.minutes)
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    gaps.append(times[0] + 1440 - times[-1])
    return min(gaps)


def parse_cron(expr: object) -> Cron:
    """Parse a 5-field expression, refusing one that fires more often than every 5 minutes.

    Raises:
        ScheduleSpecError: `schedule.cron_invalid` or `schedule.too_frequent`.
    """
    if not isinstance(expr, str) or not _EXPR_RE.fullmatch(expr):
        raise ScheduleSpecError(
            "schedule.cron_invalid",
            "Invalid schedule cron: five space-separated fields of digits, '*', ',', '-' "
            "and '/' (no day or month names, no @-shortcuts).",
        )
    parts = expr.split()
    if len(parts) != 5:
        raise ScheduleSpecError(
            "schedule.cron_invalid",
            "Invalid schedule cron: exactly five fields (minute hour day month weekday).",
        )
    minutes, hours, days, months, weekdays = (_field(part, i) for i, part in enumerate(parts))
    cron = Cron(
        minutes,
        hours,
        days,
        months,
        weekdays,
        day_restricted=not parts[2].startswith("*"),
        weekday_restricted=not parts[4].startswith("*"),
    )
    if _min_gap_minutes(cron) < MIN_INTERVAL_MIN:
        raise ScheduleSpecError(
            "schedule.too_frequent",
            f"Schedule cron fires more often than every {MIN_INTERVAL_MIN} minutes.",
        )
    return cron


def parse_timezone(name: object) -> tzinfo:
    """Resolve an IANA zone name; `UTC` needs no tz database.

    Raises:
        ScheduleSpecError: `schedule.timezone_unknown` (value-free message).
    """
    if name == "UTC":
        return UTC
    if isinstance(name, str) and len(name) <= 64 and _TZ_RE.fullmatch(name):
        with contextlib.suppress(Exception):
            return ZoneInfo(name)
    raise ScheduleSpecError(
        "schedule.timezone_unknown",
        "Unknown schedule timezone: use an IANA name like 'Europe/Paris' or 'UTC'.",
    )


def minute_key(moment: datetime, tz: tzinfo) -> str:
    """The local wall-clock minute `YYYY-MM-DDTHH:MM`; a repeated DST hour shares its keys."""
    return moment.astimezone(tz).strftime("%Y-%m-%dT%H:%M")


def occurrences(cron: Cron, tz: tzinfo, start: datetime, end: datetime) -> Iterator[datetime]:
    """Yield the UTC minutes in `[start, end)` whose local time matches.

    Walks UTC minutes, so a skipped DST hour never appears and a repeated one
    appears twice (callers dedupe on `minute_key`). Non-matching days and hours
    are jumped; the day jump stops two hours short so a DST shift cannot skip
    past a local midnight.
    """
    t = start.astimezone(UTC).replace(second=0, microsecond=0)
    if t < start:
        t += _MINUTE
    while t < end:
        local = t.astimezone(tz)
        to_midnight = (23 - local.hour) * 60 + 60 - local.minute
        if not cron.day_matches(local) and to_midnight > 180:
            t += timedelta(minutes=to_midnight - 120)
        elif not cron.day_matches(local) or local.hour not in cron.hours:
            t += timedelta(minutes=60 - local.minute)
        else:
            if local.minute in cron.minutes:
                yield t
            t += _MINUTE


def next_run(cron_text: str, tz_name: str, now: datetime) -> datetime | None:
    """The first occurrence after `now`'s minute within `NEXT_RUN_HORIZON`, else None."""
    try:
        cron, tz = parse_cron(cron_text), parse_timezone(tz_name)
    except ScheduleSpecError:
        return None
    start = now.astimezone(UTC).replace(second=0, microsecond=0) + _MINUTE
    return next(occurrences(cron, tz, start, start + NEXT_RUN_HORIZON), None)


# --- the schedule token -------------------------------------------------------


def _token_key(job_id: str) -> str:
    # Hex keeps any row id inside the secret-key grammar, injectively.
    return "J_" + job_id.encode().hex()


def ensure_schedule_token(store: SecretManager, job_id: str) -> str:
    """The row's token, minted (32 random bytes) on first use. Blocking file I/O."""
    return store.setdefault(SCHEDULE_TOKEN_SCOPE, _token_key(job_id), secrets.token_hex(32))


def load_schedule_token(store: SecretManager, job_id: str) -> str | None:
    """The row's token, or None when no launch by this build minted it. Blocking."""
    return store.load(SCHEDULE_TOKEN_SCOPE).get(_token_key(job_id))


def drop_schedule_token(store: SecretManager, job_id: str) -> None:
    """Forget a deleted row's token. Blocking."""
    store.delete_key(SCHEDULE_TOKEN_SCOPE, _token_key(job_id))


# --- the runner ---------------------------------------------------------------


class ScheduleRunner:
    """Fire due schedules on each tick, and manual runs on request.

    `tick` is the 30 s loop body. Per schedule it remembers the last UTC
    minute it judged (`_checked`), so a schedule whose service was down is
    re-scanned from there once the service is back: at most one `catchup`
    run, never a burst. The first tick after boot scans the last 24 h.
    """

    def __init__(
        self,
        queries: Any,
        secret_store: SecretManager | None,
        *,
        cutover_active: Callable[[str], bool] | None = None,
        container_status: Callable[[str], Awaitable[str | None]] | None = None,
        client: httpx.AsyncClient | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._queries = queries
        self._secrets = secret_store
        self._cutover_active = cutover_active
        self._container_status = container_status
        self._client = client or httpx.AsyncClient(
            # Loopback: never through an environment proxy (D-F95); a pooled
            # socket could reach the previous holder of a reused port.
            trust_env=False,
            follow_redirects=False,
            limits=httpx.Limits(max_keepalive_connections=0),
        )
        self._clock = clock
        self._checked: dict[str, datetime] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        """Settle runs a previous process left `running` (they would block as overlaps)."""
        await self._queries.fail_stale_schedule_runs()

    async def aclose(self) -> None:
        """Cancel in-flight calls and close the client; their rows settle at the next start."""
        for task in list(self._tasks):
            task.cancel()
        for task in list(self._tasks):
            with contextlib.suppress(BaseException):
                await task
        await self._client.aclose()

    async def tick(self) -> None:
        """Fire every due schedule of a running service; a bad row never stops the others."""
        now = self._clock().astimezone(UTC).replace(second=0, microsecond=0)
        for cand in await self._queries.list_fireable_schedules():
            try:
                await self._judge(cand, now)
            except Exception:
                logger.exception("Schedule %s of %s failed to fire", cand.name, cand.service_name)

    async def _judge(self, cand: Any, now: datetime) -> None:
        if self._cutover_active is not None and self._cutover_active(cand.job_id):
            return  # mid-cutover: nothing called, nothing recorded; caught up later
        cron, tz = parse_cron(cand.cron), parse_timezone(cand.timezone)
        floor = cand.last_fired_minute or ""
        start = max(self._checked.get(cand.schedule_id, now - CATCHUP_WINDOW), now - CATCHUP_WINDOW)
        missed = None
        for moment in occurrences(cron, tz, start, now):
            if minute_key(moment, tz) > floor:
                missed = moment
        self._checked[cand.schedule_id] = now
        if cron.matches(now.astimezone(tz)) and minute_key(now, tz) > floor:
            await self._fire(cand, "cron", minute_key(now, tz))
        elif missed is not None:
            await self._fire(cand, "catchup", minute_key(missed, tz))

    async def _fire(self, cand: Any, trigger: str, minute: str | None) -> tuple[str, str] | None:
        token = await self._token(cand.job_id)
        if token is None:
            return None  # launched by an older build: never call without the token
        begun = await self._queries.begin_schedule_run(
            cand.schedule_id, cand.service_name, trigger, minute=minute
        )
        if begun is None:
            return None  # another tick already took this minute
        run_id, outcome = begun
        if outcome == "running":
            task = asyncio.create_task(self._call(cand, trigger, run_id, token))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        return begun

    async def run_now(self, cand: Any) -> tuple[str, str] | None:
        """Start a `manual` run; `(run_id, outcome)`, None when the token or row is gone."""
        return await self._fire(cand, "manual", None)

    async def _token(self, job_id: str) -> str | None:
        if self._secrets is None:
            return None
        return await asyncio.to_thread(load_schedule_token, self._secrets, job_id)

    async def _serving(self, cand: Any) -> bool:
        """Whether the row's container is up, so its loopback port is still its own.

        A `running` row can outlive its container by a reconcile tick; once the
        port is released any local process may bind it and would receive the
        token. Unknown (no id, runtime silent) counts as not serving.
        """
        if self._container_status is None:
            return True
        try:
            return bool(cand.container_id) and (
                await self._container_status(cand.container_id) == "running"
            )
        except Exception:
            return False

    async def _current(self, cand: Any) -> Any:
        """The schedule's row now: a restart changes the container and may change the port."""
        rows = await self._queries.list_fireable_schedules()
        return next((row for row in rows if row.schedule_id == cand.schedule_id), cand)

    async def _post(self, cand: Any, run_id: str, token: str) -> int:
        if not await self._serving(cand):
            raise httpx.ConnectError("the service's container is not running")
        async with asyncio.timeout(cand.timeout_s):
            async with self._client.stream(
                "POST",
                f"http://127.0.0.1:{cand.host_port}{cand.path}",
                json={},
                headers={SCHEDULE_HEADER: cand.name, RUN_HEADER: run_id, TOKEN_HEADER: token},
                # httpx's default 5 s read timeout would cut an app that works in the
                # request; `timeout_s` is the bound, the connect stays short.
                timeout=httpx.Timeout(cand.timeout_s, connect=5.0),
            ) as response:
                return response.status_code  # the body is never read

    async def _call(self, cand: Any, trigger: str, run_id: str, token: str) -> None:
        status: int | None = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + CONNECT_WAIT_S
        try:
            while True:
                try:
                    status = await self._post(cand, run_id, token)
                    break
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    # Never connected, so the app saw nothing: redialling cannot run it twice.
                    if loop.time() >= deadline:
                        raise
                    await asyncio.sleep(CONNECT_RETRY_S)
                    cand = await self._current(cand)
            outcome = "accepted" if status == 202 else "ok" if 200 <= status < 300 else "failed"
        except (httpx.ConnectError, httpx.ConnectTimeout):
            outcome = "unreachable"
        except (TimeoutError, httpx.TimeoutException):
            outcome = "timeout"
        except Exception:
            # Not only httpx.HTTPError (InvalidURL is none): a row left
            # `running` would skip every later run as an overlap.
            outcome = "failed"
        await self._queries.finish_schedule_run(run_id, outcome, status)
        if outcome in FAILED_OUTCOMES:
            recorder = get_recorder()
            if recorder is not None:
                await recorder.record(
                    "schedule.run_failed",
                    kind="service",
                    service_name=cand.service_name,
                    reason=outcome,
                    data={"schedule": cand.name, "trigger": trigger, "status_code": status},
                )

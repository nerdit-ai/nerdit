"""Shared EventBus-backed SSE streaming with keepalives and disconnect cleanup.

The subscription predicate excludes events before enqueueing. Frame mappers
may return one frame, None, or asynchronously a list of frames. The preamble
runs after subscribing so backlog reads cannot leave a gap in the live feed.

Every stream holds a `StreamSlots` slot for its lifetime and, once per
`HEARTBEAT_SECONDS` of wall-clock time, re-runs the middleware's bearer check
and its lifetime check; a failed check ends it with one `*.closed` frame.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from time import monotonic  # module-level so tests move it, not asyncio's deadlines
from typing import Any, cast

from starlette.requests import Request

from nerdit.daemon.auth import current_principal
from nerdit.daemon.limits import STREAM_MAX_LIFETIME_S

logger = logging.getLogger(__name__)

#: Heartbeat interval used to keep proxies from closing idle connections.
HEARTBEAT_SECONDS = 15.0

#: `EventSourceResponse(send_timeout=...)`. A client that stops reading blocks
#: `send()` with the generator parked at a `yield`, where no re-check or
#: lifetime check runs; the timeout unwinds it and releases its stream slot.
SEND_TIMEOUT_SECONDS = 2 * HEARTBEAT_SECONDS

#: One event dict -> one SSE frame dict, or `None` to drop the event.
FrameMapper = Callable[[dict[str, Any]], dict[str, Any] | None]

#: One event dict -> **every** frame it expands to; `[]` drops it. The async,
#: fan-out form of `FrameMapper`, for a stream whose mapper has to read
#: the DB before it can answer (the durable feed's catch-up leg).
MultiFrameMapper = Callable[[dict[str, Any]], Awaitable[list[dict[str, Any]]]]

#: `preamble()` -> frames to emit before the live tail starts.
Preamble = Callable[[], AsyncIterator[dict[str, Any]]]


def ping_frame() -> dict[str, str]:
    """The keep-alive frame. A fresh dict per call — never a shared constant."""
    return {"event": "ping", "data": "{}"}


def parse_resume_cursor(request: Request, *, query_param: str | None = None) -> int | None:
    """Read Last-Event-ID, falling back to the named query parameter.

    Malformed, negative or out-of-signed-64-bit-range cursors return None to start
    live. The range protects SQLite binding inside streaming generators.
    """
    raw = request.headers.get("last-event-id")
    if not raw and query_param is not None:
        raw = request.query_params.get(query_param)
    if not raw:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        logger.debug("Ignoring malformed resume cursor %r", raw)
        return None
    if not (0 <= value < 2**63):
        logger.debug("Ignoring out-of-range resume cursor %r", raw)
        return None
    return value


def saturated_frame(
    event_name: str, limit: int, reason: str = "concurrency_limit"
) -> dict[str, str]:
    """The "stream budget is spent" frame — agent-branchable, then close.

    `reason` is `concurrency_limit` (the daemon-wide cap) or `principal_limit`
    (this caller's share). Each budget keeps its own `event_name`
    (`feed.saturated` / `logs.saturated`); only the frame shape is shared.
    """
    return {
        "event": event_name,
        "data": json.dumps({"type": event_name, "reason": reason, "limit": limit}),
    }


def closed_frame(event_name: str, reason: str) -> dict[str, str]:
    """The terminal frame of a stream the daemon ended: `unauthorized` or `max_lifetime`."""
    return {"event": event_name, "data": json.dumps({"type": event_name, "reason": reason})}


class StreamsSaturated(Exception):  # noqa: N818 — mapped to a saturated frame
    """A `StreamSlots` budget is spent; `reason` and `limit` go in the saturated frame."""

    def __init__(self, reason: str, limit: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.limit = limit


class StreamSlots:
    """Concurrent-stream counts for one budget: a global cap plus a per-principal cap.

    Check and increment run with no await between them, so asyncio needs no lock.
    """

    def __init__(self, global_max: int, per_principal_max: int) -> None:
        self.global_max = global_max
        self.per_principal_max = per_principal_max
        self.total = 0
        self.counts: dict[str, int] = {}

    def acquire(self, key: str) -> AbstractContextManager[None]:
        """Take one slot for `key`; it is released when the returned context exits.

        Enter the context immediately: a slot taken but never entered leaks.

        Raises:
            StreamsSaturated: The global or the per-principal cap is reached.
        """
        if self.total >= self.global_max:
            raise StreamsSaturated("concurrency_limit", self.global_max)
        if self.counts.get(key, 0) >= self.per_principal_max:
            raise StreamsSaturated("principal_limit", self.per_principal_max)
        self.total += 1
        self.counts[key] = self.counts.get(key, 0) + 1
        return self._held(key)

    @contextmanager
    def _held(self, key: str) -> Iterator[None]:
        try:
            yield
        finally:
            self.total -= 1
            self.counts[key] -= 1
            if not self.counts[key]:
                del self.counts[key]


def stream_key(request: Request) -> str:
    """The `StreamSlots` key: the token id, else the role (LOCAL and legacy share `admin`)."""
    principal = current_principal(request)
    return principal.token_id or principal.role.value


async def still_authorized(request: Request) -> bool:
    """Re-run the middleware's check of the bearer this request was accepted with.

    `True` when the request carries no re-check (LOCAL and public paths).
    """
    reauth = getattr(request.state, "reauth", None)
    return True if reauth is None else bool(await reauth())


class StreamGuard:
    """One stream's re-authorization and lifetime check, due every `HEARTBEAT_SECONDS`.

    Stream loops await `closed_reason()` at the top of every iteration and never
    block past `until_due()`, so busy and idle streams alike are re-checked on
    wall-clock time and a revoked token's stream ends within one heartbeat.
    """

    def __init__(self, request: Request) -> None:
        self._request = request
        self._started = self._checked = monotonic()

    def until_due(self) -> float:
        """Seconds until the next check is due."""
        return max(0.0, self._checked + HEARTBEAT_SECONDS - monotonic())

    async def closed_reason(self) -> str | None:
        """`unauthorized` or `max_lifetime` once due and failed, else `None`."""
        now = monotonic()
        if now - self._checked < HEARTBEAT_SECONDS:
            return None
        self._checked = now
        if not await still_authorized(self._request):
            return "unauthorized"
        if now - self._started >= STREAM_MAX_LIFETIME_S:
            return "max_lifetime"
        return None


def default_frame(event: dict[str, Any]) -> dict[str, Any]:
    """The historical mapping: event type as the SSE event name, JSON body."""
    return {"event": str(event.get("type", "event")), "data": json.dumps(event)}


async def heartbeat_only(
    request: Request, *, heartbeat_s: float = HEARTBEAT_SECONDS
) -> AsyncIterator[dict[str, Any]]:
    """Frames for a daemon with no event bus (tests / dev).

    Heartbeats only, so a client holds the connection instead of
    reconnect-looping against a route that will never speak.
    """
    while True:
        if await request.is_disconnected():
            return
        yield ping_frame()
        await asyncio.sleep(heartbeat_s)


def _as_multi(frame: FrameMapper | MultiFrameMapper) -> MultiFrameMapper:
    """Normalize either mapper shape into the async, list-returning one.

    The sync single-frame form is the historical contract and stays exactly
    that — one call per event, `None` drops — so the audit stream and the log
    stream keep their behaviour byte for byte. A mapper declared `async def`
    is taken as the fan-out form and used as-is. The loop below never has to
    know which shape it was handed, which is the point: the alternative was an
    `isinstance`/`isawaitable` ladder inside the hot path, re-evaluated for
    every event on every connection.
    """
    if inspect.iscoroutinefunction(frame):
        return cast("MultiFrameMapper", frame)

    single = cast("FrameMapper", frame)

    async def _one(event: dict[str, Any]) -> list[dict[str, Any]]:
        mapped = single(event)
        return [] if mapped is None else [mapped]

    return _one


async def sse_from_bus(
    request: Request,
    event_bus: Any,
    *,
    predicate: Callable[[dict[str, Any]], bool] | None = None,
    frame: FrameMapper | MultiFrameMapper = default_frame,
    preamble: Preamble | None = None,
    closed_event: str,
) -> AsyncIterator[dict[str, Any]]:
    """Subscribe to the bus and yield SSE frames until the client goes away.

    The subscription is opened **first**, before `preamble` runs, and closed
    in a `finally` whatever ends the loop (disconnect, cancellation, a
    `closed_event` frame, or the caller closing the generator).
    """
    emit = _as_multi(frame)
    guard = StreamGuard(request)
    subscription = event_bus.subscribe(predicate)
    try:
        # The check also runs between replay and catch-up frames: a slow reader
        # must not keep draining a long batch past revocation or the lifetime.
        if preamble is not None:
            async for pre in preamble():
                yield pre
                if reason := await guard.closed_reason():
                    yield closed_frame(closed_event, reason)
                    return
        # Pings follow time since the last bus event, not the check clock, and
        # the check runs first, so a closed frame is never preceded by a ping.
        last_beat = monotonic()
        while True:
            if await request.is_disconnected():
                return
            if reason := await guard.closed_reason():
                yield closed_frame(closed_event, reason)
                return
            if monotonic() - last_beat >= HEARTBEAT_SECONDS:
                yield ping_frame()
                last_beat = monotonic()
            quiet_left = last_beat + HEARTBEAT_SECONDS - monotonic()
            try:
                event = await asyncio.wait_for(
                    subscription.__anext__(), timeout=min(guard.until_due(), quiet_left)
                )
            except asyncio.TimeoutError:
                continue
            last_beat = monotonic()
            for mapped in await emit(event):
                yield mapped
                if reason := await guard.closed_reason():
                    yield closed_frame(closed_event, reason)
                    return
    finally:
        await subscription.aclose()

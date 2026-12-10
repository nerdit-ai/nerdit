"""Stream validated node-link requests to daemon or shared-app loopback targets.

Validate injected authorization and role before creating an HTTP task. Rejected
credentials produce `node_authentication_failed` without touching a listener.
Daemon API requests retain those headers so middleware records the synthetic
`link:<node_id>` principal and tunnel audit provenance.

App streams use a separate client with no daemon base URL. Resolve only shared
app ports; all misses return the same 404 without connecting. Strip capability,
role, app-carrier, cloud-control, and actor headers before forwarding to the
app, and rewrite Host to its hosted name. Hop-by-hop headers are dropped; this
protocol does not support WebSockets.

A stream carrying `x-nerdit-hook` is an inbound webhook: POST only, admitted
by `MuxContext.admit_hook` before the share resolver (only the gate knows
whether the hook exists, which separates 404 from 503), then dialled at the
hook's path with the daemon's own three `X-Nerdit-Hook-*` headers. Those
carriers are dropped from every other app stream; the edge's Received-At is
trusted because the cloud strips client copies before setting its own.

Honor advertised limits and stream unbuffered `aiter_raw` chunks immediately,
splitting only at `RESPONSE_CHUNK_BYTES`. No read timeout may truncate live SSE
or long-poll responses. The frozen node-link spec defines body completion and
stream errors.

Logs may contain only stream ID, method, safe path, and status: never headers,
bodies, queries, or tokens. App URL paths may contain credentials and must use
`_log_path` redaction; daemon API paths may be logged.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field, replace

import httpx

from nerdit.core.hooks import DELIVERY_HEADER, HOOK_HEADER, RECEIVED_AT_HEADER, HookAdmission
from nerdit.core.link.client import AppTarget, LinkClosedError, MuxContext
from nerdit.core.link.frames import (
    ERROR_CODE_AUTH,
    ERROR_CODE_INTERNAL,
    MAX_BODY_BYTES_CEILING,
    MAX_CONCURRENT_STREAMS_CEILING,
    CloseStream,
    Header,
    OpenStream,
    StreamBody,
    StreamDownlink,
    StreamEnd,
    response_body_frame,
    response_end_frame,
    response_head_frame,
    stream_error_frame,
)
from nerdit.core.project_identity import PROJECT_DELEGATION_HEADER
from nerdit.core.schedules import RUN_HEADER, SCHEDULE_HEADER, TOKEN_HEADER

logger = logging.getLogger("nerdit.link.mux")

#: How long a chunked request body may stay incomplete before the stream is
#: failed. Matches the reference daemon's `REQUEST_BODY_TIMEOUT_SECONDS`
#: (`dev/fake_daemon.py`). It is a module global rather than a constructor
#: argument on purpose: it is not a relay-advertised limit (it is not in
#: `hello_ack.limits`), so it does not belong on `MuxContext`, and a
#: test that needs it short monkeypatches this name — it is read at call time.
REQUEST_BODY_TIMEOUT_S = 30.0

#: Request-body bytes buffered across every stream of one mux. A stream whose
#: body would cross it is refused alone; bodiless streams never touch it. Equal
#: to 16 full bodies, so 256 streams cost no more than the old 16-stream cap.
#: Read at call time, like `REQUEST_BODY_TIMEOUT_S`, so a test can shrink it.
BODY_BUDGET_BYTES = 16 * MAX_BODY_BYTES_CEILING
#: The share of it app streams may hold. The rest stays for daemon-API streams
#: (the owner's console, deploys), as 4 of the old 16 streams did: a visitor
#: flooding a public app with bodies cannot take the owner's body bytes. Stream
#: *slots* are not split here; the cloud keeps the owner's (it caps visitor
#: streams below the limit it advertises).
APP_BODY_BUDGET_BYTES = 12 * MAX_BODY_BYTES_CEILING
#: Charged against the budget per kept chunk, on top of its bytes: the list
#: slot and `bytes` header a one-byte `stream_body` costs, so a flood of tiny
#: chunks cannot hold many times the memory the budget counts.
CHUNK_OVERHEAD_BYTES = 64

# At most the existing concurrent-stream limit checks one committed tuple per tick.
APP_RECHECK_INTERVAL_S = 1.0

#: Maximum decoded bytes per `stream_response_body` frame — a **ceiling**,
#: not a target. Base64 inflates by 4/3, so 64 KiB decoded is ~87 KiB on the
#: wire: comfortably inside the frame budget while keeping the frame count for
#: a large download sane. A read that yields less is sent immediately (see
#: `StreamMux._pump`); waiting to fill the ceiling is what would break
#: SSE.
RESPONSE_CHUNK_BYTES = 64 * 1024

#: RFC 7230 §6.1 connection-scoped headers. They describe *this* hop and are
#: meaningless — or actively wrong — on a tunneled one. `transfer-encoding`
#: is the sharp one: re-chunking into `stream_response_body` frames is our
#: framing, not the origin's.
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)

#: Additionally dropped from the *request*: `host` is this hop's authority
#: (httpx derives it from the loopback base URL) and `content-length` is
#: recomputed from the assembled body.
_REQUEST_DROPPED = frozenset({"host", "content-length"})

#: The carrier header (P26 D-P26-H2). The cloud gateway **strips any inbound
#: `x-nerdit-app`** from the browser and sets its own from the hosted name it
#: resolved, so its presence here is a routing instruction from the relay, never
#: user input. The daemon still treats the *value* as hostile: it is validated
#: as a service-name label and looked up against the share table before
#: anything is dialled, and any value that does not name a shared service is a
#: 404 (`_NOT_SHARED_BODY`).
APP_HEADER = "x-nerdit-app"
APP_JOB_HEADER = "x-nerdit-app-job"
APP_ACCESS_HEADER = "x-nerdit-app-access"
#: The browser's own Authorization, renamed by the cloud because `authorization`
#: carries the relay capability on node-link/v1. Consumed here and handed to the
#: app as `authorization` only when it opted in (`[deploy].forward_authorization`).
APP_AUTHORIZATION_HEADER = "x-nerdit-app-authorization"

#: The cloud's control-plane carrier (P32 D-P32-2) — the header that marks a
#: stream as framed by the cloud's own server-side code rather than by a user,
#: and the second conjunct of `daemon/auth.py::require_cloud_principal`.
#: Mirrored here as a literal for the same reason `x-nerdit-role` is: `core`
#: must not import `daemon`. `tests/test_link_mux.py` pins it equal to
#: `nerdit.daemon.auth.CLOUD_CONTROL_HEADER` so the two cannot drift.
CLOUD_CONTROL_HEADER = "x-nerdit-cloud-control"

#: Dropped from an APP-bound request on top of `HOP_BY_HOP` and
#: `_REQUEST_DROPPED`. `authorization`/`x-nerdit-role` are the
#: relay-injected capability: on the loopback path they are the whole point
#: (they carry audit provenance), on the app path they would hand a user's
#: container a live daemon-API credential. The two carriers are consumed here
#: and never forwarded either — an app has no business reading its own routing
#: instruction, and echoing it invites a confused-deputy loop.
#:
#: `CLOUD_CONTROL_HEADER` joins them for the same reason and not because
#: it leaks anything: it is a constant, the cloud gateway already refuses it
#: inbound, and the entitlement pusher never sets `x-nerdit-app`, so no app
#: stream can carry it today. It is dropped here because it is *defined* as
#: relay-asserted control metadata, and a header whose whole meaning is "the
#: cloud said so" must not reach a third party's container just because two
#: unrelated invariants currently keep it out. Kept in lockstep with the
#: reference daemon (`nerdit-cloud` `dev/fake_daemon.py`).
#:
#: The three webhook carriers join them so no app ever sees a relay-supplied or
#: forged `X-Nerdit-Hook-*`; the mux re-adds its own only on an admitted hook
#: stream. The fake daemon gains the same three names in the cloud edge PR.
#:
#: The three schedule carriers join them too: only the daemon's own loopback
#: call sets them, never a tunnelled request (the cloud strips them as well).
#:
#: The three actor carriers are the cloud's audit metadata about the signed-in
#: person, read by the daemon's audit log and never meant for an app. The fake
#: daemon gains the same three names in a cloud PR.
_APP_REQUEST_DROPPED = frozenset(
    {
        "host",
        "content-length",
        "authorization",
        "x-nerdit-role",
        APP_HEADER,
        APP_JOB_HEADER,
        APP_ACCESS_HEADER,
        APP_AUTHORIZATION_HEADER,
        "x-forwarded-host",
        "forwarded",
        CLOUD_CONTROL_HEADER,
        PROJECT_DELEGATION_HEADER,
        HOOK_HEADER,
        DELIVERY_HEADER,
        RECEIVED_AT_HEADER,
        SCHEDULE_HEADER,
        RUN_HEADER,
        TOKEN_HEADER,
        "x-nerdit-actor",
        "x-nerdit-actor-role",
        "x-nerdit-actor-assertion",
    }
)

#: The one answer an unroutable app stream ever gets: the daemon's ordinary
#: error envelope (`{code, message, detail}`), pre-encoded because it is a
#: constant. Identical for an unknown name, an unshared service, a model, a
#: database, an endpoint-less service and a node with no resolver at all — the
#: hosted edge must not be an enumeration oracle. A 404 *response* rather than a
#: `stream_error` because a browser sits at the far end: a structured page
#: beats a relay-level abort.
_NOT_SHARED_BODY = (
    b'{"code":"share.not_shared",'
    b'"message":"No shared service answers at this address.",'
    b'"detail":"No shared service answers at this address."}'
)
#: Constant answers on a hook stream: 401 a refused signature (the edge drops
#: the delivery), 503 a missing secret or a stopped/unshared app (it queues).
_HOOK_REJECTED_BODY = (
    b'{"code":"hook.rejected","message":"The webhook was refused.",'
    b'"detail":"The webhook was refused."}'
)
_HOOK_UNAVAILABLE_BODY = (
    b'{"code":"hook.unavailable","message":"The webhook cannot be delivered right now.",'
    b'"detail":"The webhook cannot be delivered right now."}'
)
_HOOK_REFUSALS = {
    404: (404, _NOT_SHARED_BODY),
    401: (401, _HOOK_REJECTED_BODY),
    503: (503, _HOOK_UNAVAILABLE_BODY),
}

#: What a log line is allowed to say about an APP stream's path (P26 WP-H, PR
#: review). Every warning in this module names `method` and `path` and
#: deliberately omits the query string. On the loopback path the path is a
#: daemon-API path with a known grammar, so printing it is free; on the app path
#: it is a third-party application's URL path, which routinely carries
#: capability material *in its segments* — password-reset links, signed
#: download URLs, magic-login tokens. Redacted whole rather than truncated to
#: the first segment, because the first segment is exactly where a bare
#: magic-link token sits. The stream id remains the correlation handle, and the
#: cloud edge has the request line if an operator needs it.
_APP_PATH_REDACTED = "<app>"


def _log_path(frame: OpenStream) -> str:
    """The path this frame may contribute to a log record (`_APP_PATH_REDACTED`)."""
    return _APP_PATH_REDACTED if frame.header(APP_HEADER) is not None else frame.path


#: Methods whose absent `body_b64` means "there is no body", rather than
#: "the body arrives in `stream_body` frames" (reference-daemon parity,
#: `dev/fake_daemon.py:806`). The distinction cannot be inferred from the
#: frame alone, so it is pinned to the same method set on both sides.
_BODILESS_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "DELETE"})

#: The only capability role the wire admits (spec §5 step 5; the relay refuses
#: any other at hello and refuses a role mismatch at `open_stream`,
#: `relay/control.py:319` and `:684`). Remote admin is permanently out of
#: the protocol (D-R2), so this is a constant, not a policy knob.
_SUBMITTER = "submitter"

_BEARER_PREFIX = "Bearer "

#: `nerdit.daemon.auth.TOKEN_PREFIX`, mirrored because `core` must not import `daemon`.
_DAEMON_TOKEN_PREFIX = "nrd_"


def _app_request(
    frame: OpenStream,
    target: AppTarget,
    admission: HookAdmission | None,
    authorization: str | None = None,
) -> tuple[str, list[Header]]:
    """Build the loopback URL and filtered headers an admitted app stream is dialled with.

    Args:
        authorization: The browser credential to hand the app as `authorization`,
            already vetted by `StreamMux._app_authorization`.
    """
    headers = [
        (name, value)
        for name, value in frame.headers
        if name.lower() not in HOP_BY_HOP and name.lower() not in _APP_REQUEST_DROPPED
    ]
    if authorization is not None:
        headers.append(("authorization", authorization))
    # httpx honours an explicit `Host` over the URL authority
    # (`Request._prepare` uses `setdefault`), so the app sees the name
    # the browser typed while the socket still goes to loopback.
    headers.extend((("host", target.host), ("x-forwarded-host", target.host)))
    # `frame.path` is origin-relative by grammar (`frames.py`), so the
    # app is served at the ROOT of its hosted name — no base path, which is
    # the whole point of the hosted layer for path-mode nodes. An admitted hook
    # is dialled at its own path with the daemon's three carriers.
    path = frame.path
    if admission is not None:
        path = admission.path
        headers.extend(
            (
                (HOOK_HEADER, admission.name),
                (DELIVERY_HEADER, admission.delivery),
                (RECEIVED_AT_HEADER, admission.received_at),
            )
        )
    url = f"http://127.0.0.1:{target.port}{path}"
    return (f"{url}?{frame.query}" if frame.query else url), headers


@dataclass(slots=True)
class _Stream:
    """Per-stream state: the request being assembled and the task serving it."""

    frame: OpenStream
    complete: asyncio.Event
    body_parts: list[bytes] = field(default_factory=list)
    body_bytes: int = 0
    #: What this stream holds of the mux's body budget (bytes plus chunk overhead).
    charged: int = 0
    #: Why the body was refused (per-body limit or mux-wide budget). The
    #: stream is not failed inline — it is marked and woken, so exactly one
    #: place (the serving task) owns answering.
    refusal: str | None = None
    task: asyncio.Task[None] | None = None
    response: httpx.Response | None = None

    def body(self) -> bytes:
        # Collapse in place so the chunks are freed at once: the join is
        # synchronous, so its transient second copy exists for one body at a
        # time across the whole mux, never one per stream.
        if len(self.body_parts) > 1:
            self.body_parts[:] = [b"".join(self.body_parts)]
        return self.body_parts[0] if self.body_parts else b""


class _BandwidthWindow:
    """Rolling one-second uplink budget (spec §8, "Per-stream bandwidth").

    The relay enforces 10 MiB/s per stream in *both* directions and answers an
    overrun by killing the stream. Pacing ourselves is therefore not politeness
    — an unpaced large download would be terminated mid-flight.

    Time comes from `MuxContext` (`monotonic`/`sleep`) rather than
    `asyncio` so the whole limits matrix is testable without real clocks.
    """

    __slots__ = ("_limit", "_monotonic", "_sent", "_sleep", "_window_start")

    def __init__(
        self,
        limit: int,
        monotonic: Callable[[], float],
        sleep: Callable[[float], Awaitable[None]],
    ) -> None:
        self._limit = limit
        self._monotonic = monotonic
        self._sleep = sleep
        self._window_start = monotonic()
        self._sent = 0

    async def consume(self, count: int) -> None:
        """Account `count` bytes, sleeping out the window if it is full."""
        if self._limit <= 0:  # pragma: no cover - a relay never advertises 0
            return
        now = self._monotonic()
        if now - self._window_start >= 1.0:
            self._window_start = now
            self._sent = 0
        if self._sent + count > self._limit:
            remaining = 1.0 - (now - self._window_start)
            if remaining > 0:
                await self._sleep(remaining)
            self._window_start = self._monotonic()
            self._sent = 0
        self._sent += count


class StreamMux:
    """Serve relay-forwarded requests against the daemon's own listener.

    Implements `nerdit.core.link.client.InboundStreamHandler`:
    `handle` is called from the connection's receive loop and must return
    promptly, so everything that can block lives in a per-stream task.
    """

    def __init__(self, ctx: MuxContext) -> None:
        self._ctx = ctx
        self._streams: dict[str, _Stream] = {}
        #: Bytes held in every stream's `body_parts`; see `BODY_BUDGET_BYTES`.
        self._buffered = 0
        #: The part of `_buffered` held by app streams; see `APP_BODY_BUDGET_BYTES`.
        self._buffered_app = 0
        self._closed = False
        if ctx.http_client_factory is not None:
            self._client = ctx.http_client_factory()
        else:
            self._client = httpx.AsyncClient(
                base_url=ctx.loopback_base_url,
                follow_redirects=False,
                # httpx's default pool (100) would park streams past it until
                # the 5 s pool timeout fails them; one connection per stream.
                limits=httpx.Limits(max_connections=MAX_CONCURRENT_STREAMS_CEILING),
                # Loopback targets must NEVER be routed through an environment
                # proxy: httpx has no built-in `127.0.0.1` bypass, so on a
                # node with `HTTP_PROXY`/`ALL_PROXY` set and no matching
                # `NO_PROXY` entry the dial would be mounted on an
                # `AsyncHTTPProxy` and the tunnelled request would leave the
                # machine. Env proxy discovery is disabled explicitly rather
                # than by hoping the operator wrote a bypass (PR #128 review).
                trust_env=False,
                # `read=None` is the whole point: SSE and long-poll responses
                # (`/events/stream`, `/services/{id}/wait`, `/api/mcp`)
                # are *supposed* to stay quiet for minutes. A read timeout here
                # would truncate them into corrupt tunnels. The stream's own
                # absolute lifetime (spec §8) is the bound instead.
                timeout=httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0),
            )
        # The SECOND client — app streams only. Separate from
        # the loopback one so the two paths cannot be confused by construction:
        # this one has **no** `base_url`, so a relative target is not even
        # expressible on it, and a bug that reached it with a daemon path would
        # fail to build a URL rather than quietly hit the control plane. Same
        # `read=None` reasoning as above — a user's app streams SSE too.
        if ctx.app_client_factory is not None:
            self._app_client = ctx.app_client_factory()
        else:
            self._app_client = httpx.AsyncClient(
                follow_redirects=False,
                http1=True,
                http2=False,
                # A pooled socket could still reach an old incarnation after
                # its listener closes and a new job acquires the same port.
                limits=httpx.Limits(
                    max_connections=MAX_CONCURRENT_STREAMS_CEILING, max_keepalive_connections=0
                ),
                # Same reason as the loopback client above, and it matters more
                # here: this is the path carrying a third party's cookies,
                # headers and body to a local app port.
                trust_env=False,
                timeout=httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0),
            )

    # -- InboundStreamHandler ------------------------------------------------

    async def handle(self, frame: StreamDownlink) -> None:
        """Apply one inbound stream frame. Never blocks on serving."""
        if isinstance(frame, OpenStream):
            await self._open_stream(frame)
        elif isinstance(frame, StreamBody):
            self._append_body(frame)
        elif isinstance(frame, StreamEnd):
            self._end_body(frame)
        elif isinstance(frame, CloseStream):
            self._close_stream(frame)

    def active_streams(self) -> int:
        """How many streams are being served right now."""
        return len(self._streams)

    async def aclose(self) -> None:
        """Cancel every stream and release the loopback client.

        Called on every close path by the manager (renewal included), so it has
        to be idempotent and it has to *await* the cancellations: a task still
        inside `client.stream` when the client closes would raise noisily.
        """
        self._closed = True
        streams, self._streams = self._streams, {}
        tasks = [stream.task for stream in streams.values() if stream.task is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            # `gather` rather than a per-task `suppress(CancelledError)`
            # loop: it collects each *child's* cancellation as a result, while
            # a cancellation delivered to `aclose` itself still propagates.
            # The suppressing loop swallowed our own cancellation and then kept
            # awaiting the remaining tasks — shutdown-hygiene sand in the gears.
            await asyncio.gather(*tasks, return_exceptions=True)
        with suppress(Exception):
            await self._client.aclose()
        # Suppressed independently: a failure closing one client must not leave
        # the other's connection pool open for the life of the process.
        with suppress(Exception):
            await self._app_client.aclose()

    # -- inbound frames ------------------------------------------------------

    async def _open_stream(self, frame: OpenStream) -> None:
        """Admit (or refuse) one forwarded request.

        Order is deliberate and matches the relay's own control-side ordering:
        duplicate → capacity → credential. The first two are answered from
        state we already hold; only after them does anything look at a header.
        """
        if self._closed:  # pragma: no cover - the manager stops feeding first
            return
        if frame.stream_id in self._streams:
            # The relay rejects a duplicate `stream_id` control-side
            # (`relay/control.py:693-700`) and never forwards it, so this is
            # not a legal wire state — log it, do not answer it (answering
            # would risk terminating the *live* stream of the same name).
            logger.warning("Ignoring a duplicate open_stream for %s", frame.stream_id)
            return

        limits = self._ctx.limits
        if len(self._streams) >= limits.max_concurrent_streams_per_node:
            # Defense in depth: the relay caps concurrency first (spec §8), so
            # reaching this means the relay and we disagree about what is open.
            # Refusing is still cheaper than serving an unbounded fan-out.
            logger.warning(
                "Refusing stream %s: %d concurrent streams already open",
                frame.stream_id,
                len(self._streams),
            )
            await self._send_error(frame, ERROR_CODE_INTERNAL, "stream limit exceeded")
            return

        if not self._credential_is_valid(frame):
            # Checklist item 3: this returns *before* any task exists, so the
            # daemon's own listener is never contacted for an unvalidated
            # stream. The message is the reference daemon's, verbatim
            # (`dev/fake_daemon.py:797`) — and deliberately says nothing
            # about which of the four checks failed.
            logger.warning(
                "Refusing stream %s %s %s: the injected capability did not validate",
                frame.stream_id,
                frame.method,
                _log_path(frame),
            )
            await self._send_error(frame, ERROR_CODE_AUTH, "the tunnel capability is invalid")
            return

        stream = _Stream(frame=frame, complete=asyncio.Event())
        if frame.body_b64 is not None:
            # An inline body is the *complete* body, even when empty: a sender
            # that chunks leaves `body_b64` absent and finishes with
            # `stream_end` (reference parity, `dev/fake_daemon.py:802-805`).
            self._buffer(stream, frame.body())
            stream.complete.set()
            # Nothing reads the base64 text again: keep only the decoded copy.
            stream.frame = replace(frame, body_b64=None)
        elif frame.method.upper() in _BODILESS_METHODS:
            stream.complete.set()

        self._streams[frame.stream_id] = stream
        stream.task = asyncio.create_task(
            self._serve(stream), name=f"nerdit-link-stream-{frame.stream_id}"
        )
        # A done callback, not `_serve`'s `finally`: it also runs for a task
        # cancelled before its first step (close_stream, aclose).
        stream.task.add_done_callback(lambda _task: self._release(stream))

    def _append_body(self, frame: StreamBody) -> None:
        """Accumulate one request-body continuation chunk."""
        stream = self._streams.get(frame.stream_id)
        if stream is None:
            logger.debug("Dropping stream_body for unknown stream %s", frame.stream_id)
            return
        if stream.refusal is not None or stream.complete.is_set():
            # A chunk after completion is not a legal wire state; buffering it
            # could refuse the stream and return bytes still being served.
            return
        self._buffer(stream, frame.body())

    def _buffer(self, stream: _Stream, chunk: bytes) -> None:
        """Keep one body chunk, or refuse the stream if a body limit would break.

        The per-body limit is the relay's (spec §8, `control.py:818-834`),
        enforced again so a relay bug cannot make the daemon buffer without
        bound. The mux-wide budget is local. Either refusal marks and wakes the
        stream — the serving task answers, so exactly one place can send a
        terminal frame — and frees its chunks at once.
        """
        if not chunk:
            return
        stream.body_bytes += len(chunk)
        app = stream.frame.header(APP_HEADER) is not None
        cost = len(chunk) + CHUNK_OVERHEAD_BYTES
        if stream.body_bytes > self._ctx.limits.max_body_bytes:
            stream.refusal = "the request body exceeded the relay limit"
        elif self._buffered + cost > BODY_BUDGET_BYTES or (
            app and self._buffered_app + cost > APP_BODY_BUDGET_BYTES
        ):
            stream.refusal = "the daemon's request-body budget is exhausted"
        else:
            stream.body_parts.append(chunk)
            stream.charged += cost
            self._buffered += cost
            self._buffered_app += cost * app
            return
        self._release(stream)
        stream.complete.set()

    def _release(self, stream: _Stream) -> None:
        """Return a stream's buffered body to the budget; safe to call twice."""
        self._buffered -= stream.charged
        if stream.frame.header(APP_HEADER) is not None:
            self._buffered_app -= stream.charged
        stream.charged = 0
        stream.body_parts.clear()

    def _end_body(self, frame: StreamEnd) -> None:
        """Mark a chunked request body complete."""
        stream = self._streams.get(frame.stream_id)
        if stream is None:
            logger.debug("Dropping stream_end for unknown stream %s", frame.stream_id)
            return
        stream.complete.set()

    def _close_stream(self, frame: CloseStream) -> None:
        """Abandon one stream: the requester is gone, or a relay limit tripped."""
        stream = self._streams.pop(frame.stream_id, None)
        if stream is None:
            logger.debug("Dropping close_stream for unknown stream %s", frame.stream_id)
            return
        logger.debug("Closing stream %s on relay request", frame.stream_id)
        if stream.task is not None:
            # Cancellation unwinds the `async with client.stream(...)` block,
            # which is what actually closes the httpx response and releases the
            # connection. Awaiting the task here would block the receive loop,
            # so the task's own `finally` owns the teardown.
            stream.task.cancel()

    # -- credential gate -----------------------------------------------------

    def _credential_is_valid(self, frame: OpenStream) -> bool:
        """Validate the relay-injected capability (spec §4.2, checklist item 3).

        Four conditions, all required, mirroring the reference daemon's single
        composite check (`dev/fake_daemon.py:783-793`):

        1. the frame's own `role` is `submitter` — the relay refuses a role
           mismatch in either direction (`relay/control.py:684-692`), so any
           other value means the frame did not come from a conforming relay;
        2. the injected `X-Nerdit-Role` header agrees;
        3. an `Authorization` header is present with the exact `Bearer`
           prefix;
        4. the token *is* the capability currently proven on this connection
           — `LinkManager.validate_capability` compares it in constant
           time and re-checks expiry (spec §9: expiry is reactive, so a
           capability can lapse under a live socket).
        """
        if frame.role != _SUBMITTER:
            return False
        if frame.header("x-nerdit-role") != _SUBMITTER:
            return False
        authorization = frame.header("authorization")
        if authorization is None or not authorization.startswith(_BEARER_PREFIX):
            return False
        token = authorization[len(_BEARER_PREFIX) :]
        if not token:
            return False
        return bool(self._ctx.validate_capability(token, _SUBMITTER))

    def _app_authorization(self, frame: OpenStream, target: AppTarget) -> str | None:
        """Return the browser Authorization an opted-in app may receive, else None.

        A daemon token or this link's capability is never handed to an app, even
        when the cloud relays one in the carrier.
        """
        value = frame.header(APP_AUTHORIZATION_HEADER)
        if not target.forward_authorization or value is None:
            return None
        # Whatever the scheme: the bare value and the credential after it.
        candidates = (value.strip(), value.strip().partition(" ")[2].strip())
        if any(
            c.startswith(_DAEMON_TOKEN_PREFIX) or self._ctx.validate_capability(c, _SUBMITTER)
            for c in candidates
            if c
        ):
            return None
        return value

    # -- serving -------------------------------------------------------------

    async def _serve(self, stream: _Stream) -> None:
        """Own one stream end to end, under its absolute lifetime bound."""
        frame = stream.frame
        try:
            # Spec §8: the relay kills a stream that outlives
            # `stream_absolute_timeout_s` (3600 s by default). Bounding
            # ourselves means a wedged local handler releases its slot instead
            # of holding one of the eight until the socket dies.
            await asyncio.wait_for(
                self._serve_request(stream), self._ctx.limits.stream_absolute_timeout_s
            )
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            logger.warning(
                "Stream %s (%s %s) exceeded its absolute lifetime",
                frame.stream_id,
                frame.method,
                _log_path(frame),
            )
            await self._fail_late(stream)
        except LinkClosedError:
            # The tunnel went away under an uplink send. There is nowhere to
            # report to and the manager is already reconnecting; end quietly.
            logger.debug("Stream %s ended with the tunnel", frame.stream_id)
        except httpx.HTTPError as exc:
            # Never log `exc` verbatim beyond its type: an httpx error can
            # carry the request URL, and the URL carries the query string.
            logger.warning(
                "Stream %s (%s %s) failed: %s",
                frame.stream_id,
                frame.method,
                _log_path(frame),
                type(exc).__name__,
            )
            await self._fail_late(stream)
        except Exception:
            logger.exception("Stream %s (%s) failed unexpectedly", frame.stream_id, frame.method)
            await self._fail_late(stream)
        finally:
            # Remove ONLY this task's stream: after `close_stream` cancels
            # us, the relay may legally reuse the id, and the replacement can
            # be registered before this `finally` runs — an unconditional
            # pop would deregister the replacement (untracked: capacity
            # accounting bypassed, its frames dropped, `aclose` blind to it).
            if self._streams.get(frame.stream_id) is stream:
                del self._streams[frame.stream_id]
            response = stream.response
            if response is not None:
                with suppress(Exception):
                    await response.aclose()

    async def _serve_request(self, stream: _Stream) -> None:
        """Assemble the request, replay it on loopback, stream the answer back."""
        frame = stream.frame

        if not stream.complete.is_set():
            try:
                # Read the timeout from the module at call time so a test can
                # monkeypatch it; see the constant's own note.
                await asyncio.wait_for(stream.complete.wait(), REQUEST_BODY_TIMEOUT_S)
            except TimeoutError:
                # Never serve a partial body: a truncated POST that the handler
                # accepts is a silent data-corruption bug, and the requester
                # cannot tell it apart from success.
                logger.warning(
                    "Stream %s (%s %s): request body was never completed",
                    frame.stream_id,
                    frame.method,
                    _log_path(frame),
                )
                await self._send_error(
                    frame, ERROR_CODE_INTERNAL, "request body was never completed"
                )
                return

        if stream.refusal is not None:
            logger.warning(
                "Stream %s (%s %s) refused: %s",
                frame.stream_id,
                frame.method,
                _log_path(frame),
                stream.refusal,
            )
            await self._send_error(frame, ERROR_CODE_INTERNAL, stream.refusal)
            return

        app_name = frame.header(APP_HEADER)
        if app_name is not None:
            # Everything below this branch is the daemon-API
            # path and must stay byte-for-byte what the conformance fixtures
            # pin; app traffic never falls through into it.
            await self._serve_app(stream, app_name)
            return

        target = f"{frame.path}?{frame.query}" if frame.query else frame.path
        headers = [
            (name, value)
            for name, value in frame.headers
            if name.lower() not in HOP_BY_HOP and name.lower() not in _REQUEST_DROPPED
        ]
        async with self._client.stream(
            frame.method, target, headers=headers, content=stream.body()
        ) as response:
            stream.response = response
            await self._pump(stream, response)

    async def _serve_app(self, stream: _Stream, app_name: str) -> None:
        """Serve one hosted app stream (P26 D-P26-H2), or answer 404.

        Consult the resolver at admission and throughout the stream lifetime.
        A `None` answer — including an unlinked node without a resolver — returns
        before any connection is attempted: the daemon must never dial on
        behalf of a name it has not authorised.
        """
        frame = stream.frame
        resolver = self._ctx.resolve_app
        carriers = (
            APP_HEADER,
            APP_JOB_HEADER,
            APP_ACCESS_HEADER,
            APP_AUTHORIZATION_HEADER,
            "x-forwarded-host",
            HOOK_HEADER,
            DELIVERY_HEADER,
            RECEIVED_AT_HEADER,
        )
        if any(
            sum(name.lower() == carrier for name, _ in frame.headers) > 1 for carrier in carriers
        ):
            await self._send_refusal(frame)
            return
        body = stream.body()
        admission: HookAdmission | None = None
        if frame.header(HOOK_HEADER) is not None:
            admission = await self._admit_hook(frame, app_name, body)
            if admission is None:
                return
        target = (
            await resolver(
                app_name,
                frame.header("x-forwarded-host"),
                frame.header(APP_JOB_HEADER),
                frame.header(APP_ACCESS_HEADER),
            )
            if resolver is not None
            else None
        )
        if target is None:
            # An admitted hook on a stopped or unshared app: 503, the edge queues.
            await self._send_refusal(frame, *_HOOK_REFUSALS[503 if admission else 404])
            return

        url, headers = _app_request(
            frame, target, admission, self._app_authorization(frame, target)
        )

        async def validate_connected_target(event: str, _info: dict[str, object]) -> None:
            # httpcore is pinned: this boundary is AFTER socket acquisition but
            # BEFORE HTTP bytes. A connected TCP stream cannot migrate to a new
            # service reusing its port after this final identity check.
            if event == "http11.send_request_headers.started":
                assert resolver is not None
                current = await resolver(app_name, target.host, target.job_id, target.access)
                if current != target:
                    raise httpx.RequestError("The app stream authorization was revoked.")

        async def serve() -> None:
            async with self._app_client.stream(
                frame.method,
                url,
                headers=headers,
                content=body,
                extensions={"trace": validate_connected_target},
            ) as response:
                stream.response = response
                await self._pump(stream, response)

        async def guard() -> None:
            assert resolver is not None
            while True:
                await asyncio.sleep(APP_RECHECK_INTERVAL_S)
                current = await resolver(app_name, target.host, target.job_id, target.access)
                if current is None or current.job_id != target.job_id:
                    return

        serving = asyncio.create_task(serve())
        watching = asyncio.create_task(guard())
        try:
            done, _ = await asyncio.wait((serving, watching), return_when=asyncio.FIRST_COMPLETED)
            if serving in done:
                await serving
            else:
                # Revocation (or a failed recheck) closes the upstream, including quiet SSE.
                serving.cancel()
                await asyncio.gather(serving, return_exceptions=True)
                await watching
                await self._fail_late(stream)
        finally:
            serving.cancel()
            watching.cancel()
            await asyncio.gather(serving, watching, return_exceptions=True)

    async def _admit_hook(
        self, frame: OpenStream, app_name: str, body: bytes
    ) -> HookAdmission | None:
        """Run the hook gate; on refusal answer the constant status and return None.

        Non-POST and a node without a gate answer the unshared 404 without
        calling it.
        """
        admit = self._ctx.admit_hook
        hook_id = frame.header(HOOK_HEADER)
        if frame.method.upper() != "POST" or admit is None or hook_id is None:
            await self._send_refusal(frame)
            return None
        verdict = await admit(hook_id, app_name, frame.headers, body)
        if isinstance(verdict, HookAdmission):
            return verdict
        await self._send_refusal(frame, *_HOOK_REFUSALS.get(verdict, _HOOK_REFUSALS[404]))
        return None

    async def _send_refusal(
        self, frame: OpenStream, status: int = 404, body: bytes = _NOT_SHARED_BODY
    ) -> None:
        """Answer an app stream with a constant refusal: the one structured 404,
        or a hook stream's constant 401/503 (never the hook id).

        The requested name is deliberately absent from both the body and the
        log line: it is attacker-chosen input, and repeating it would turn the
        refusal into an echo surface. The *path* is redacted for the adjacent
        reason (`_log_path`) — a refused app request is exactly the one
        whose URL is most likely to be a bare magic link somebody mistyped.
        """
        logger.warning(
            "Stream %s (%s %s): app stream refused with %s",
            frame.stream_id,
            frame.method,
            _log_path(frame),
            status,
        )
        ctx = self._ctx
        await ctx.send(
            response_head_frame(
                stream_id=frame.stream_id,
                node_id=ctx.node_id,
                status=status,
                headers=[
                    ("content-type", "application/json"),
                    ("cache-control", "no-store"),
                    ("content-length", str(len(body))),
                ],
            )
        )
        await ctx.send(
            response_body_frame(stream_id=frame.stream_id, node_id=ctx.node_id, body=body)
        )
        await ctx.send(response_end_frame(stream_id=frame.stream_id, node_id=ctx.node_id))

    async def _pump(self, stream: _Stream, response: httpx.Response) -> None:
        """Send the head, then one frame per chunk **as it arrives**."""
        frame = stream.frame
        ctx = self._ctx
        limits = ctx.limits

        head: list[Header] = [
            (name, value)
            for name, value in response.headers.multi_items()
            # `content-length` is kept: re-chunking into
            # `stream_response_body` frames does not change the byte count,
            # and the browser at the far end wants it.
            if name.lower() not in HOP_BY_HOP
        ]
        await ctx.send(
            response_head_frame(
                stream_id=frame.stream_id,
                node_id=ctx.node_id,
                status=response.status_code,
                headers=head,
            )
        )

        pacer = _BandwidthWindow(limits.max_bandwidth_bytes_per_second, ctx.monotonic, ctx.sleep)
        total = 0
        # `aiter_raw()` with **no** chunk size, deliberately. httpx's
        # `aiter_bytes(n)`/`aiter_raw(n)` run the body through a
        # `ByteChunker` that *withholds* bytes until `n` have accumulated
        # (`httpx/_models.py`, `ByteChunker.decode`) — an SSE feed emitting
        # 40-byte events would sit unsent until 64 KiB of them piled up, which
        # is exactly the buffering this mux exists to avoid. So we take each
        # read as it arrives and do the *capping* ourselves below: emit-as-it-
        # arrives, at most `RESPONSE_CHUNK_BYTES` per frame.
        #
        # `aiter_raw` rather than `aiter_bytes` because this is a proxy, not
        # a client: the origin's bytes are forwarded untranscoded, so a
        # `content-encoding`/`content-length` kept in the head above stays
        # true of what the far end actually receives.
        # A chunk must also fit ONE bandwidth window: `_BandwidthWindow`
        # sleeps a window out at most once per `consume`, so a chunk larger
        # than the negotiated per-second budget would still be sent whole and
        # the relay would kill the stream for the overrun. Slicing to the
        # smaller of the frame ceiling and the budget keeps every frame
        # payable within a single window.
        chunk_cap = min(RESPONSE_CHUNK_BYTES, limits.max_bandwidth_bytes_per_second)
        async for raw in response.aiter_raw():
            if not raw:
                continue
            for offset in range(0, len(raw), chunk_cap):
                chunk = raw[offset : offset + chunk_cap]
                total += len(chunk)
                if total > limits.max_response_body_bytes:
                    # Spec §8: the relay would kill the stream at this point
                    # anyway. Stop *reading* (leaving the local handler to be
                    # cancelled by the `async with` unwind) and report — with
                    # no `stream_response_end`, because the response is not
                    # complete and must not look like it is.
                    logger.warning(
                        "Stream %s (%s %s): response exceeded the advertised limit",
                        frame.stream_id,
                        frame.method,
                        _log_path(frame),
                    )
                    await self._send_error(
                        frame, ERROR_CODE_INTERNAL, "response exceeded the relay limit"
                    )
                    return
                await pacer.consume(len(chunk))
                # One frame per chunk, sent here rather than collected: this
                # line is what makes `/events/stream` an event *stream* at
                # the far end instead of a long pause and a wall of text.
                await ctx.send(
                    response_body_frame(stream_id=frame.stream_id, node_id=ctx.node_id, body=chunk)
                )
        await ctx.send(response_end_frame(stream_id=frame.stream_id, node_id=ctx.node_id))

    # -- uplink helpers ------------------------------------------------------

    async def _fail_late(self, stream: _Stream) -> None:
        """Report a serving failure — **always**, head sent or not.

        A `stream_error` after `stream_response_head` is not a protocol lie,
        it is the terminator: the relay pops the stream on *any*
        `stream_response_end | stream_error` (`relay/control.py`), so a late
        error frame promptly frees the concurrent-stream slot and fails the
        waiting requester. Staying silent instead leaves both ends hanging until
        the 60 s idle sweep. This matches the reference daemon
        (`dev/fake_daemon.py` sends `stream_error internal_error` on any
        serve failure, including after response frames went out) and this mux's
        own response-overflow path, which already errors after the head.
        """
        await self._send_error(
            stream.frame, ERROR_CODE_INTERNAL, "the daemon could not serve the request"
        )

    async def _send_error(self, frame: OpenStream, code: str, message: str) -> None:
        """Send one `stream_error`; a dead tunnel is not an error to report."""
        try:
            await self._ctx.send(
                stream_error_frame(
                    stream_id=frame.stream_id,
                    node_id=self._ctx.node_id,
                    code=code,
                    message=message,
                )
            )
        except LinkClosedError:
            logger.debug("Could not report stream %s: the tunnel is gone", frame.stream_id)


__all__ = [
    "APP_HEADER",
    "HOP_BY_HOP",
    "REQUEST_BODY_TIMEOUT_S",
    "RESPONSE_CHUNK_BYTES",
    "StreamMux",
]

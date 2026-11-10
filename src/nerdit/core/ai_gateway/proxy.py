"""Forward one authenticated OpenAI-compatible request to the alias's provider.

The body's `model` names a machine alias or, for a service's own
`[ai.*] provider = "ollama"` binding, the served model's ref.

Only `content-type`/`accept` from the app reach upstream; the provider key is
resolved from the SecretManager per request and sent as the only
`Authorization`. Errors use the OpenAI shape. Never logged: request or
response bodies, the provider key, the virtual key.
"""

from __future__ import annotations

import asyncio
import http.cookiejar
import json
import logging
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from nerdit.config.project import AI_GATEWAY_ALIAS_RE, AiBindingConfig
from nerdit.config.settings import AiGatewaySettings
from nerdit.core.ai_gateway.keys import key_grant
from nerdit.core.bindings.secretref import BindingNotReady, walk_secret_ref
from nerdit.core.eventlog import get_recorder
from nerdit.core.jobconfig import parse_job_config
from nerdit.core.models.binding import _resolve_ollama, declared_ollama_models
from nerdit.core.secrets import SHARED_SCOPE, SecretDecryptError, SecretManager
from nerdit.db.enums import JobKind
from nerdit.db.queries import Queries
from nerdit.db.queries.ai_gateway import SQLITE_MAX_INT, next_month, utc_month
from nerdit.db.rows import AiGatewayRoute

logger = logging.getLogger(__name__)

# One SSE line longer than this is dropped from usage scanning (still forwarded).
_MAX_SSE_LINE = 1024 * 1024
# A refused service is logged at most this often: a flood must not flood the log.
_REFUSAL_LOG_EVERY_S = 60.0
# Sending an answer may outlast its deadline by this much, so that the relay's
# own cut (and its cleanup) finishes first; past it the client is dropped.
_SEND_GRACE_S = 1.0
# A buffered answer is sent in pieces: uvicorn waits for the client to drain
# one before writing the next, so a client that does not read holds the slot.
_PIECE = 64 * 1024


@dataclass
class Gateway:
    """Everything a gateway request needs; `client` is the one upstream pool.

    Attributes:
        in_flight: Authenticated requests being served, machine-wide.
        in_flight_by_service: The same per app; an app at 0 has no entry.
    """

    queries: Queries
    secrets: SecretManager | None
    settings: AiGatewaySettings
    client: httpx.AsyncClient
    in_flight: int = 0
    in_flight_by_service: dict[str, int] = field(default_factory=dict)
    _logged: dict[tuple[str, object], float] = field(default_factory=dict, init=False, repr=False)
    # `(service, event type)` -> the UTC month its budget event last fired in.
    _budget_marks: dict[tuple[str, str], str] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        # One pool serves every app: a provider's Set-Cookie must never ride
        # along on another app's request, so the jar accepts nothing.
        self.client.cookies.jar.set_policy(http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))

    def take(self, service: str) -> bool:
        """Count one more request for `service`, or `False` at either cap.

        Fails fast rather than queueing on the daemon's event loop.
        """
        held = self.in_flight_by_service.get(service, 0)
        if (
            self.in_flight >= self.settings.max_in_flight
            or held >= self.settings.max_in_flight_per_service
        ):
            return False
        self.in_flight += 1
        self.in_flight_by_service[service] = held + 1
        return True

    def release(self, service: str) -> None:
        """Give back a slot `take` granted.

        Synchronous on purpose: a request cancelled by a client hang-up is
        cancelled again at every await of its cleanup, so this must run first.
        """
        held = self.in_flight_by_service.pop(service) - 1  # KeyError on a double release
        if held:
            self.in_flight_by_service[service] = held
        self.in_flight -= 1

    def busy(self, service: str) -> JSONResponse:
        """The 503 for a request `take` refused, logged once per cap and service a minute.

        Blames the caller only when it is over its own cap; the machine-wide
        line names the app holding the most slots (the log only: the answer
        never names another app).
        """
        cap = self.settings.max_in_flight_per_service
        machine = self.in_flight_by_service.get(service, 0) < cap
        if self._log_now((service, machine)):
            if machine:
                top = max(self.in_flight_by_service, key=self.in_flight_by_service.__getitem__)
                logger.warning(
                    "AI gateway: the machine-wide in-flight cap (%d) is reached, service %s "
                    "holds the most (%d); refusing service %s with 503 (logged once a minute)",
                    self.settings.max_in_flight,
                    top,
                    self.in_flight_by_service[top],
                    service,
                )
            else:
                logger.warning(
                    "AI gateway: service %s is over its in-flight cap (%d); refusing with 503 "
                    "(logged once a minute)",
                    service,
                    cap,
                )
        message = (
            "too many AI gateway requests in flight on this machine; retry shortly"
            if machine
            else f"too many AI gateway requests in flight for service '{service}'; retry shortly"
        )
        answer = error(503, "gateway_busy", message)
        answer.headers["retry-after"] = "1"
        return answer

    def _log_now(self, mark: tuple[str, object]) -> bool:
        """Whether a refusal keyed `mark` is due a log line (once a minute per key)."""
        now = time.monotonic()
        if now - self._logged.get(mark, -_REFUSAL_LOG_EVERY_S) < _REFUSAL_LOG_EVERY_S:
            return False
        self._logged[mark] = now
        return True

    async def over_budget(self, service: str, own_limit: int | None) -> JSONResponse | None:
        """The 429 for a service at its monthly token limit, else `None`.

        The limit is the service's own, else `default_tokens_month`; with
        neither nothing is read. Usage is counted after an answer, so the
        overshoot is bounded by the per-app in-flight cap, not zero. A refusal
        writes no usage row (a flood must not become DB writes) and names only
        the caller's service.
        """
        limit = own_limit or self.settings.default_tokens_month
        if not limit:
            return None
        month = utc_month()
        used = (await self.queries.ai_tokens_in_month(month, service)).get(service, 0)
        event = "ai.budget.exceeded" if used >= limit else "ai.budget.warning"
        if used * 5 >= limit * 4:  # 80 %, or over
            await self._budget_event(service, event, month, limit, used, own_limit)
        if used < limit:
            return None
        if self._log_now((service, "budget")):
            logger.warning(
                "AI gateway: service %s used %d of its %d tokens this month; refusing with 429 "
                "(logged once a minute)",
                service,
                used,
                limit,
            )
        return error(
            429,
            "budget_exceeded",
            f"service '{service}' reached its monthly AI token limit ({used} of {limit} tokens "
            f"in UTC month {month}); it resets on {next_month(month)}-01, or ask for a higher "
            f"limit",
        )

    async def _budget_event(  # noqa: PLR0913 - the event's fields
        self, service: str, event: str, month: str, limit: int, used: int, own: int | None
    ) -> None:
        """Append `event` once per service and UTC month.

        Memory answers repeats without a write; a service's own row keeps the
        month across restarts (`warned_month` / `blocked_month`). One under the
        machine default alone has no row: it may repeat once after a restart.
        """
        mark = (service, event)
        if self._budget_marks.get(mark) == month:
            return
        self._budget_marks[mark] = month
        column = "warned_month" if event == "ai.budget.warning" else "blocked_month"
        if own is not None and not await self.queries.mark_ai_budget(service, column, month):
            return
        recorder = get_recorder()
        if recorder is not None:
            await recorder.record(
                event,
                kind="service",
                service_name=service,
                data={"service": service, "tokens_month": limit, "used": used},
            )


def error(status: int, code: str, message: str) -> JSONResponse:
    """An OpenAI-shaped error envelope."""
    kind = (
        "authentication_error"
        if status == 401
        else "invalid_request_error"
        if status < 500
        else "api_error"
    )
    return JSONResponse(
        {"error": {"message": message, "type": kind, "code": code}}, status_code=status
    )


async def authenticate(
    gw: Gateway, request: Request
) -> tuple[str, dict[str, str] | None, int | None] | None:
    """`(service, models snapshot, own monthly limit)` for a valid `Bearer nk_…`, else `None`."""
    scheme, _, key = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    return await key_grant(gw.queries, key.strip())


async def _read_body(request: Request, limit: int) -> bytes | None:
    """The body, or `None` once it exceeds `limit` bytes (never buffered past it)."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        return None
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            return None
    return bytes(body)


async def declared_models(
    gw: Gateway, service: str, granted: dict[str, str] | None
) -> dict[str, str]:
    """The served models the caller may use, as `{ref: binding name}`.

    `granted` is the snapshot its key was minted with: the container keeps the
    models it was launched against until a relaunch replaces its key, whatever
    the service's config says since (a redeploy rewrites it before the swap).
    A key from before the snapshot reads the service's persisted config (no
    row, as for a deleted service, declares none).
    """
    if granted is not None:
        return granted
    job = await gw.queries.get_service_by_name(service)
    if job is None or job.kind is not JobKind.service:
        return {}
    return declared_ollama_models(parse_job_config(job).get("ai"))


async def _served_model(gw: Gateway, name: str, model: str) -> tuple[str, str] | JSONResponse:
    """`(base_url, key)` of a served model on loopback, or the 503 explaining why not."""
    try:
        # The daemon reaches served models on loopback, not on the bridge.
        resolved = await _resolve_ollama(
            name, AiBindingConfig(provider="ollama", model=model), gw.queries, "127.0.0.1"
        )
    except BindingNotReady as exc:
        return error(503, "model_not_ready", str(exc))
    return resolved.base_url, resolved.api_key


async def _upstream(gw: Gateway, route: AiGatewayRoute) -> tuple[str, str] | JSONResponse:
    """`(base_url, provider_key)` for the route, or the 503 explaining why not."""
    if route.provider == "ollama":
        return await _served_model(gw, route.alias, route.model)
    try:
        key = provider_key(gw.secrets, route.api_key_ref or "")
    except ProviderKeyError as exc:
        return error(503, exc.code, exc.message)
    return (route.base_url or "").rstrip("/"), key


class ProviderKeyError(Exception):
    """A provider key that cannot be used; `code` is `secret_missing` or `secret_invalid`."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def provider_key(secrets: SecretManager | None, ref: str) -> str:
    """The stripped shared-scope provider key `ref` names.

    Shared by the gateway and the control plane's provider calls so the two
    cannot drift. Machine-level: only the shared scope is consulted (no
    per-service override; an unscoped ref resolves nothing). Messages name the
    ref, never the value.

    Raises:
        ProviderKeyError: `secret_missing` (unset or undecryptable) or
            `secret_invalid` (empty, non-ASCII or control characters).
    """
    try:
        res = walk_secret_ref(
            ref,
            service_env=None,
            shared_env=(lambda: secrets.load(SHARED_SCOPE)) if secrets is not None else None,
        )
    except SecretDecryptError:
        raise ProviderKeyError(
            "secret_missing", f"the provider key {ref} cannot be decrypted"
        ) from None
    if res.value is None:
        raise ProviderKeyError(
            "secret_missing",
            f"the provider key {ref} is not set; ask your agent to set it with "
            f"nerdit secrets set --shared",
        )
    key = res.value.strip()
    if not key or not key.isascii() or not key.isprintable():
        raise ProviderKeyError(
            "secret_invalid",
            f"the provider key {ref} is empty or holds non-ASCII or control characters",
        )
    return key


def _tokens(usage: object) -> tuple[int, int]:
    """`(prompt_tokens, completion_tokens)` from an OpenAI `usage` object."""
    if not isinstance(usage, dict):
        return 0, 0

    def count(field: str) -> int:
        value = usage.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            return 0
        return min(value, SQLITE_MAX_INT)  # a wild provider counter must not 500 the answer

    return count("prompt_tokens"), count("completion_tokens")


async def _count(gw: Gateway, service: str, alias: str, usage: object, failed: bool) -> None:
    """Record one request; shielded so a client hanging up mid-answer still counts it."""
    prompt, completion = _tokens(usage)
    record = gw.queries.record_ai_usage(
        service, alias, prompt_tokens=prompt, completion_tokens=completion, upstream_error=failed
    )
    await asyncio.shield(record)


class _SseUsage:
    """Keeps the last `usage` object seen in an SSE stream's `data:` lines.

    Linear in the bytes fed (it runs on the daemon's event loop): only the new
    chunk is split, and a line past `_MAX_SSE_LINE` is skipped up to its
    newline rather than buffered.
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self._dropping = False
        self.usage: object = None

    def feed(self, chunk: bytes) -> None:
        *lines, tail = chunk.split(b"\n")
        for line in lines:
            if not self._dropping:
                self._buf += line
                if len(self._buf) <= _MAX_SSE_LINE:
                    self._line(self._buf)
            self._buf.clear()
            self._dropping = False
        if not self._dropping:
            self._buf += tail
            if len(self._buf) > _MAX_SSE_LINE:
                self._buf.clear()
                self._dropping = True

    def finish(self) -> None:
        if not self._dropping:
            self._line(self._buf)
        self._buf.clear()

    def _line(self, line: bytes | bytearray) -> None:
        line = line.strip()
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        try:
            obj = json.loads(data)
        except (ValueError, RecursionError):
            return
        if isinstance(obj, dict) and isinstance(obj.get("usage"), dict):
            self.usage = obj["usage"]


@dataclass
class _Call:
    """One authenticated, rewritten request ready to go upstream.

    Attributes:
        timeout: Seconds allowed per read and for the whole answer.
        deadline: When the whole answer must be done, on the loop's clock.
    """

    service: str
    alias: str
    request: httpx.Request
    timeout: int
    deadline: float


async def _prepare(
    gw: Gateway, request: Request, path: str, service: str, granted: dict[str, str] | None
) -> _Call | Response:
    """Bound and parse the body, map the alias or own model ref; or the error to answer.

    The call's deadline counts from before the body is read, and the read
    itself is bounded: a trickled body cannot hold the slot (408).
    """
    started = asyncio.get_running_loop().time()
    try:
        async with asyncio.timeout_at(started + gw.settings.upstream_timeout_s):
            body = await _read_body(request, gw.settings.max_body_bytes)
    except TimeoutError:
        return error(
            408,
            "request_timeout",
            f"the request body did not arrive within {gw.settings.upstream_timeout_s}s",
        )
    if body is None:
        return error(
            413, "body_too_large", f"request body exceeds {gw.settings.max_body_bytes} bytes"
        )
    try:
        payload: Any = json.loads(body)
    except (ValueError, RecursionError):
        payload = None
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), str):
        return error(400, "invalid_request", "body must be a JSON object with a string 'model'")
    alias = payload["model"]
    # Only a ref equal to one the caller declares, or a well-formed alias, is
    # looked up or echoed: the body may carry up to `max_body_bytes`, and an
    # error answer is sent outside the in-flight slot. The declared ref wins:
    # any submitter can define an alias, and one named like an untagged ref
    # (`llama3`) must never take over another owner's model traffic.
    well_formed = AI_GATEWAY_ALIAS_RE.fullmatch(alias) is not None
    if (name := (await declared_models(gw, service, granted)).get(alias)) is not None:
        target = await _served_model(gw, name, alias)  # forwarded with `model` as is
    elif well_formed and (route := await gw.queries.get_ai_route(alias)) is not None:
        target = await _upstream(gw, route)
        payload["model"] = route.model
    elif well_formed:
        return error(
            404,
            "alias_not_found",
            f"model alias '{alias}' is not defined on this machine; "
            f"ask your agent to add it with nerdit ai routes set",
        )
    else:
        return error(
            404,
            "alias_not_found",
            "'model' is not a model alias of this machine; "
            "ask your agent to add one with nerdit ai routes set",
        )
    if isinstance(target, Response):
        return target
    base_url, provider_key = target
    stream = payload.get("stream") is True
    if stream and path in ("chat/completions", "completions"):
        options = payload.get("stream_options")
        payload["stream_options"] = {
            **(options if isinstance(options, dict) else {}),
            "include_usage": True,
        }
    headers = {"content-type": "application/json", "authorization": f"Bearer {provider_key}"}
    if "accept" in request.headers:
        headers["accept"] = request.headers["accept"]
    timeout = gw.settings.stream_timeout_s if stream else gw.settings.upstream_timeout_s
    upstream_req = gw.client.build_request(
        "POST",
        f"{base_url}/{path}",
        content=json.dumps(payload).encode(),
        headers=headers,
        timeout=httpx.Timeout(timeout),
    )
    return _Call(service, alias, upstream_req, timeout, started + timeout)


async def forward(gw: Gateway, request: Request, path: str) -> Response:
    """Forward `POST /v1/<path>` upstream and relay the answer, counting usage.

    An authenticated request holds one in-flight slot of its app from before
    its body is read until its answer is sent; over a cap it is refused (503).
    An app at its monthly token limit is refused first (429), holding no slot.
    """
    grant = await authenticate(gw, request)
    if grant is None:
        return error(401, "invalid_api_key", "missing or invalid AI gateway key")
    service, granted, own_limit = grant
    if (refusal := await gw.over_budget(service, own_limit)) is not None:
        return refusal
    if not gw.take(service):
        return gw.busy(service)
    answer: Response | None = None
    try:
        answer = await _forward(gw, request, path, service, granted)
        return answer
    finally:
        if not isinstance(answer, _Stream):  # a `_Stream` releases once it is sent
            gw.release(service)


async def _forward(
    gw: Gateway, request: Request, path: str, service: str, granted: dict[str, str] | None
) -> Response:
    """Everything `forward` does once the slot is held."""
    call = await _prepare(gw, request, path, service, granted)
    if isinstance(call, Response):
        return call
    alias = call.alias
    try:
        async with asyncio.timeout_at(call.deadline):
            upstream = await gw.client.send(call.request, stream=True)
    except httpx.HTTPError as exc:
        logger.warning(
            "AI gateway: upstream unreachable for alias '%s' (service %s): %s",
            alias,
            service,
            type(exc).__name__,
        )
        await gw.queries.record_ai_usage(service, alias, upstream_error=True)
        return error(
            502, "upstream_unreachable", f"the provider for alias '{alias}' is unreachable"
        )
    except TimeoutError:
        await gw.queries.record_ai_usage(service, alias, upstream_error=True)
        return _too_slow(call)

    if not 200 <= upstream.status_code < 300:
        await upstream.aclose()  # the upstream body is never read, logged nor forwarded
        logger.warning(
            "AI gateway: upstream answered %d for alias '%s' (service %s)",
            upstream.status_code,
            alias,
            service,
        )
        await gw.queries.record_ai_usage(service, alias, upstream_error=True)
        status = upstream.status_code if upstream.status_code >= 400 else 502
        answer = error(
            status,
            "upstream_error",
            f"the provider for alias '{alias}' answered HTTP {upstream.status_code}",
        )
        # Keep the provider's backoff hint for the app's SDK (numeric only).
        for name in ("retry-after", "retry-after-ms"):
            value = upstream.headers.get(name, "")
            if value.isascii() and value.isdigit():
                answer.headers[name] = value
        return answer

    content_type = upstream.headers.get("content-type", "application/json")
    if _is_sse(content_type):
        return _Stream(
            gw,
            call,
            _relay(gw, upstream, call),
            status_code=upstream.status_code,
            media_type=content_type,
        )
    return await _buffered(gw, upstream, call, content_type)


class _Stream(StreamingResponse):
    """An answer that holds its app's in-flight slot until Starlette has sent it.

    Released here, not in `_relay`: Starlette can cancel the body before the
    generator starts, and an unstarted generator never runs its `finally`.
    A client that stops reading parks Starlette in `send`, where the relay's
    own deadline never fires, so sending is bounded by the call's deadline
    (plus `_SEND_GRACE_S`) too, and a body left parked at its `yield` is
    closed then (upstream closed, usage counted), not when collected.
    """

    def __init__(
        self,
        gw: Gateway,
        call: _Call,
        content: AsyncGenerator[bytes, None],
        status_code: int,
        media_type: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(content, status_code=status_code, headers=headers, media_type=media_type)
        self._gw, self._call, self._content = gw, call, content

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            async with asyncio.timeout_at(self._call.deadline + _SEND_GRACE_S):
                await super().__call__(scope, receive, send)
        except TimeoutError:
            logger.warning(
                "AI gateway: service %s did not read its answer for alias '%s' within %ds; dropped",
                self._call.service,
                self._call.alias,
                self._call.timeout,
            )
        finally:
            self._gw.release(self._call.service)
            await self._content.aclose()


def _too_slow(call: _Call) -> JSONResponse:
    """The 504 for a provider that missed the call's deadline."""
    logger.warning(
        "AI gateway: the provider for alias '%s' (service %s) did not answer within %ds",
        call.alias,
        call.service,
        call.timeout,
    )
    return error(
        504,
        "upstream_timeout",
        f"the provider for alias '{call.alias}' did not answer within {call.timeout}s",
    )


async def _buffered(
    gw: Gateway, upstream: httpx.Response, call: _Call, content_type: str
) -> Response:
    """Relay a non-SSE answer, bounded by `max_body_bytes` like the request body.

    The answer is buffered in the daemon's memory: a provider must not be able
    to grow the control plane's heap (declared length first, then while reading)
    nor hold the request past its deadline (504, nothing forwarded), and a
    client must not pin it past the slot (sent in pieces under it).
    """
    service, alias = call.service, call.alias
    limit = gw.settings.max_body_bytes
    declared = upstream.headers.get("content-length", "")
    content = bytearray()
    failed = False
    too_large = declared.isdigit() and int(declared) > limit
    try:
        if not too_large:
            async with asyncio.timeout_at(call.deadline):
                async for chunk in upstream.aiter_bytes():
                    content += chunk
                    if len(content) > limit:
                        too_large = True
                        break
    except httpx.HTTPError as exc:
        failed = True
        logger.warning(
            "AI gateway: upstream read failed for alias '%s' (service %s): %s",
            alias,
            service,
            type(exc).__name__,
        )
        return error(502, "upstream_unreachable", f"the provider for alias '{alias}' dropped")
    except TimeoutError:
        failed = True
        return _too_slow(call)
    finally:
        await upstream.aclose()
        usage = None
        if not too_large and not failed:
            try:
                usage = json.loads(bytes(content)).get("usage")
            except (ValueError, AttributeError, RecursionError):
                usage = None
        await _count(gw, service, alias, usage, failed or too_large)
    if too_large:
        logger.warning(
            "AI gateway: upstream answer for alias '%s' (service %s) exceeds %d bytes",
            alias,
            service,
            limit,
        )
        return error(
            502,
            "upstream_too_large",
            f"the provider for alias '{alias}' answered more than {limit} bytes",
        )
    return _Stream(
        gw,
        call,
        _pieces(bytes(content)),
        status_code=upstream.status_code,
        media_type=content_type,
        headers={"content-length": str(len(content))},
    )


async def _pieces(content: bytes) -> AsyncGenerator[bytes, None]:
    for start in range(0, len(content), _PIECE):
        yield content[start : start + _PIECE]


def _is_sse(content_type: str) -> bool:
    """Media type tokens are case-insensitive: `Text/Event-Stream; charset=utf-8` streams."""
    return content_type.split(";", 1)[0].strip().lower() == "text/event-stream"


async def _relay(gw: Gateway, upstream: httpx.Response, call: _Call) -> AsyncGenerator[bytes, None]:
    """Pass SSE bytes through untouched, then count the usage of the last chunk carrying it.

    A client hanging up mid-stream still counts the request (tokens seen so far).
    Past the call's deadline the stream is cut (the client sees it truncated)
    and counted as an upstream error.
    """
    service, alias = call.service, call.alias
    scan = _SseUsage()
    failed = False
    chunks = upstream.aiter_bytes()
    try:
        while True:
            # The deadline fires in this frame's own await: a timeout scope
            # spanning the `yield` would cancel Starlette's task instead.
            async with asyncio.timeout_at(call.deadline):
                try:
                    chunk = await anext(chunks)
                except StopAsyncIteration:
                    break
            scan.feed(chunk)
            yield chunk
    except httpx.HTTPError as exc:
        failed = True
        logger.warning(
            "AI gateway: stream broke for alias '%s' (service %s): %s",
            alias,
            service,
            type(exc).__name__,
        )
    except TimeoutError:
        failed = True
        logger.warning(
            "AI gateway: stream for alias '%s' (service %s) exceeded %ds",
            alias,
            service,
            call.timeout,
        )
    finally:
        await upstream.aclose()
        scan.finish()
        await _count(gw, service, alias, scan.usage, failed)

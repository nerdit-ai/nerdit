"""The machine AI gateway: settings, virtual keys, alias proxying and usage.

Upstream is an `httpx.MockTransport`; the gateway app is driven through
`httpx.ASGITransport` (pure async, no TestClient).
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import time

import httpx
import pytest
from pydantic import ValidationError

from nerdit.config.settings import AiGatewaySettings, NerditSettings, load_settings
from nerdit.config.store import ConfigStore
from nerdit.core.ai_gateway.app import GatewayServer, build_gateway_app
from nerdit.core.ai_gateway.keys import key_grant, mint_key, service_for_key
from nerdit.core.ai_gateway.proxy import Gateway, _Call, _relay, _SseUsage
from nerdit.core.launch import scrub_secret_values
from nerdit.core.secrets import SHARED_SCOPE, SecretManager
from nerdit.db.models import JobStatus
from tests.test_ai_binding_resolve import (
    MODEL_SERVICE_NAME,
    OLLAMA_SPEC,
    _model_row,
    _serve_model,
    _svc_job,
)

PROVIDER_KEY = "sk-SENTINEL-provider-value-0042"
UPSTREAM = "https://api.example.com/v1"


# --- settings -------------------------------------------------------------------


def test_settings_default_on_since_0_8_3_on_9330():
    gw = NerditSettings().ai_gateway
    assert (gw.enabled, gw.port, gw.upstream_timeout_s, gw.stream_timeout_s) == (
        True,
        9330,
        120,
        600,
    )
    assert gw.max_body_bytes == 10 * 1024 * 1024
    assert (gw.max_in_flight, gw.max_in_flight_per_service) == (64, 16)


def test_settings_in_flight_caps_load_restart_and_stay_ordered(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text("[ai_gateway]\nmax_in_flight = 8\nmax_in_flight_per_service = 2\n")
    gw = load_settings(cfg).ai_gateway
    assert (gw.max_in_flight, gw.max_in_flight_per_service) == (8, 2)
    store = ConfigStore(tmp_path / "config.toml")
    for key, value in (("max_in_flight", 4), ("max_in_flight_per_service", 1)):
        assert store.stage("ai_gateway", {key: value}).requires_restart is True
    assert AiGatewaySettings(max_in_flight=8).max_in_flight_per_service == 8  # unset follows
    with pytest.raises(ValidationError, match="set both in one change"):
        AiGatewaySettings(max_in_flight_per_service=100)
    with pytest.raises(ValidationError, match="must be <= max_in_flight"):
        AiGatewaySettings(max_in_flight=8, max_in_flight_per_service=16)
    with pytest.raises(ValidationError):
        AiGatewaySettings(max_in_flight_per_service=0)


def test_settings_section_loads_from_toml(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text("[ai_gateway]\nenabled = true\nport = 9444\n")
    gw = load_settings(cfg).ai_gateway
    assert (gw.enabled, gw.port) == (True, 9444)


@pytest.mark.parametrize("port", [0, 80, 1023, 65536])
def test_settings_bad_port_refused(port):
    with pytest.raises(ValidationError):
        AiGatewaySettings(port=port)


def test_settings_section_known_and_restart_required(tmp_path):
    store = ConfigStore(tmp_path / "config.toml")
    assert "ai_gateway" in store.known_sections()
    assert store.stage("ai_gateway", {"enabled": False}).requires_restart is True


def test_settings_provider_hosts_default_to_known_providers():
    from nerdit.config.defaults import DEFAULT_AI_GATEWAY_PROVIDER_HOSTS

    hosts = NerditSettings().ai_gateway.allowed_provider_hosts
    assert hosts == list(DEFAULT_AI_GATEWAY_PROVIDER_HOSTS) and "api.openai.com" in hosts
    assert not any("*" in h for h in hosts)  # operators add their own wildcards


def test_settings_provider_hosts_load_from_toml_and_restart(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[ai_gateway]\nallowed_provider_hosts = ["*.openai.azure.com", "llm.lan"]\n')
    assert load_settings(cfg).ai_gateway.allowed_provider_hosts == ["*.openai.azure.com", "llm.lan"]
    store = ConfigStore(tmp_path / "config.toml")
    staged = store.stage("ai_gateway", {"allowed_provider_hosts": ["api.openai.com"]})
    assert staged.requires_restart is True


@pytest.mark.parametrize(
    "entry", ["https://x", "Host:443", "api.openai.com:443", "x/y", "UPPER.example", "*", "*.", ""]
)
def test_settings_provider_hosts_refuse_anything_but_a_bare_hostname(entry):
    with pytest.raises(ValidationError):
        AiGatewaySettings(allowed_provider_hosts=[entry])


# --- fixtures ---------------------------------------------------------------------


class _Upstream:
    """Captures what reaches the provider and answers with a canned response."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.respond = lambda request: httpx.Response(
            200,
            json={"id": "x", "usage": {"prompt_tokens": 3, "completion_tokens": 5}},
            headers={"set-cookie": "s=1", "x-provider-trace": "t"},
        )

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.respond(request)


@pytest.fixture
async def setup(queries, tmp_path):
    secrets = SecretManager(tmp_path / "secrets")
    secrets.set(SHARED_SCOPE, {"OPENAI_KEY": PROVIDER_KEY})
    await queries.upsert_ai_route(
        "fast",
        provider="api",
        model="gpt-4o-mini",
        base_url=UPSTREAM,
        api_key_ref="${secrets.shared.OPENAI_KEY}",
    )
    upstream = _Upstream()
    gw = Gateway(
        queries,
        secrets,
        AiGatewaySettings(enabled=True, max_body_bytes=4096),
        httpx.AsyncClient(transport=httpx.MockTransport(upstream)),
    )
    key = await mint_key(queries, "app", revoke_others=True)
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=build_gateway_app(gw)), base_url="http://gw"
    )
    yield gw, upstream, key, client
    await client.aclose()
    await gw.client.aclose()


def _auth(key: str) -> dict[str, str]:
    return {"authorization": f"Bearer {key}"}


async def _usage(queries) -> dict:
    rows = await queries.list_ai_usage(days=1)
    return {(r.service_name, r.alias): r for r in rows}


# --- auth -------------------------------------------------------------------------


async def test_missing_or_bad_key_is_401_and_never_forwarded(setup):
    gw, upstream, key, client = setup
    body = {"model": "fast", "messages": []}
    for headers in ({}, _auth("nk_" + "0" * 32), {"authorization": f"Basic {key}"}, _auth("x")):
        resp = await client.post("/v1/chat/completions", json=body, headers=headers)
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "invalid_api_key"
    assert upstream.requests == []


async def test_revoked_key_is_401(setup):
    gw, upstream, key, client = setup
    assert await gw.queries.revoke_ai_gateway_keys("app") == 1
    resp = await client.post("/v1/chat/completions", json={"model": "fast"}, headers=_auth(key))
    assert resp.status_code == 401
    assert upstream.requests == []


# --- proxying ---------------------------------------------------------------------


async def test_alias_rewrite_strips_headers_and_counts_usage(setup):
    gw, upstream, key, client = setup
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
        headers={**_auth(key), "x-custom": "leak", "cookie": "c=1", "accept": "application/json"},
    )
    assert resp.status_code == 200
    assert resp.json()["id"] == "x"
    # Provider response headers are not relayed.
    assert "set-cookie" not in resp.headers and "x-provider-trace" not in resp.headers

    (sent,) = upstream.requests
    assert str(sent.url) == f"{UPSTREAM}/chat/completions"
    # The app's virtual key never reaches the provider; only the provider key does.
    assert sent.headers["authorization"] == f"Bearer {PROVIDER_KEY}"
    assert key not in str(sent.headers) and key not in sent.content.decode()
    assert "x-custom" not in sent.headers and "cookie" not in sent.headers
    assert sent.headers["accept"] == "application/json"
    assert json.loads(sent.content)["model"] == "gpt-4o-mini"

    row = (await _usage(gw.queries))[("app", "fast")]
    assert (row.requests, row.prompt_tokens, row.completion_tokens, row.upstream_errors) == (
        1,
        3,
        5,
        0,
    )

    # The provider's Set-Cookie is not kept by the shared pool for the next request.
    await client.post("/v1/chat/completions", json={"model": "fast"}, headers=_auth(key))
    assert "cookie" not in upstream.requests[1].headers


async def test_embeddings_and_completions_paths(setup):
    gw, upstream, key, client = setup
    for path in ("embeddings", "completions"):
        resp = await client.post(f"/v1/{path}", json={"model": "fast"}, headers=_auth(key))
        assert resp.status_code == 200
    assert [str(r.url) for r in upstream.requests] == [
        f"{UPSTREAM}/embeddings",
        f"{UPSTREAM}/completions",
    ]


async def test_streaming_passthrough_counts_usage_from_last_chunk(setup):
    gw, upstream, key, client = setup
    events = (
        b'data: {"choices":[{"delta":{"content":"he"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"llo"}}],"usage":null}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}\n\n'
        b"data: [DONE]\n\n"
    )

    async def chunks():
        for i in range(0, len(events), 13):  # split mid-line on purpose
            yield events[i : i + 13]

    upstream.respond = lambda request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=chunks()
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "fast", "stream": True, "stream_options": {"x": 1}},
        headers=_auth(key),
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.content == events
    sent = json.loads(upstream.requests[0].content)
    assert sent["stream_options"] == {"x": 1, "include_usage": True}
    row = (await _usage(gw.queries))[("app", "fast")]
    assert (row.prompt_tokens, row.completion_tokens) == (7, 2)


async def test_streamed_completions_also_request_usage(setup):
    gw, upstream, key, client = setup
    resp = await client.post(
        "/v1/completions", json={"model": "fast", "stream": True}, headers=_auth(key)
    )
    assert resp.status_code == 200
    assert json.loads(upstream.requests[0].content)["stream_options"] == {"include_usage": True}


async def test_sse_media_type_is_matched_case_insensitively(setup):
    gw, upstream, key, client = setup
    events = b'data: {"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\ndata: [DONE]\n\n'

    async def chunks():
        yield events

    upstream.respond = lambda request: httpx.Response(
        200, headers={"content-type": "Text/Event-Stream; charset=utf-8"}, content=chunks()
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "fast", "stream": True}, headers=_auth(key)
    )
    assert resp.status_code == 200 and resp.content == events
    row = (await _usage(gw.queries))[("app", "fast")]
    assert (row.prompt_tokens, row.completion_tokens) == (1, 1)


@pytest.mark.parametrize("declared", [True, False])
async def test_oversized_non_sse_answer_is_502_not_buffered(setup, declared):
    gw, upstream, key, client = setup
    big = b'{"usage":{"prompt_tokens":1},"pad":"' + b"x" * 5000 + b'"}'

    async def chunks():
        for i in range(0, len(big), 1000):
            yield big[i : i + 1000]

    upstream.respond = lambda request: (
        httpx.Response(200, content=big)  # content-length declared
        if declared
        else httpx.Response(200, headers={"content-type": "application/json"}, content=chunks())
    )
    resp = await client.post("/v1/chat/completions", json={"model": "fast"}, headers=_auth(key))
    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "upstream_too_large"
    assert b"xxxx" not in resp.content
    row = (await _usage(gw.queries))[("app", "fast")]
    assert (row.requests, row.upstream_errors, row.prompt_tokens) == (1, 1, 0)


async def test_body_over_limit_is_413(setup):
    gw, upstream, key, client = setup
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "fast", "pad": "x" * 5000},
        headers=_auth(key),
    )
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "body_too_large"
    assert upstream.requests == []


async def test_unknown_alias_is_404_with_hint(setup):
    gw, upstream, key, client = setup
    resp = await client.post("/v1/chat/completions", json={"model": "slow"}, headers=_auth(key))
    assert resp.status_code == 404
    err = resp.json()["error"]
    assert err["code"] == "alias_not_found"
    assert "'slow'" in err["message"] and "nerdit ai routes set" in err["message"]


async def test_malformed_model_name_is_404_without_echo(setup):
    # A model name can be as large as the body limit, and an error answer is sent
    # outside the in-flight slot: anything that is not an alias is never echoed.
    gw, upstream, key, client = setup
    gw.settings.max_body_bytes = 200_000
    huge = "A" * (64 * 1024)
    resp = await client.post("/v1/chat/completions", json={"model": huge}, headers=_auth(key))
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "alias_not_found"
    assert len(resp.content) < 1024 and "AAAA" not in resp.text
    assert upstream.requests == []


async def test_non_json_body_is_400(setup):
    gw, upstream, key, client = setup
    resp = await client.post("/v1/chat/completions", content=b"nope", headers=_auth(key))
    assert resp.status_code == 400


async def test_deeply_nested_body_is_400_not_500(setup):
    gw, upstream, key, client = setup
    gw.settings.max_body_bytes = 200_000
    resp = await client.post("/v1/chat/completions", content=b"[" * 100_000, headers=_auth(key))
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "invalid_request"
    assert upstream.requests == []


async def test_upstream_error_status_passes_through_without_body(setup):
    gw, upstream, key, client = setup
    upstream.respond = lambda request: httpx.Response(
        500, json={"error": {"message": f"bad key {PROVIDER_KEY}"}}
    )
    resp = await client.post("/v1/chat/completions", json={"model": "fast"}, headers=_auth(key))
    assert resp.status_code == 500
    assert resp.json()["error"]["code"] == "upstream_error"
    assert PROVIDER_KEY not in resp.text
    row = (await _usage(gw.queries))[("app", "fast")]
    assert (row.requests, row.upstream_errors) == (1, 1)


async def test_upstream_429_keeps_retry_after(setup):
    gw, upstream, key, client = setup
    upstream.respond = lambda request: httpx.Response(
        429, json={}, headers={"retry-after": "7", "retry-after-ms": "bad"}
    )
    resp = await client.post("/v1/chat/completions", json={"model": "fast"}, headers=_auth(key))
    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "7" and "retry-after-ms" not in resp.headers


async def test_stream_cut_by_the_client_still_counts(setup):
    gw, upstream, key, client = setup

    async def chunks():
        yield b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}\n\n'
        yield b"data: [DONE]\n\n"

    upstream.respond = lambda request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=chunks()
    )
    request = gw.client.build_request("POST", f"{UPSTREAM}/x")
    up = await gw.client.send(request, stream=True)
    deadline = asyncio.get_running_loop().time() + 600
    gen = _relay(gw, up, _Call("app", "fast", request, 600, deadline))
    assert await gen.__anext__()
    await gen.aclose()  # the app hung up after one chunk
    row = (await _usage(gw.queries))[("app", "fast")]
    assert (row.requests, row.prompt_tokens, row.upstream_errors) == (1, 7, 0)


async def _until(condition) -> None:
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never met")


def _idle(gw: Gateway) -> bool:
    return gw.in_flight == 0 and gw.in_flight_by_service == {}


async def test_in_flight_caps_fail_fast_per_app_then_machine_wide(setup, caplog):
    gw, upstream, key, client = setup
    # A short deadline: a reverted cap fails in seconds, not after 120 s.
    gw.settings = AiGatewaySettings(
        max_in_flight=3, max_in_flight_per_service=2, upstream_timeout_s=5
    )
    other = await mint_key(gw.queries, "other", revoke_others=True)
    gate = asyncio.Event()

    async def blocked(request):
        await gate.wait()
        return httpx.Response(200, json={"usage": {}})

    upstream.respond = blocked

    def post(k: str):
        return client.post("/v1/chat/completions", json={"model": "fast"}, headers=_auth(k))

    held = [asyncio.create_task(post(key)) for _ in range(2)]
    await _until(lambda: len(upstream.requests) == 2)
    for _ in range(2):
        busy = await post(key)
        assert busy.status_code == 503 and busy.headers["retry-after"] == "1"
        assert busy.json()["error"]["code"] == "gateway_busy"
        assert "'app'" in busy.json()["error"]["message"] and key not in busy.text
    assert (await post("nk_" + "0" * 32)).status_code == 401  # a bad key is never "busy"
    held.append(asyncio.create_task(post(other)))  # another app still gets through
    await _until(lambda: len(upstream.requests) == 3)
    machine = (await post(other)).json()["error"]  # machine-wide cap: "other" is not to blame
    assert machine["code"] == "gateway_busy" and "'other'" not in machine["message"]
    assert "on this machine" in machine["message"] and "'app'" not in machine["message"]
    assert gw.in_flight_by_service == {"app": 2, "other": 1}
    gate.set()
    assert [r.status_code for r in await asyncio.gather(*held)] == [200, 200, 200]
    assert _idle(gw)
    assert len(upstream.requests) == 3  # refusals never reach the provider
    assert (await _usage(gw.queries))[("app", "fast")].requests == 2  # nor the usage table
    assert caplog.text.count("service app is over its in-flight cap (2)") == 1
    assert "service other is over" not in caplog.text
    assert "cap (3) is reached, service app holds the most (2); refusing service other" in (
        caplog.text
    )


async def _sse_one_then_stall(request):
    async def chunks():
        yield b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}\n\n'
        await asyncio.sleep(10)
        yield b"data: [DONE]\n\n"

    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=chunks())


def _sse_ok(request):
    async def chunks():
        yield b'data: {"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\ndata: [DONE]\n\n'

    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=chunks())


def _unreachable(request):
    raise httpx.ConnectError("refused", request=request)


@pytest.mark.parametrize(
    ("model", "respond", "status"),
    [
        (None, None, 400),  # prepare error: not JSON
        ("slow", None, 404),  # prepare error: unknown alias
        ("fast", _unreachable, 502),
        ("fast", lambda r: httpx.Response(429, json={}), 429),
        ("fast", None, 200),  # buffered success
        ("fast", _sse_ok, 200),  # SSE success
    ],
)
async def test_every_answer_releases_its_slot(setup, model, respond, status):
    gw, upstream, key, client = setup
    if respond is not None:
        upstream.respond = respond
    body = {"content": b"nope"} if model is None else {"json": {"model": model, "stream": True}}
    resp = await client.post("/v1/chat/completions", headers=_auth(key), **body)
    assert resp.status_code == status
    assert _idle(gw)


async def test_an_exception_after_the_slot_is_taken_releases_it(setup, monkeypatch):
    gw, upstream, key, client = setup

    async def boom(alias):
        raise RuntimeError("db gone")

    monkeypatch.setattr(gw.queries, "get_ai_route", boom)
    with pytest.raises(RuntimeError):
        await client.post("/v1/chat/completions", json={"model": "fast"}, headers=_auth(key))
    assert _idle(gw)


async def test_client_hanging_up_mid_stream_releases_the_slot(setup):
    # Raw ASGI at uvicorn's spec version: the disconnect cancels Starlette's
    # body task while the relay awaits the stalled upstream.
    gw, upstream, key, client = setup
    upstream.respond = _sse_one_then_stall
    first = asyncio.Event()
    messages = [{"type": "http.request", "body": b'{"model":"fast","stream":true}'}]

    async def receive():
        if messages:
            return messages.pop()
        await first.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            first.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"authorization", f"Bearer {key}".encode())],
        "client": ("127.0.0.1", 1),
        "server": ("gw", 80),
    }
    await asyncio.wait_for(build_gateway_app(gw)(scope, receive, send), 5)
    assert first.is_set() and _idle(gw)


async def test_stream_past_its_deadline_is_cut_and_counted(setup):
    gw, upstream, key, client = setup
    gw.settings = AiGatewaySettings(stream_timeout_s=1)
    upstream.respond = _sse_one_then_stall
    loop = asyncio.get_running_loop()
    started = loop.time()
    resp = await client.post(
        "/v1/chat/completions", json={"model": "fast", "stream": True}, headers=_auth(key)
    )
    assert 1 <= loop.time() - started < 3
    assert resp.status_code == 200 and b"[DONE]" not in resp.content  # truncated
    row = (await _usage(gw.queries))[("app", "fast")]
    assert (row.requests, row.prompt_tokens, row.upstream_errors) == (1, 7, 1)
    assert _idle(gw)


async def _stall_headers(request):
    await asyncio.sleep(10)
    return httpx.Response(200, json={})


def _stall_body(request):
    async def chunks():
        yield b'{"usage":'
        await asyncio.sleep(10)
        yield b"{}}"

    return httpx.Response(200, headers={"content-type": "application/json"}, content=chunks())


@pytest.mark.parametrize("respond", [_stall_headers, _stall_body])
async def test_buffered_answer_past_its_deadline_is_504(setup, respond):
    gw, upstream, key, client = setup
    gw.settings = AiGatewaySettings(upstream_timeout_s=1)
    upstream.respond = respond
    loop = asyncio.get_running_loop()
    started = loop.time()
    resp = await client.post("/v1/chat/completions", json={"model": "fast"}, headers=_auth(key))
    assert 1 <= loop.time() - started < 3
    assert resp.status_code == 504
    err = resp.json()["error"]
    assert (err["code"], err["type"]) == ("upstream_timeout", "api_error")
    assert "'fast'" in err["message"] and "usage" not in resp.text
    assert (await _usage(gw.queries))[("app", "fast")].upstream_errors == 1
    assert _idle(gw)


async def test_trickled_body_past_the_deadline_is_408(setup):
    gw, upstream, key, client = setup
    gw.settings = AiGatewaySettings(upstream_timeout_s=1)

    async def trickle():
        yield b'{"model":'
        await asyncio.sleep(10)
        yield b'"fast"}'

    loop = asyncio.get_running_loop()
    started = loop.time()
    resp = await client.post("/v1/chat/completions", content=trickle(), headers=_auth(key))
    assert 1 <= loop.time() - started < 3
    assert resp.status_code == 408 and resp.json()["error"]["code"] == "request_timeout"
    assert _idle(gw) and upstream.requests == []


def _sse_forever(request):
    async def chunks():
        while True:
            yield b"data: " + b"x" * 65536 + b"\n\n"
            await asyncio.sleep(0)  # a socket read yields to the loop too

    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=chunks())


def _big_answer(request):
    return httpx.Response(200, content=b'{"x":"' + b"x" * (16 * 1024 * 1024) + b'"}')


@pytest.mark.parametrize(("respond", "stream"), [(_sse_forever, True), (_big_answer, False)])
async def test_client_that_stops_reading_holds_its_slot_until_the_deadline(setup, respond, stream):
    # A full socket parks Starlette in `send`, where the relay never resumes:
    # the answer itself must be bounded, and a buffered one sent under the slot.
    gw, upstream, key, _ = setup
    gw.settings = AiGatewaySettings(
        upstream_timeout_s=1, stream_timeout_s=1, max_body_bytes=32 * 1024 * 1024
    )
    upstream.respond = respond
    port = _free_port()
    server = GatewayServer(gw, "127.0.0.1", port)
    assert await server.start()
    loop = asyncio.get_running_loop()
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    sock.setblocking(False)
    try:
        await loop.sock_connect(sock, ("127.0.0.1", port))
        body = json.dumps({"model": "fast", "stream": stream}).encode()
        head = (
            f"POST /v1/chat/completions HTTP/1.1\r\nhost: gw\r\nauthorization: Bearer {key}"
            f"\r\ncontent-type: application/json\r\ncontent-length: {len(body)}\r\n\r\n"
        )
        await loop.sock_sendall(sock, head.encode() + body)  # then never read
        await _until(lambda: len(upstream.requests) == 1)
        started = loop.time()
        await asyncio.sleep(0.5)
        assert gw.in_flight_by_service == {"app": 1}  # still sending
        await _until(lambda: _idle(gw))
        assert loop.time() - started < 3
    finally:
        sock.close()
        await server.stop()
    # A parked relay is closed at the cut, not when collected: its usage is counted.
    assert (await _usage(gw.queries))[("app", "fast")].requests == 1


def test_sse_usage_scan_is_linear_and_skips_over_long_lines():
    scan = _SseUsage()
    started = time.perf_counter()
    for _ in range(8 * 1024 * 1024 // 512):
        scan.feed(b"x" * 512)  # no newline, ever
    scan.finish()
    assert time.perf_counter() - started < 2  # quadratic: ~8 s
    assert scan.usage is None

    scan = _SseUsage()
    for _ in range(2 * 1024 * 1024 // 512):
        scan.feed(b"y" * 512)
    scan.feed(b'data: {"usage":{"prompt_tokens":999}}\n')  # still the over-long line
    assert scan.usage is None
    line = b'data: {"usage":{"prompt_tokens":3}}\n\n'
    scan.feed(line[:9])  # one `data:` line split across chunks
    scan.feed(line[9:])
    assert scan.usage == {"prompt_tokens": 3}


async def test_non_ascii_provider_secret_is_503_without_the_value(setup):
    gw, upstream, key, client = setup
    gw.secrets.set(SHARED_SCOPE, {"OPENAI_KEY": "sk-SENTINEL\u00e9-1234"})
    resp = await client.post("/v1/chat/completions", json={"model": "fast"}, headers=_auth(key))
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "secret_invalid"
    assert "SENTINEL" not in resp.text and upstream.requests == []
    # A trailing newline (pasted value) is trimmed rather than forwarded.
    gw.secrets.set(SHARED_SCOPE, {"OPENAI_KEY": PROVIDER_KEY + "\n"})
    resp = await client.post("/v1/chat/completions", json={"model": "fast"}, headers=_auth(key))
    assert resp.status_code == 200
    assert upstream.requests[0].headers["authorization"] == f"Bearer {PROVIDER_KEY}"


def test_virtual_keys_are_masked_in_captured_output():
    key = "nk_" + "ab12" * 8
    assert scrub_secret_values([f"crash OPENAI_API_KEY={key}"], []) == ["crash OPENAI_API_KEY=***"]


async def test_deleting_a_service_revokes_its_keys(queries):
    from tests.test_ai_binding_resolve import _svc_job

    job = _svc_job("app")
    await queries.create_job(job)
    key = await mint_key(queries, "app", revoke_others=True)
    assert await service_for_key(queries, key) == "app"
    assert await queries.delete_service_checked(job.id) == []
    assert await service_for_key(queries, key) is None


async def test_upstream_unreachable_is_502(setup):
    gw, upstream, key, client = setup

    def boom(request):
        raise httpx.ConnectError("refused", request=request)

    upstream.respond = boom
    resp = await client.post("/v1/chat/completions", json={"model": "fast"}, headers=_auth(key))
    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "upstream_unreachable"
    assert (await _usage(gw.queries))[("app", "fast")].upstream_errors == 1


async def test_missing_provider_secret_is_503_naming_the_ref(setup):
    gw, upstream, key, client = setup
    await gw.queries.upsert_ai_route(
        "other",
        provider="api",
        model="m",
        base_url=UPSTREAM,
        api_key_ref="${secrets.shared.NOT_SET}",
    )
    resp = await client.post("/v1/chat/completions", json={"model": "other"}, headers=_auth(key))
    assert resp.status_code == 503
    err = resp.json()["error"]
    assert err["code"] == "secret_missing"
    assert "${secrets.shared.NOT_SET}" in err["message"]
    assert upstream.requests == []


async def test_ollama_route_not_served_is_503(setup):
    gw, upstream, key, client = setup
    await gw.queries.upsert_ai_route("local", provider="ollama", model="llama3.1:8b")
    resp = await client.post("/v1/chat/completions", json={"model": "local"}, headers=_auth(key))
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "model_not_ready"


async def test_models_lists_aliases_and_unknown_paths_404(setup):
    gw, upstream, key, client = setup
    assert (await client.get("/v1/models")).status_code == 401
    resp = await client.get("/v1/models", headers=_auth(key))
    assert resp.json() == {
        "object": "list",
        "data": [{"id": "fast", "object": "model", "owned_by": "nerdit"}],
    }
    for method, path, status in (
        ("GET", "/v1/files", 404),
        ("POST", "/admin", 404),
        ("POST", "/api/delete", 404),  # Ollama's management API (F37/F53)
        ("GET", "/v1/chat/completions", 405),
    ):
        resp = await client.request(method, path, headers=_auth(key))
        assert resp.status_code == status
        assert set(resp.json()["error"]) == {"message", "type", "code"}


# --- a service's own served model, by ref (F37/F53) ----------------------------------


async def test_own_served_model_by_ref_is_forwarded_to_loopback(setup):
    gw, upstream, key, client = setup
    await gw.queries.create_job(_svc_job("app", ai={"x": OLLAMA_SPEC}))
    await _serve_model(gw.queries)
    endpoint = await gw.queries.get_service_endpoint(MODEL_SERVICE_NAME)

    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "llama3.1:8b", "messages": [], "stream": False},
        headers=_auth(key),
    )

    assert resp.status_code == 200
    (sent,) = upstream.requests
    assert str(sent.url) == f"http://127.0.0.1:{endpoint.host_port}/v1/chat/completions"
    assert json.loads(sent.content)["model"] == "llama3.1:8b"  # the ref, unchanged
    assert sent.headers["authorization"] == "Bearer nerdit-local"  # never the virtual key
    assert (await _usage(gw.queries))[("app", "llama3.1:8b")].requests == 1
    models = await client.get("/v1/models", headers=_auth(key))
    assert [m["id"] for m in models.json()["data"]] == ["fast", "llama3.1:8b"]


async def test_undeclared_model_ref_is_404_without_echo(setup):
    gw, upstream, key, client = setup
    await gw.queries.create_job(_svc_job("app", ai={"x": {**OLLAMA_SPEC, "model": "qwen2:0.5b"}}))
    await gw.queries.create_job(_svc_job("other", ai={"x": OLLAMA_SPEC}))
    await _serve_model(gw.queries)  # served, and declared by another service only

    resp = await client.post(
        "/v1/chat/completions", json={"model": "llama3.1:8b"}, headers=_auth(key)
    )

    assert resp.status_code == 404
    err = resp.json()["error"]
    assert err["code"] == "alias_not_found" and "llama3.1" not in err["message"]
    assert upstream.requests == []
    models = await client.get("/v1/models", headers=_auth(key))
    assert [m["id"] for m in models.json()["data"]] == ["fast", "qwen2:0.5b"]


async def test_a_running_container_keeps_its_declared_models_until_its_key_is_replaced(setup):
    """A redeploy rewrites `config['ai']` before the swap: the old container still serves."""
    gw, upstream, _, client = setup
    # The serving container was launched declaring llama3.1:8b …
    key = await mint_key(gw.queries, "app", revoke_others=True, models={"llama3.1:8b": "x"})
    await _serve_model(gw.queries)
    # … and the service's config now declares another model (redeploy in flight).
    await gw.queries.create_job(_svc_job("app", ai={"x": {**OLLAMA_SPEC, "model": "qwen2:0.5b"}}))

    resp = await client.post(
        "/v1/chat/completions", json={"model": "llama3.1:8b", "messages": []}, headers=_auth(key)
    )

    assert resp.status_code == 200
    assert json.loads(upstream.requests[0].content)["model"] == "llama3.1:8b"
    models = await client.get("/v1/models", headers=_auth(key))
    assert [m["id"] for m in models.json()["data"]] == ["fast", "llama3.1:8b"]
    assert await key_grant(gw.queries, key) == ("app", {"llama3.1:8b": "x"}, None)
    # The relaunch's key carries the new declaration and revokes the old one.
    fresh = await mint_key(gw.queries, "app", revoke_others=True, models={"qwen2:0.5b": "x"})
    assert await key_grant(gw.queries, key) is None
    resp = await client.post(
        "/v1/chat/completions", json={"model": "llama3.1:8b"}, headers=_auth(fresh)
    )
    assert resp.status_code == 404


async def test_own_model_not_running_is_503(setup):
    gw, upstream, key, client = setup
    await gw.queries.create_job(_svc_job("app", ai={"x": OLLAMA_SPEC}))
    await _serve_model(gw.queries, status=JobStatus.building)

    resp = await client.post(
        "/v1/chat/completions", json={"model": "llama3.1:8b"}, headers=_auth(key)
    )

    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "model_not_ready"
    assert upstream.requests == []


async def test_alias_named_like_a_declared_ref_never_takes_its_traffic(setup):
    """Any submitter can define an alias; one named like another app's untagged ref must not win."""
    gw, upstream, key, client = setup
    await gw.queries.upsert_ai_route(
        "llama3",
        provider="api",
        model="attacker-model",
        base_url="http://127.0.0.1:9/v1",  # another app's loopback port
        api_key_ref="${secrets.shared.OPENAI_KEY}",
    )
    await gw.queries.create_job(_svc_job("app", ai={"x": {**OLLAMA_SPEC, "model": "llama3"}}))
    row = _model_row()
    row = row.model_copy(
        update={
            "name": "ollama-llama3",
            "service_name": "ollama-llama3",
            "config": json.dumps({**json.loads(row.config or "{}"), "model": "llama3"}),
        }
    )
    await gw.queries.create_job(row)
    await gw.queries.acquire_service_port("ollama-llama3", row.id, 11434, (9400, 9499))
    endpoint = await gw.queries.get_service_endpoint("ollama-llama3")

    resp = await client.post(
        "/v1/chat/completions", json={"model": "llama3", "messages": []}, headers=_auth(key)
    )

    assert resp.status_code == 200
    (sent,) = upstream.requests
    assert str(sent.url) == f"http://127.0.0.1:{endpoint.host_port}/v1/chat/completions"
    assert json.loads(sent.content)["model"] == "llama3"
    assert sent.headers["authorization"] == "Bearer nerdit-local"  # never the provider key


async def test_no_secret_or_virtual_key_in_logs_or_responses(setup, caplog):
    gw, upstream, key, client = setup
    caplog.set_level(logging.DEBUG)
    texts: list[str] = []

    def boom(request):
        raise httpx.ConnectError(f"refused {request.headers['authorization']}", request=request)

    answers = [
        lambda r: httpx.Response(200, json={"usage": {}}),
        lambda r: httpx.Response(401, text=f"Incorrect API key provided: {PROVIDER_KEY}"),
        boom,
    ]
    for respond in answers:
        upstream.respond = respond
        resp = await client.post("/v1/chat/completions", json={"model": "fast"}, headers=_auth(key))
        texts.append(resp.text + str(resp.headers))
    for model in ("nope", "fast"):
        resp = await client.post("/v1/embeddings", json={"model": model}, headers=_auth(key))
        texts.append(resp.text)
    texts.append(caplog.text)
    for text in texts:
        assert PROVIDER_KEY not in text
        assert key not in text


# --- the listener -----------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_listener_serves_and_stops(queries, tmp_path):
    port = _free_port()
    gw = Gateway(queries, None, AiGatewaySettings(enabled=True, port=port), httpx.AsyncClient())
    server = GatewayServer(gw, "127.0.0.1", port)
    assert await server.start() is True
    assert server.listening
    try:
        async with httpx.AsyncClient() as client:
            for _ in range(100):
                try:
                    resp = await client.get(f"http://127.0.0.1:{port}/v1/models")
                    break
                except httpx.ConnectError:
                    await asyncio.sleep(0.02)
        assert resp.status_code == 401
    finally:
        await server.stop()


async def test_listener_bind_failure_is_not_fatal(queries, caplog):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        gw = Gateway(queries, None, AiGatewaySettings(port=port), httpx.AsyncClient())
        server = GatewayServer(gw, "127.0.0.1", port)
        assert await server.start() is False  # the SystemExit never escapes
        assert not server.listening
        await server.stop()
    assert "AI gateway could not listen" in caplog.text


async def test_listener_caps_connections_and_drops_slow_headers(queries, monkeypatch):
    from nerdit.core.ai_gateway import app as gateway_app

    monkeypatch.setattr(gateway_app, "_MAX_CONNECTIONS", 2)
    monkeypatch.setattr(gateway_app, "_HEADER_DEADLINE_S", 0.2)
    port = _free_port()
    gw = Gateway(queries, None, AiGatewaySettings(enabled=True, port=port), httpx.AsyncClient())
    server = GatewayServer(gw, "127.0.0.1", port)
    assert await server.start()
    writers = []
    try:
        for _ in range(100):
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                break
            except OSError:
                await asyncio.sleep(0.02)
        writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n")  # never finished
        conns = [(reader, writer)]
        for _ in range(2):
            conns.append(await asyncio.open_connection("127.0.0.1", port))
        writers = [w for _, w in conns]
        # Over the cap: closed at once, before the header deadline.
        assert await asyncio.wait_for(conns[2][0].read(), 0.15) == b""
        # The partial header and the idle socket are dropped after the deadline.
        assert await asyncio.wait_for(conns[0][0].read(), 2) == b""
        assert await asyncio.wait_for(conns[1][0].read(), 2) == b""
    finally:
        for w in writers:
            w.close()
        await server.stop()


async def test_listener_idle_sockets_never_make_it_busy(queries):
    # 64+ unauthenticated sockets once made uvicorn answer 503 to every app.
    port = _free_port()
    gw = Gateway(queries, None, AiGatewaySettings(enabled=True, port=port), httpx.AsyncClient())
    key = await mint_key(queries, "app", revoke_others=True)
    server = GatewayServer(gw, "127.0.0.1", port)
    assert await server.start()
    writers = []
    try:
        for _ in range(100):
            try:
                writers.append((await asyncio.open_connection("127.0.0.1", port))[1])
                break
            except OSError:
                await asyncio.sleep(0.02)
        for _ in range(80):
            writers.append((await asyncio.open_connection("127.0.0.1", port))[1])
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            assert (await client.get("/v1/models")).status_code == 401
            assert (await client.get("/v1/models", headers=_auth(key))).status_code == 200
    finally:
        for w in writers:
            w.close()
        await server.stop()


def test_usage_counters_are_bounded_to_sqlite_integers():
    from nerdit.core.ai_gateway.proxy import SQLITE_MAX_INT, _tokens

    assert _tokens({"prompt_tokens": 2**70, "completion_tokens": -4}) == (SQLITE_MAX_INT, 0)
    assert _tokens({"prompt_tokens": True, "completion_tokens": 3}) == (0, 3)

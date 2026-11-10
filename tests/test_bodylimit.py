"""BodyLimitMiddleware's default cap on mutating requests (security lot 14, F113)."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI, Request

from nerdit.config.defaults import DEFAULT_JSON_BODY_BYTES, WORKSPACE_MAX_BODY_BYTES
from nerdit.core.link.frames import MAX_BODY_BYTES_CEILING
from nerdit.daemon.bodylimit import MULTIPART_SLACK_BYTES, BodyLimitMiddleware

UPLOAD_MAX = 512


async def _send(method: str, path: str, headers: dict[str, str]) -> tuple[int, dict, list[str]]:
    """Drive the bound with a hand-built scope: httpx would recompute the length."""
    called: list[str] = []
    app = FastAPI()

    @app.api_route("/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def _spy(request: Request) -> dict:
        called.append(request.method)
        return {}

    app.add_middleware(BodyLimitMiddleware, max_upload_bytes=UPLOAD_MAX)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
        "client": ("127.0.0.1", 1),
        "server": ("localhost", 80),
    }
    sent: list[dict] = []

    async def receive() -> dict:
        if called:  # the route may read its (empty) body; the bound never may
            return {"type": "http.request", "body": b"", "more_body": False}
        raise AssertionError("the body was read before the bound decided")

    async def send(message: dict) -> None:
        sent.append(message)

    await app(scope, receive, send)
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return sent[0]["status"], json.loads(body) if body else {}, called


def test_default_cap_matches_the_tunnel_ceiling():
    assert DEFAULT_JSON_BODY_BYTES == MAX_BODY_BYTES_CEILING


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
@pytest.mark.asyncio
async def test_over_declared_mutation_is_413_before_the_route(method):
    declared = str(DEFAULT_JSON_BODY_BYTES + 1)
    status, body, called = await _send(
        method, "/api/config/apps/x/deploy", {"content-length": declared}
    )
    assert status == 413
    assert body["code"] == "payload_too_large"
    assert body["limit"] == DEFAULT_JSON_BODY_BYTES
    assert called == []


@pytest.mark.parametrize(
    ("method", "headers", "status"),
    [
        ("PUT", {"transfer-encoding": "chunked"}, 411),
        ("POST", {"content-length": "nope"}, 411),
        ("POST", {"content-length": str(DEFAULT_JSON_BODY_BYTES)}, 200),
        ("DELETE", {}, 200),  # a bare DELETE: no length, no framing, no body
        ("POST", {}, 200),
        ("GET", {"content-length": str(10 * DEFAULT_JSON_BODY_BYTES)}, 200),
    ],
    ids=["chunked", "unparseable", "at-cap", "bare-delete", "bare-post", "get"],
)
@pytest.mark.asyncio
async def test_default_bucket(method, headers, status):
    got, body, called = await _send(method, "/api/services/demo", headers)
    assert got == status, body
    if status == 411:
        assert body["code"] == "length_required"
        assert called == []
    else:
        assert called == [method]


@pytest.mark.parametrize(
    ("method", "path", "declared", "status"),
    [
        ("PUT", "/api/workspaces/demo/files", None, 411),
        ("PUT", "/api/workspaces/demo/files", str(WORKSPACE_MAX_BODY_BYTES), 200),
        ("PUT", "/api/workspaces/demo/files", str(WORKSPACE_MAX_BODY_BYTES + 1), 413),
        ("POST", "/api/deploy", None, 411),
        ("POST", "/api/deploy", str(UPLOAD_MAX + MULTIPART_SLACK_BYTES), 200),
        ("POST", "/api/deploy", str(UPLOAD_MAX + MULTIPART_SLACK_BYTES + 1), 413),
    ],
)
@pytest.mark.asyncio
async def test_explicit_tables_keep_their_limits_and_strict_411(method, path, declared, status):
    headers = {} if declared is None else {"content-length": declared}
    got, body, _ = await _send(method, path, headers)
    assert got == status, body

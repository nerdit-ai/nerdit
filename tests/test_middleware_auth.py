"""Tests for ScopedTokenAuthMiddleware (P1 / S3).

Uses ``AsyncMock`` queries under the Starlette TestClient (the working pattern
from test_api.py) so there is no real aiosqlite connection crossing event
loops. The denial-audit and last_used_at behaviours are asserted via the mock.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

import nerdit.daemon.middleware as mw
from nerdit.core.project_identity import PROJECT_DELEGATION_HEADER
from nerdit.daemon.auth import current_principal, hash_token
from nerdit.daemon.errors import RequestIdMiddleware, register_error_handlers
from nerdit.daemon.middleware import AUTH_FAILURE_LIMIT, ScopedTokenAuthMiddleware, _is_public
from nerdit.daemon.sse import still_authorized
from nerdit.db.models import ApiToken, TokenRole

RAW = "rawtoken-value"


def _queries(token_obj: ApiToken | None = None) -> AsyncMock:
    q = AsyncMock()
    q.get_api_token_by_hash = AsyncMock(return_value=token_obj)
    q.insert_audit_log = AsyncMock()
    q.touch_api_token = AsyncMock()
    return q


def _scoped_token(role: TokenRole = TokenRole.submitter) -> ApiToken:
    return ApiToken(
        id="tok-1",
        name="ci-bot",
        role=role,
        token_hash=hash_token(RAW),
        max_gpus=4,
        max_concurrent_jobs=2,
    )


def _make_app(*, token: str | None = "secret", queries: AsyncMock | None = None) -> FastAPI:
    app = FastAPI()
    register_error_handlers(app)
    app.state.event_bus = MagicMock()

    @app.get("/whoami")
    def whoami(request: Request) -> dict:
        p = current_principal(request)
        return {
            "name": p.name,
            "role": p.role.value,
            "token_id": p.token_id,
            "max_gpus": p.max_gpus,
        }

    @app.post("/mutate")
    def mutate(request: Request) -> dict:
        p = current_principal(request)
        return {"name": p.name, "role": p.role.value, "token_id": p.token_id}

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    # Keeps the re-check a long-lived stream would call later, for the test.
    @app.get("/reauth")
    async def reauth(request: Request) -> dict:
        app.state.reauth = getattr(request.state, "reauth", None)
        return {"present": app.state.reauth is not None, "ok": await still_authorized(request)}

    # `_is_public` exempts /health for every method; the Origin gate must not.
    @app.post("/health")
    def health_post() -> dict:
        return {"ok": True}

    app.add_middleware(
        ScopedTokenAuthMiddleware,
        token=token,
        get_queries=(lambda: queries) if queries is not None else None,
    )
    app.add_middleware(RequestIdMiddleware)
    return app


# --- bypass principals --------------------------------------------------------


def test_no_token_configured_yields_local_principal():
    client = TestClient(
        _make_app(token=None), base_url="http://127.0.0.1", raise_server_exceptions=False
    )
    assert client.get("/whoami").json()["name"] == "local"
    # Local is admin → mutation passes too.
    assert client.post("/mutate").json()["role"] == "admin"


def test_tokenless_rejects_non_loopback_host():
    app = _make_app(token=None)
    evil = TestClient(app, base_url="http://evil.example", raise_server_exceptions=False)
    resp = evil.get("/whoami")
    assert resp.status_code == 421
    assert resp.json()["code"] == "invalid_host"
    assert evil.get("/health").status_code == 200
    for host in ("127.0.0.1", "localhost:9321", "[::1]:9321"):
        resp = evil.get("/whoami", headers={"host": host})
        assert resp.status_code == 200, host


# --- tokenless browser writes: Origin / Fetch Metadata gate (F67, F84) ------


def _tokenless_client(q: AsyncMock | None = None) -> TestClient:
    return TestClient(
        _make_app(token=None, queries=q),
        base_url="http://127.0.0.1:9321",
        raise_server_exceptions=False,
    )


@pytest.mark.parametrize("path", ["/mutate", "/health"])
@pytest.mark.parametrize(
    "headers",
    [
        {"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"},
        {"Sec-Fetch-Site": "same-site"},
        {"Origin": "http://192.168.1.20:8080"},
        # F84: an app deployed on another loopback port, in a browser that
        # sends no Fetch Metadata.
        {"Origin": "http://127.0.0.1:3000"},
        {"Origin": "http://localhost:9321"},
        {"Origin": "null"},
        {"Origin": "http://[::1"},
    ],
    ids=[
        "cross-site",
        "same-site",
        "lan-origin",
        "loopback-other-port",
        "loopback-other-name",
        "opaque-origin",
        "malformed-origin",
    ],
)
def test_tokenless_refuses_browser_writes_from_another_site(headers, path):
    q = _queries()
    client = _tokenless_client(q)
    resp = client.post(path, headers=headers)
    assert resp.status_code == 403
    body = resp.json()
    assert body["code"] == "origin_forbidden"
    assert body["detail"] == {}
    assert _denied_calls(q) == []
    events = _denial_events(client.app)
    assert [(e["status_code"], e["action"]) for e in events] == [(403, "auth.denied")]


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Origin": "http://127.0.0.1:9321", "Sec-Fetch-Site": "same-origin"},
        # The Vite proxy keeps the page's Host; the scheme is not compared.
        {"Origin": "http://localhost:5173", "Host": "localhost:5173"},
        {"Origin": "https://127.0.0.1:9321"},
        {"Origin": "http://[::1]:9321", "Host": "[::1]:9321", "Sec-Fetch-Site": "none"},
    ],
    ids=["no-origin", "dashboard", "dev-server", "https-front", "ipv6-loopback"],
)
def test_tokenless_keeps_loopback_and_non_browser_writes(headers):
    resp = _tokenless_client().post("/mutate", headers=headers)
    assert resp.status_code == 200
    assert resp.json()["role"] == "admin"


def test_tokenless_serves_cross_site_reads():
    headers = {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}
    assert _tokenless_client().get("/whoami", headers=headers).status_code == 200


def test_legacy_global_token_yields_legacy_admin():
    client = TestClient(_make_app(queries=_queries()), raise_server_exceptions=False)
    body = client.get("/whoami", headers={"Authorization": "Bearer secret"}).json()
    assert body["name"] == "legacy-admin"
    assert body["role"] == "admin"


def test_public_path_skips_auth():
    client = TestClient(_make_app(queries=_queries()), raise_server_exceptions=False)
    assert client.get("/health").status_code == 200
    # The schema is public; Swagger UI is gone (lot 18) and so is its exemption.
    assert _is_public("/api/openapi.json", "GET") and not _is_public("/api/docs", "GET")
    assert not _is_public("/docs", "GET") and not _is_public("/openapi.json", "GET")


# --- scoped token resolution + state propagation ------------------------------


def test_valid_scoped_token_attaches_role_principal_visible_to_route():
    q = _queries(_scoped_token(TokenRole.submitter))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    body = client.get("/whoami", headers={"Authorization": f"Bearer {RAW}"}).json()
    # Principal set by the (outer) middleware is visible to the route.
    assert body["token_id"] == "tok-1"
    assert body["role"] == "submitter"
    assert body["max_gpus"] == 4
    # Looked up by hash, never plaintext.
    q.get_api_token_by_hash.assert_awaited_once_with(hash_token(RAW))


def test_unknown_or_revoked_token_returns_403_invalid_token():
    q = _queries(None)  # get_api_token_by_hash filters revoked → None
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    resp = client.get("/whoami", headers={"Authorization": "Bearer bogus"})
    assert resp.status_code == 403
    assert resp.json()["code"] == "invalid_token"


# --- header validation --------------------------------------------------------


def test_missing_header_returns_401():
    client = TestClient(_make_app(queries=_queries()), raise_server_exceptions=False)
    resp = client.get("/whoami")
    assert resp.status_code == 401
    assert resp.json()["code"] == "unauthenticated"


def test_bad_auth_format_returns_401():
    client = TestClient(_make_app(queries=_queries()), raise_server_exceptions=False)
    resp = client.get("/whoami", headers={"Authorization": "Token x"})
    assert resp.status_code == 401
    assert resp.json()["code"] == "invalid_auth_format"


def test_empty_bearer_never_matches_an_empty_token():
    """F1: `Bearer ` (trailing space kept by httptools) against `token=""`."""
    client = TestClient(_make_app(token="", queries=_queries()), raise_server_exceptions=False)
    resp = client.post("/mutate", headers={"Authorization": "Bearer "})
    assert resp.status_code == 401
    assert resp.json()["code"] == "invalid_auth_format"


@pytest.mark.parametrize("path", ["/whoami", "/health"])
@pytest.mark.parametrize("token", ["secret", None])
def test_duplicate_authorization_refused_before_any_lookup(path, token):
    """F19: a second Authorization header is refused, never first-value resolved."""
    q = _queries(_scoped_token(TokenRole.readonly))
    client = TestClient(_make_app(token=token, queries=q), raise_server_exceptions=False)
    resp = client.get(
        path, headers=[("Authorization", f"Bearer {RAW}"), ("Authorization", "Bearer secret")]
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["code"] == "auth.duplicate_authorization"
    assert body["hint"] == "Send exactly one Authorization header."
    assert body["detail"] == {}
    assert RAW not in resp.text and "Bearer" not in body["message"]
    q.get_api_token_by_hash.assert_not_called()
    assert _denied_calls(q) == []
    assert [e["status_code"] for e in _denial_events(client.app)] == [400]


# --- coarse readonly gate -----------------------------------------------------


def test_readonly_token_blocked_on_mutation():
    q = _queries(_scoped_token(TokenRole.readonly))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    resp = client.post("/mutate", headers={"Authorization": f"Bearer {RAW}"})
    assert resp.status_code == 403
    body = resp.json()
    assert body["code"] == "forbidden"
    # English message + empty-object ``detail`` (pre-route denial shape).
    assert body["message"] == "This token is read-only and cannot perform this operation."
    assert body["detail"] == {}


def test_readonly_token_allowed_on_safe_read():
    q = _queries(_scoped_token(TokenRole.readonly))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    resp = client.get("/whoami", headers={"Authorization": f"Bearer {RAW}"})
    assert resp.status_code == 200
    assert resp.json()["role"] == "readonly"


# --- denial audit (Auth is outermost; logs its own denials) -------------------


def _denied_calls(q: AsyncMock) -> list[dict]:
    return [
        c.kwargs for c in q.insert_audit_log.await_args_list if c.kwargs.get("result") == "denied"
    ]


def _denial_events(app: FastAPI) -> list[dict]:
    return [c.args[0] for c in app.state.event_bus.publish.call_args_list]


def test_invalid_token_writes_no_row_but_reaches_the_bus():
    """F9/F70: an unattributed denial is not persisted; the live mirror keeps it."""
    q = _queries(None)
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    client.post("/mutate", headers={"Authorization": "Bearer bogus"})
    assert _denied_calls(q) == []
    [event] = _denial_events(client.app)
    assert (event["type"], event["status_code"]) == ("audit.auth.denied", 403)
    assert event["principal_id"] is None


def test_missing_header_writes_no_row_but_reaches_the_bus():
    q = _queries()
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    client.post("/mutate")
    assert _denied_calls(q) == []
    [event] = _denial_events(client.app)
    assert (event["action"], event["status_code"]) == ("auth.denied", 401)


def test_identical_unattributed_denials_log_once_per_window(caplog):
    q = _queries(None)
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    with caplog.at_level(logging.INFO, logger="nerdit.daemon.middleware"):
        for _ in range(2):
            client.post("/mutate", headers={"Authorization": "Bearer bogus"})
        client.post("/mutate")
    lines = [r.getMessage() for r in caplog.records if r.name == "nerdit.daemon.middleware"]
    assert lines == [
        "Refused an unauthenticated request: 403 invalid_token (repeats unlogged for 60s)",
        "Refused an unauthenticated request: 401 unauthenticated (repeats unlogged for 60s)",
    ]


def test_readonly_gate_writes_denied_audit_row_with_principal():
    q = _queries(_scoped_token(TokenRole.readonly))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    client.post("/mutate", headers={"Authorization": f"Bearer {RAW}"})
    denials = _denied_calls(q)
    assert len(denials) == 1
    assert denials[0]["status_code"] == 403
    assert denials[0]["principal_id"] == "tok-1"
    assert denials[0]["principal_role"] == "readonly"
    # A principal-bearing denial keeps its route-derived action.
    assert denials[0]["action"] == "POST /mutate"


def test_unauthenticated_denial_action_is_constant():
    # The caller-chosen path never reaches the event: bounded cardinality.
    q = _queries(None)
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    client.post("/services/abc123def456/stop", headers={"Authorization": "Bearer bogus"})
    [event] = _denial_events(client.app)
    assert event["action"] == "auth.denied"
    assert event["target_id"] is None


# --- F69: per-source failed-bearer counter ------------------------------------


def _fake_clock(monkeypatch) -> list[float]:
    """Patch only the middleware's clock (the event loop keeps the real one)."""
    now = [1000.0]
    monkeypatch.setattr(mw, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


def test_failed_bearers_from_one_source_get_429_then_recover(monkeypatch):
    now = _fake_clock(monkeypatch)
    q = _queries(None)
    app = _make_app(queries=q)
    attacker = TestClient(app, raise_server_exceptions=False, client=("10.0.0.1", 1))
    bad = {"Authorization": "Bearer bogus"}

    for _ in range(AUTH_FAILURE_LIMIT):
        assert attacker.post("/mutate", headers=bad).status_code == 403
    resp = attacker.post("/mutate", headers=bad)
    assert resp.status_code == 429
    assert resp.json()["code"] == "auth.rate_limited"
    assert resp.headers["Retry-After"] == "60"
    assert "bogus" not in resp.text
    # Refused before any lookup, even with the right token.
    assert q.get_api_token_by_hash.await_count == AUTH_FAILURE_LIMIT
    assert attacker.get("/whoami", headers={"Authorization": "Bearer secret"}).status_code == 429
    # Public paths and header-less requests are not throttled.
    assert attacker.get("/health", headers=bad).status_code == 200
    assert attacker.get("/whoami").status_code == 401

    other = TestClient(app, raise_server_exceptions=False, client=("10.0.0.2", 1))
    assert other.get("/whoami", headers={"Authorization": "Bearer secret"}).status_code == 200

    now[0] += 59.5
    assert attacker.post("/mutate", headers=bad).headers["Retry-After"] == "1"
    now[0] += 1
    assert attacker.post("/mutate", headers=bad).status_code == 403


@pytest.mark.parametrize("good", ["secret", RAW], ids=["legacy", "scoped"])
def test_success_resets_the_source_and_missing_headers_never_count(monkeypatch, good):
    _fake_clock(monkeypatch)
    q = _queries(None)
    q.get_api_token_by_hash.side_effect = lambda digest: (
        _scoped_token() if digest == hash_token(RAW) else None
    )
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    bad = {"Authorization": "Bearer bogus"}

    for _ in range(AUTH_FAILURE_LIMIT + 1):
        assert client.post("/mutate").status_code == 401
    for _ in range(AUTH_FAILURE_LIMIT - 1):
        client.post("/mutate", headers=bad)
    assert client.get("/whoami", headers={"Authorization": f"Bearer {good}"}).status_code == 200
    for _ in range(AUTH_FAILURE_LIMIT):
        assert client.post("/mutate", headers=bad).status_code == 403
    assert client.post("/mutate", headers=bad).status_code == 429


def test_stale_tunnel_bearers_count_toward_the_lockout(monkeypatch):
    """A token-less, link-enabled daemon counts a lapsed capability like a bad bearer."""
    _fake_clock(monkeypatch)
    app = _make_app(token=None, queries=_queries())
    app.state.link_manager = SimpleNamespace(validate_capability=lambda bearer, role: False)
    client = TestClient(app, base_url="http://127.0.0.1:9321", raise_server_exceptions=False)
    stale = {"Authorization": "Bearer lapsed-capability"}

    for _ in range(AUTH_FAILURE_LIMIT):
        assert client.post("/mutate", headers=stale).status_code == 403
    resp = client.post("/mutate", headers=stale)
    assert (resp.status_code, resp.json()["code"]) == (429, "auth.rate_limited")
    assert resp.headers["Retry-After"] == "60"


# --- F3: the re-check a long-lived stream runs every heartbeat -----------------


def _reauth(app: FastAPI, headers: dict | None = None) -> dict:
    client = TestClient(app, base_url="http://127.0.0.1:9321", raise_server_exceptions=False)
    resp = client.get("/reauth", headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_scoped_reauth_fails_once_revoked_expired_or_role_changed():
    q = _queries(_scoped_token(TokenRole.admin))
    app = _make_app(queries=q)
    assert _reauth(app, {"Authorization": f"Bearer {RAW}"}) == {"present": True, "ok": True}
    recheck = app.state.reauth

    for row, ok in (
        (None, False),  # revoked or rotated: the hash lookup no longer resolves
        (_expiring_token(-1, TokenRole.admin), False),
        (_scoped_token(TokenRole.readonly), False),
        (_scoped_token(TokenRole.admin), True),
    ):
        q.get_api_token_by_hash.return_value = row
        assert asyncio.run(recheck()) is ok
    # The re-check is not a request: no denial row, no last_used_at stamp.
    q.insert_audit_log.assert_not_awaited()
    q.touch_api_token.assert_not_awaited()


def test_legacy_reauth_is_present_and_accepts_the_configured_token():
    app = _make_app(token="secret")
    assert _reauth(app, {"Authorization": "Bearer secret"}) == {"present": True, "ok": True}


def _link_app(live: dict) -> FastAPI:
    app = _make_app(token=None, queries=_queries())
    app.state.link_manager = SimpleNamespace(
        validate_capability=lambda bearer, role: role == "submitter" and bearer == live["cap"],
        status=lambda: SimpleNamespace(node_id="node-1"),
    )
    return app


def test_link_reauth_follows_the_live_capability():
    live = {"cap": "cap-1"}
    app = _link_app(live)
    assert _reauth(app, {"Authorization": "Bearer cap-1"}) == {"present": True, "ok": True}
    # Binds the app, not the request: no request -> state -> closure -> request cycle.
    assert app.state.reauth.args[0] is app
    live["cap"] = "cap-2"  # relink: the old capability is dead
    assert asyncio.run(app.state.reauth()) is False


def test_project_delegation_reauth_follows_the_live_capability(monkeypatch):
    async def narrow(request, principal, headers):
        return replace(principal, project_id="proj-1")

    monkeypatch.setattr(mw, "narrow_project_request", narrow)
    live = {"cap": "cap-1"}
    app = _link_app(live)
    headers = {"Authorization": "Bearer cap-1", PROJECT_DELEGATION_HEADER: "proj-1"}
    assert _reauth(app, headers) == {"present": True, "ok": True}
    app.state.link_manager = None  # link disabled mid-stream
    assert asyncio.run(app.state.reauth()) is False


def test_local_requests_carry_no_reauth():
    assert _reauth(_make_app(token=None)) == {"present": False, "ok": True}


# --- throttled last_used_at ---------------------------------------------------


def test_mutation_touches_last_used_at():
    q = _queries(_scoped_token(TokenRole.submitter))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    client.post("/mutate", headers={"Authorization": f"Bearer {RAW}"})
    q.touch_api_token.assert_awaited_once_with("tok-1")


def test_safe_get_does_not_touch_last_used_at():
    q = _queries(_scoped_token(TokenRole.submitter))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    client.get("/whoami", headers={"Authorization": f"Bearer {RAW}"})
    q.touch_api_token.assert_not_awaited()


def test_repeated_mutations_throttle_touch():
    q = _queries(_scoped_token(TokenRole.submitter))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    for _ in range(3):
        client.post("/mutate", headers={"Authorization": f"Bearer {RAW}"})
    # Throttled to one write within the 60s window.
    q.touch_api_token.assert_awaited_once()


def test_first_touch_fires_when_monotonic_below_interval(monkeypatch):
    """Regression: on a freshly-booted host monotonic() can be < the throttle
    interval; the first touch must still fire (it was wrongly skipped when the
    'last' default was 0.0)."""
    # Simulate a host that booted ~5s ago: monotonic() well under the 60s window.
    monkeypatch.setattr(mw.time, "monotonic", lambda: 5.0)
    q = _queries(_scoped_token(TokenRole.submitter))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    client.post("/mutate", headers={"Authorization": f"Bearer {RAW}"})
    q.touch_api_token.assert_awaited_once_with("tok-1")


# --- non-ASCII bearer: an ordinary denial, not a 500 --------------------------

# Starlette decodes header bytes as latin-1, so any byte above 0x7f reaches the
# middleware as a non-ASCII ``str``. Compared as ``str`` that raised TypeError
# inside the outermost middleware — a bare 500 outside the envelope handlers,
# with no denial row. httpx refuses non-ASCII ``str`` header values, so the raw
# bytes go on the wire the way a curl or an h11 parse would deliver them.
_NON_ASCII_BEARERS = [b"Bearer caf\xc3\xa9", b"Bearer \xe9"]


@pytest.mark.parametrize("method,path", [("GET", "/whoami"), ("POST", "/mutate")])
@pytest.mark.parametrize("bearer", _NON_ASCII_BEARERS)
def test_non_ascii_bearer_is_an_ordinary_invalid_token_denial(method, path, bearer):
    q = _queries(None)
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)

    resp = client.request(method, path, headers={b"authorization": bearer})

    assert resp.status_code == 403
    body = resp.json()
    assert body["code"] == "invalid_token"
    assert body["detail"] == {}
    assert [e["status_code"] for e in _denial_events(client.app)] == [403]


# --- I1: fail-closed default when no principal was attached -------------------


def test_current_principal_defaults_to_anonymous_readonly():
    """A request that never went through the auth middleware is non-privileged."""
    from starlette.datastructures import State

    from nerdit.daemon.auth import ANONYMOUS, current_principal, require_role
    from nerdit.daemon.errors import NerditError
    from nerdit.db.models import TokenRole

    class _Bare:
        # No ``principal`` set on state — simulates a missing/reordered middleware.
        state = State()

    req = _Bare()
    assert current_principal(req) is ANONYMOUS
    assert current_principal(req).role == TokenRole.readonly
    # readonly is denied where submitter/admin is required (fail-closed).
    try:
        require_role(req, TokenRole.submitter, TokenRole.admin)
        raise AssertionError("expected NerditError")
    except NerditError as exc:
        assert exc.status_code == 403


# --- P25 D-P25-1/2: token expiry at the resolution choke point ----------------


def _expiring_token(delta_s: float, role: TokenRole = TokenRole.submitter) -> ApiToken:
    """A scoped token whose ``expires_at`` is ``delta_s`` from now (UTC-aware)."""
    from datetime import UTC, datetime, timedelta

    return ApiToken(
        id="tok-1",
        name="ci-bot",
        role=role,
        token_hash=hash_token(RAW),
        expires_at=datetime.now(UTC) + timedelta(seconds=delta_s),
    )


def test_null_expiry_authenticates_forever():
    """The anti-bricking default: NULL ``expires_at`` never expires."""
    q = _queries(_scoped_token())
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    resp = client.get("/whoami", headers={"Authorization": f"Bearer {RAW}"})
    assert resp.status_code == 200


def test_future_expiry_authenticates():
    q = _queries(_expiring_token(60))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    resp = client.get("/whoami", headers={"Authorization": f"Bearer {RAW}"})
    assert resp.status_code == 200


def test_past_expiry_is_denied_with_token_expired():
    q = _queries(_expiring_token(-1))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    resp = client.post("/mutate", headers={"Authorization": f"Bearer {RAW}"})
    assert resp.status_code == 403
    body = resp.json()
    assert body["code"] == "token_expired"
    # Pre-route denial envelope shape: ``detail`` is an empty OBJECT.
    assert body["detail"] == {}
    assert "message" in body


def test_expiry_applies_to_safe_reads_too():
    """Expiry is not method-scoped: a GET is denied exactly like a POST."""
    q = _queries(_expiring_token(-1))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    resp = client.get("/whoami", headers={"Authorization": f"Bearer {RAW}"})
    assert resp.status_code == 403
    assert resp.json()["code"] == "token_expired"


def test_expired_readonly_token_gets_token_expired_not_forbidden():
    """Ordering is load-bearing: the expiry check precedes the readonly gate."""
    q = _queries(_expiring_token(-1, TokenRole.readonly))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    resp = client.post("/mutate", headers={"Authorization": f"Bearer {RAW}"})
    assert resp.status_code == 403
    assert resp.json()["code"] == "token_expired"


def test_expired_token_does_not_stamp_last_used_at():
    """Ordering: the expiry check precedes ``_touch``."""
    q = _queries(_expiring_token(-1))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    client.post("/mutate", headers={"Authorization": f"Bearer {RAW}"})
    q.touch_api_token.assert_not_awaited()


def test_expired_denial_row_carries_real_attribution():
    """(D-P25-2) The row stays resolvable precisely so the audit keeps the identity."""
    q = _queries(_expiring_token(-1))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    client.post("/mutate", headers={"Authorization": f"Bearer {RAW}"})
    denials = _denied_calls(q)
    assert len(denials) == 1
    assert denials[0]["status_code"] == 403
    assert denials[0]["principal_id"] == "tok-1"
    assert denials[0]["principal_role"] == "submitter"


def test_expired_denial_message_names_the_admin_remint_path():
    """The remediation must never point at an endpoint the caller can no longer reach."""
    q = _queries(_expiring_token(-1))
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    resp = client.post("/mutate", headers={"Authorization": f"Bearer {RAW}"})
    message = resp.json()["message"]
    assert "cannot rotate itself" in message
    assert "nerdit token create" in message
    # The public expiry instant is named; the token id and hash never are.
    assert "tok-1" not in message
    assert hash_token(RAW) not in message


def test_expired_token_is_denied_on_the_mcp_mount_too():
    """(P13c) The readonly gate's boundary-exact MCP exemption does NOT cover expiry.

    An MCP POST is transport framing rather than a mutation, which is why the
    coarse readonly gate skips it — but an expired credential must not be able
    to open a session at all.
    """
    q = _queries(_expiring_token(-1, TokenRole.readonly))
    app = _make_app(queries=q)

    @app.post("/api/mcp")
    def _mcp(request: Request) -> dict:  # pragma: no cover - must never run
        return {"reached": True}

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post("/api/mcp", headers={"Authorization": f"Bearer {RAW}"})
    assert resp.status_code == 403
    assert resp.json()["code"] == "token_expired"


def test_readonly_mcp_framing_still_passes_when_not_expired():
    """Positive control for the test above: the P13c exemption is intact."""
    q = _queries(_scoped_token(TokenRole.readonly))
    app = _make_app(queries=q)

    @app.post("/api/mcp")
    def _mcp(request: Request) -> dict:
        return {"reached": True}

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post("/api/mcp", headers={"Authorization": f"Bearer {RAW}"})
    assert resp.status_code == 200
    assert resp.json() == {"reached": True}


def test_naive_stored_expiry_does_not_500_the_middleware():
    """A hand-edited tz-naive ``expires_at`` is coerced to UTC, never compared raw."""
    from datetime import datetime

    token = _scoped_token()
    # Unambiguously past in every timezone, so the assertion pins the coercion
    # (no TypeError) rather than a local-vs-UTC offset.
    naive = datetime(2020, 1, 1, 0, 0)  # noqa: DTZ001 — the hand-edited shape under test
    token = token.model_copy(update={"expires_at": naive})
    q = _queries(token)
    client = TestClient(_make_app(queries=q), raise_server_exceptions=False)
    resp = client.post("/mutate", headers={"Authorization": f"Bearer {RAW}"})
    assert resp.status_code == 403
    assert resp.json()["code"] == "token_expired"


# --- P25 D-P25-3: scope + expiry never touch the bypass sentinels -------------


def test_legacy_admin_sentinel_carries_no_scope_or_expiry():
    from nerdit.daemon.auth import LEGACY_ADMIN, LOCAL

    for sentinel in (LEGACY_ADMIN, LOCAL):
        assert sentinel.scope_services is None
        assert sentinel.expires_at is None
        assert sentinel.in_scope("anything") is True


def test_legacy_global_token_passes_even_when_a_row_would_be_expired():
    """The legacy branch short-circuits before the scoped-token lookup entirely."""
    q = _queries(_expiring_token(-1))
    client = TestClient(_make_app(token="secret", queries=q), raise_server_exceptions=False)
    resp = client.post("/mutate", headers={"Authorization": "Bearer secret"})
    assert resp.status_code == 200
    assert resp.json()["name"] == "legacy-admin"


def test_local_bypass_passes_with_no_queries_at_all():
    client = TestClient(
        _make_app(token=None), base_url="http://127.0.0.1", raise_server_exceptions=False
    )
    resp = client.post("/mutate")
    assert resp.status_code == 200
    assert resp.json()["name"] == "local"


def test_principal_in_scope_semantics():
    """``None`` grants everything; an empty frozenset grants nothing."""
    from nerdit.daemon.auth import Principal

    unscoped = Principal(token_id="t", name="n", role=TokenRole.submitter)
    assert unscoped.in_scope("api") is True

    scoped = Principal(
        token_id="t", name="n", role=TokenRole.submitter, scope_services=frozenset({"api"})
    )
    assert scoped.in_scope("api") is True
    assert scoped.in_scope("worker") is False

    empty = Principal(token_id="t", name="n", role=TokenRole.submitter, scope_services=frozenset())
    assert empty.in_scope("api") is False


def test_scope_column_reaches_the_principal_as_a_frozenset():
    q = _queries(
        ApiToken(
            id="tok-1",
            name="ci-bot",
            role=TokenRole.submitter,
            token_hash=hash_token(RAW),
            scope_services=["api", "worker"],
        )
    )
    seen: dict = {}
    app = _make_app(queries=q)

    @app.get("/scope")
    def _scope(request: Request) -> dict:
        seen["principal"] = current_principal(request)
        return {"ok": True}

    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/scope", headers={"Authorization": f"Bearer {RAW}"}).status_code == 200
    principal = seen["principal"]
    assert principal.scope_services == frozenset({"api", "worker"})
    assert principal.in_scope("api") and not principal.in_scope("db")

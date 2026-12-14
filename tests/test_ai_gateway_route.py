"""Route tests for `/ai-gateway/*`: roles, scopes, alias owners, idempotency, the
base_url / provider-host / secret-ref gates, the alias-in-use 409, key metadata
and usage, and that no secret-shaped input reaches a response or an audit row.

The `test_variables_route` harness: a real in-memory database under the real
auth, audit and idempotency middleware. DNS is a seam (`_resolve`), so no test
leaves the machine.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from nerdit.config.defaults import DEFAULT_AI_GATEWAY_PROVIDER_HOSTS
from nerdit.config.settings import (
    AiGatewaySettings,
    DaemonSettings,
    ModelsSettings,
    NotificationsSettings,
    ProxySettings,
)
from nerdit.core.secrets import SHARED_SCOPE, SecretManager
from nerdit.daemon.audit import AuditMiddleware
from nerdit.daemon.auth import Principal, hash_token
from nerdit.daemon.errors import RequestIdMiddleware, register_error_handlers
from nerdit.daemon.idempotency import IdempotencyMiddleware
from nerdit.daemon.middleware import ScopedTokenAuthMiddleware
from nerdit.daemon.routes import ai_gateway as route_module
from nerdit.daemon.routes.ai_gateway import router
from nerdit.db.database import Database
from nerdit.db.models import ApiToken, Job, JobKind, JobStatus, TokenRole
from nerdit.db.queries import Queries
from tests.test_projects_route import A_RAW, B_RAW, LEGACY, RO_RAW, SCOPED_RAW, _auth, _Env

SENTINEL = "sk-live-SENTINEL-4b1e"
_DNS = {
    "api.example.com": ["93.184.216.34"],
    "lan.example.com": ["192.168.1.20"],
    "mixed.example.com": ["93.184.216.34", "10.0.0.5"],
    "localhost": ["127.0.0.1", "::1"],
    "evil.example": ["93.184.216.35"],
    "example.com": ["93.184.216.36"],
    "api.openai.com": ["162.159.140.245"],
    "api.anthropic.com": ["160.79.104.10"],
    "api.openai.com.": ["162.159.140.245"],
    "eu.api.example.com": ["93.184.216.37"],
    "rebind.example.net": ["127.0.0.1"],  # answers loopback now, a host of its own later
    "bridge.example.net": ["172.17.0.1"],
}


@pytest.fixture
async def env(monkeypatch, tmp_path):
    def fake_resolve(host: str, port: int) -> list[str]:
        if host in _DNS:
            return _DNS[host]
        try:
            import ipaddress

            return [str(ipaddress.ip_address(host))]
        except ValueError:
            raise OSError("no such host") from None

    monkeypatch.setattr(route_module, "_resolve", fake_resolve)
    db = Database(":memory:")
    await db.connect()
    await db.init_schema()
    queries = Queries(db)
    for raw, tid, role, scope in (
        (A_RAW, "tok-a", TokenRole.submitter, None),
        (B_RAW, "tok-b", TokenRole.submitter, None),
        (SCOPED_RAW, "tok-scoped", TokenRole.submitter, ["asso"]),
        (RO_RAW, "tok-ro", TokenRole.readonly, None),
    ):
        await queries.create_api_token(
            ApiToken(id=tid, name=tid, role=role, token_hash=hash_token(raw), scope_services=scope)
        )
    app = FastAPI()
    register_error_handlers(app)
    app.include_router(router)
    app.state.queries = queries
    app.state.secret_manager = SecretManager(tmp_path / "secrets")
    app.state.settings = SimpleNamespace(
        models=ModelsSettings(bridge_host="172.17.0.1"),
        ai_gateway=AiGatewaySettings(  # the "stored while off" shape
            enabled=False,
            allowed_provider_hosts=[*DEFAULT_AI_GATEWAY_PROVIDER_HOSTS, "*.example.com"],
        ),
        daemon=DaemonSettings(),
        proxy=ProxySettings(admin_addr="localhost:2019"),  # the TCP opt-in is an own listener
        notifications=NotificationsSettings(),
    )
    app.add_middleware(IdempotencyMiddleware, get_queries=lambda: queries)
    app.add_middleware(
        AuditMiddleware,
        get_queries=lambda: queries,
        get_event_bus=lambda: SimpleNamespace(publish=lambda e: None),
    )
    app.add_middleware(ScopedTokenAuthMiddleware, token=LEGACY, get_queries=lambda: queries)
    app.add_middleware(RequestIdMiddleware)
    e = _Env(app, queries, db)
    async with e.client:
        yield e
    await db.close()


_API = {
    "provider": "api",
    "model": "openai/gpt-4o-mini",
    "base_url": "https://api.example.com/v1",
    "api_key_ref": "${secrets.shared.OPENROUTER_API_KEY}",
}


async def _put(env, alias, body, *, raw=LEGACY, idem="k1"):
    headers = {**_auth(raw), **({"Idempotency-Key": idem} if idem else {})}
    return await env.client.put(f"/ai-gateway/routes/{alias}", json=body, headers=headers)


async def test_admin_creates_then_replaces_an_alias_and_reads_see_it(env):
    resp = await _put(env, "fast", _API)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["created"] is True and body["enabled"] is False  # stored while off
    assert body["route"]["api_key_ref"] == "${secrets.shared.OPENROUTER_API_KEY}"
    again = await _put(env, "fast", {**_API, "model": "openai/gpt-4o"}, idem="k2")
    assert again.json()["created"] is False and again.json()["route"]["model"] == "openai/gpt-4o"

    listed = await env.client.get("/ai-gateway/routes", headers=_auth(RO_RAW))
    assert [r["alias"] for r in listed.json()["routes"]] == ["fast"]
    state = (await env.client.get("/ai-gateway", headers=_auth(RO_RAW))).json()
    assert state == {
        "enabled": False,
        "listening": False,
        "host": "172.17.0.1",
        "port": 9330,
        "base_url": "http://172.17.0.1:9330/v1",
        "routes": 1,
    }
    audits = await env.audit("ai_gateway.route_set")
    assert audits[0] == (
        "fast",
        {
            "alias": "fast",
            "provider": "api",
            "model": "openai/gpt-4o-mini",
            "base_url_host": "api.example.com",
            "api_key_ref_name": "OPENROUTER_API_KEY",
        },
    )


async def test_writes_take_submitter_refuse_readonly_and_put_needs_an_idempotency_key(env):
    assert (await _put(env, "fast", _API, raw=RO_RAW)).status_code == 403
    resp = await env.client.delete("/ai-gateway/keys/web", headers=_auth(RO_RAW))
    assert resp.status_code == 403
    resp = await _put(env, "fast", _API, idem=None)
    assert resp.status_code == 400 and resp.json()["code"] == "idempotency_key_required"
    assert await env.queries.get_ai_route("fast") is None
    # 0.8.3 (D-P31-5): a submitter -- a hosted box's tunnel principal -- writes aliases.
    assert (await _put(env, "fast", _API, raw=A_RAW)).status_code == 200
    resp = await env.client.delete("/ai-gateway/routes/fast", headers=_auth(A_RAW))
    assert resp.status_code == 200, resp.text
    assert await env.queries.get_ai_route("fast") is None


@pytest.mark.parametrize(
    ("alias", "body", "code"),
    [
        ("Fast", _API, "ai_gateway.alias_invalid"),
        ("a" * 33, _API, "ai_gateway.alias_invalid"),
        ("fast", {**_API, "base_url": "http://api.example.com/v1"}, "ai_gateway.base_url_invalid"),
        ("fast", {**_API, "base_url": "https://lan.example.com/v1"}, "ai_gateway.base_url_invalid"),
        (
            "fast",
            {**_API, "base_url": "https://mixed.example.com/v1"},
            "ai_gateway.base_url_invalid",
        ),
        ("fast", {**_API, "base_url": "https://169.254.169.254/v1"}, "ai_gateway.base_url_invalid"),
        (
            "fast",
            {**_API, "base_url": "https://[::ffff:10.0.0.1]/v1"},
            "ai_gateway.base_url_invalid",
        ),
        ("fast", {**_API, "base_url": "https://nowhere.invalid/v1"}, "ai_gateway.base_url_invalid"),
        # The daemon's own listeners: its API, Caddy's admin, the gateway itself.
        ("fast", {**_API, "base_url": "http://127.0.0.1:9321/api"}, "ai_gateway.base_url_invalid"),
        (
            "fast",
            {**_API, "base_url": "http://localhost:2019/config"},
            "ai_gateway.base_url_invalid",
        ),
        ("fast", {**_API, "base_url": "http://172.17.0.1:9330/v1"}, "ai_gateway.base_url_invalid"),
        ("fast", {**_API, "base_url": "ftp://api.example.com/v1"}, "ai_gateway.base_url_invalid"),
        (
            "fast",
            {**_API, "base_url": "https://api.example.com/v1\x00x"},
            "ai_gateway.base_url_invalid",
        ),
        (
            "fast",
            {**_API, "base_url": "https://api.example.com/v1?k=1"},
            "ai_gateway.base_url_invalid",
        ),
        ("fast", {k: v for k, v in _API.items() if k != "base_url"}, "ai_gateway.base_url_invalid"),
        (
            "fast",
            {**_API, "api_key_ref": "${secrets.OPENROUTER_API_KEY}"},
            "ai_gateway.secret_ref_invalid",
        ),
        (
            "fast",
            {k: v for k, v in _API.items() if k != "api_key_ref"},
            "ai_gateway.secret_ref_invalid",
        ),
        (
            "local",
            {"provider": "ollama", "model": "llama3", "base_url": "https://api.example.com/v1"},
            "ai_gateway.base_url_invalid",
        ),
        (
            "local",
            {"provider": "ollama", "model": "llama3", "api_key_ref": _API["api_key_ref"]},
            "ai_gateway.secret_ref_invalid",
        ),
    ],
)
async def test_refusals_are_structured_and_store_nothing(env, alias, body, code):
    resp = await _put(env, alias, body)
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == code
    assert await env.queries.list_ai_routes() == []


@pytest.mark.parametrize("raw", [LEGACY, A_RAW])
async def test_local_http_and_ollama_routes_are_accepted(env, raw):
    # A local server is open to a submitter too: no provider host list applies.
    for alias, url in (
        ("loop", "http://127.0.0.1:8080/v1"),
        ("bridge", "http://172.17.0.1:8080/v1"),
        ("lh", "http://localhost:11434/v1"),
    ):
        resp = await _put(env, alias, {**_API, "base_url": url}, raw=raw, idem=alias)
        assert resp.status_code == 200, resp.text
    resp = await _put(env, "local", {"provider": "ollama", "model": "llama3:8b"}, raw=raw, idem="o")
    assert resp.status_code == 200 and resp.json()["route"]["base_url"] is None


async def test_no_secret_shaped_input_reaches_a_response_or_the_audit(env):
    attempts = [
        {**_API, "api_key_ref": SENTINEL},  # a literal key where its reference belongs
        {**_API, "base_url": f"https://user:{SENTINEL}@api.example.com/v1"},
        {"provider": "api", "api_key_ref": SENTINEL},  # pydantic 422 (missing model)
        {**_API, "api_key_ref": SENTINEL, "extra": SENTINEL},
    ]
    for i, body in enumerate(attempts):
        resp = await _put(env, "fast", body, idem=f"s{i}")
        assert resp.status_code == 422, resp.text
        assert SENTINEL not in resp.text
    cursor = await env.db.conn.execute("SELECT params_redacted FROM audit_log")
    assert all(SENTINEL not in (row[0] or "") for row in await cursor.fetchall())


# --- scopes, owners and provider hosts -------------------------------------------

LINK_RAW, PROJECT_RAW = "link-raw", "project-raw"
_LINK = Principal(token_id="link:n1", name="node-link", role=TokenRole.submitter)


@pytest.fixture
def tunnel(monkeypatch):
    """Serve `LINK_RAW` as the node-link principal and `PROJECT_RAW` as a project-scoped one.

    No relay runs here; REST refuses a project principal on these paths before
    any route (the delegation allowlist), so the route gate is defence in depth.
    """
    principals = {
        f"Bearer {LINK_RAW}": _LINK,
        f"Bearer {PROJECT_RAW}": Principal(
            token_id="link:n1", name="node-link", role=TokenRole.submitter, project_id="prj_1"
        ),
    }
    monkeypatch.setattr(
        ScopedTokenAuthMiddleware, "_link_principal", lambda self, req, h: principals.get(h)
    )


async def _owner(env, alias):
    route = await env.queries.get_ai_route(alias)
    return route.owner_token_id if route else None


@pytest.mark.parametrize("raw", [SCOPED_RAW, PROJECT_RAW])
async def test_scoped_tokens_neither_write_nor_probe_aliases(env, monkeypatch, tunnel, raw):
    assert (await _put(env, "fast", _API)).status_code == 200
    seen = _provider(monkeypatch, lambda r: httpx.Response(200, json={"data": []}))
    for resp in (
        await _put(env, "fast", {**_API, "model": "m2"}, raw=raw, idem="s1"),
        await _put(env, "mine", _API, raw=raw, idem="s2"),
        await env.client.delete("/ai-gateway/routes/fast?force=true", headers=_auth(raw)),
        await env.client.post(_MODELS, json=_MODELS_BODY, headers=_auth(raw)),
    ):
        assert resp.status_code == 403, resp.text
        assert resp.json()["code"] == "forbidden"
        assert "'ai-gateway'" in resp.json()["message"]
    assert [r.alias for r in await env.queries.list_ai_routes()] == ["fast"]
    assert (await env.queries.get_ai_route("fast")).model == _API["model"]
    assert seen == []


async def test_the_unscoped_link_principal_writes_and_owns_aliases(env, monkeypatch, tunnel):
    env.app.state.secret_manager.set(SHARED_SCOPE, {"OPENROUTER_API_KEY": SENTINEL})
    _provider(monkeypatch, lambda r: httpx.Response(200, json={"data": [{"id": "m"}]}))
    resp = await env.client.post(_MODELS, json=_MODELS_BODY, headers=_auth(LINK_RAW))
    assert resp.status_code == 200, resp.text
    assert (await _put(env, "fast", _API, raw=LINK_RAW)).status_code == 200
    assert await _owner(env, "fast") == "link:n1"
    resp = await env.client.delete("/ai-gateway/routes/fast", headers=_auth(LINK_RAW))
    assert resp.status_code == 200, resp.text


async def test_only_the_owner_or_an_admin_replaces_or_removes_an_alias(env):
    assert (await _put(env, "fast", _API, raw=A_RAW)).json()["created"] is True
    assert await _owner(env, "fast") == "tok-a"
    resp = await _put(env, "fast", {**_API, "model": "m-b"}, raw=B_RAW, idem="b")
    assert resp.status_code == 403 and resp.json()["code"] == "forbidden"
    await _gateway_app(env, "web", "fast")  # B must not learn who uses it either
    resp = await env.client.delete("/ai-gateway/routes/fast", headers=_auth(B_RAW))
    assert resp.status_code == 403 and "web" not in resp.text
    assert (await env.queries.get_ai_route("fast")).model == _API["model"]
    # An admin replaces it and leaves the owner as it is.
    resp = await _put(env, "fast", {**_API, "model": "m-admin"}, idem="adm")
    assert resp.status_code == 200 and resp.json()["created"] is False
    assert await _owner(env, "fast") == "tok-a"
    resp = await env.client.delete("/ai-gateway/routes/fast?force=true", headers=_auth(LEGACY))
    assert resp.status_code == 200, resp.text  # an admin removes it too
    assert (await _put(env, "fast", {**_API, "model": "m-a"}, raw=A_RAW, idem="a")).is_success
    resp = await env.client.delete("/ai-gateway/routes/fast?force=true", headers=_auth(A_RAW))
    assert resp.status_code == 200, resp.text
    assert await env.queries.get_ai_route("fast") is None
    # The audit params carry no token id.
    for _, params in await env.audit("ai_gateway.route_set"):
        assert "tok-a" not in json.dumps(params)


async def test_an_alias_from_before_ownership_is_claimed_by_its_next_writer(env):
    await env.queries.upsert_ai_route("old", provider="ollama", model="m1")  # NULL owner
    assert await _owner(env, "old") is None
    resp = await _put(env, "old", {"provider": "ollama", "model": "m2"}, raw=B_RAW)
    assert resp.status_code == 200 and resp.json()["created"] is False
    assert await _owner(env, "old") == "tok-b"
    resp = await _put(env, "old", {"provider": "ollama", "model": "m3"}, raw=A_RAW, idem="a")
    assert resp.status_code == 403
    await env.queries.upsert_ai_route("older", provider="ollama", model="m1")
    resp = await env.client.delete("/ai-gateway/routes/older", headers=_auth(A_RAW))
    assert resp.status_code == 200, resp.text


async def test_an_alias_an_id_less_admin_creates_is_admin_only(env):
    # LEGACY_ADMIN has no token id: a NULL owner would read as claimable.
    assert (await _put(env, "fast", _API)).status_code == 200
    assert await _owner(env, "fast") == "admin:"
    assert (await _put(env, "fast", _API, raw=A_RAW, idem="a")).status_code == 403
    resp = await env.client.delete("/ai-gateway/routes/fast", headers=_auth(A_RAW))
    assert resp.status_code == 403
    resp = await env.client.delete("/ai-gateway/routes/fast", headers=_auth(LEGACY))
    assert resp.status_code == 200


async def test_the_owner_is_judged_under_the_write_lock(env):
    """The queries refuse a stranger even when a route's earlier read was stale."""
    q = env.queries
    assert await q.upsert_ai_route("fast", provider="ollama", model="m1", owner_token_id="a")
    assert (
        await q.upsert_ai_route("fast", provider="ollama", model="m2", owner_token_id="b") is None
    )
    assert await q.delete_ai_route("fast", token_id="b") is None
    assert (await q.get_ai_route("fast")).model == "m1"
    replaced = await q.upsert_ai_route(
        "fast", provider="ollama", model="m3", owner_token_id="b", admin=True
    )
    assert replaced is False and await _owner(env, "fast") == "a"
    assert await q.delete_ai_route("fast", token_id="a") is True
    assert await q.delete_ai_route("fast", token_id="a") is False


async def test_no_view_carries_the_owner_id(env):
    resp = await _put(env, "fast", _API, raw=A_RAW)
    assert "owner_token_id" not in resp.json()["route"] and "tok-a" not in resp.text
    listed = await env.client.get("/ai-gateway/routes", headers=_auth(RO_RAW))
    assert "owner_token_id" not in listed.json()["routes"][0] and "tok-a" not in listed.text


async def test_off_list_provider_hosts_are_admin_only(env):
    evil = {**_API, "base_url": "https://evil.example/v1"}
    for alias, body in (
        ("evil", evil),
        ("apex", {**_API, "base_url": "https://example.com/v1"}),  # `*.example.com` is not its apex
        ("plain", {**_API, "base_url": "http://evil.example/v1"}),
        ("gone", {**_API, "base_url": "https://nowhere.invalid/v1"}),  # 403, no resolver oracle
    ):
        resp = await _put(env, alias, body, raw=A_RAW, idem=alias)
        assert resp.status_code == 403, resp.text
        assert resp.json()["code"] == "ai_gateway.provider_host_forbidden"
        assert "[ai_gateway].allowed_provider_hosts" in resp.json()["hint"]
    assert "'evil.example'" in (await _put(env, "evil", evil, raw=A_RAW)).json()["message"]
    assert await env.queries.list_ai_routes() == []
    # An admin is unbounded; the listed hosts (defaults, `*.` subdomains) take a submitter.
    assert (await _put(env, "evil", evil, idem="adm")).status_code == 200
    for alias, url in (
        ("oa", "https://api.openai.com/v1"),
        ("case", "https://API.OpenAI.com/v1"),
        ("dot", "https://api.openai.com./v1"),
        ("deep", "https://eu.api.example.com/v1"),
    ):
        resp = await _put(env, alias, {**_API, "base_url": url}, raw=A_RAW, idem=alias)
        assert resp.status_code == 200, resp.text
    # A listed host keeps the anti-SSRF 422.
    resp = await _put(env, "lan", {**_API, "base_url": "https://lan.example.com/v1"}, raw=A_RAW)
    assert resp.status_code == 422 and resp.json()["code"] == "ai_gateway.base_url_invalid"


async def test_a_name_that_resolves_locally_still_meets_the_host_list(env):
    # The proxy re-resolves per call: only an IP literal, localhost or the bridge
    # host names a non-admin's local server, so DNS rebinding cannot carry a key off-list.
    for alias, url in (
        ("rb", "https://rebind.example.net/v1"),
        ("rbh", "http://rebind.example.net:8080/v1"),
        ("rbb", "http://bridge.example.net:8080/v1"),
    ):
        resp = await _put(env, alias, {**_API, "base_url": url}, raw=A_RAW, idem=alias)
        assert resp.status_code == 403, resp.text
        assert resp.json()["code"] == "ai_gateway.provider_host_forbidden"
        body = {**_MODELS_BODY, "base_url": url}
        resp = await env.client.post(_MODELS, json=body, headers=_auth(A_RAW))
        assert resp.status_code == 403, resp.text
    assert await env.queries.list_ai_routes() == []
    resp = await _put(env, "rbh", {**_API, "base_url": "http://rebind.example.net:8080/v1"})
    assert resp.status_code == 200, resp.text  # an admin's local server may be any name


async def test_provider_models_refuse_an_off_list_host_before_any_call(env, monkeypatch):
    env.app.state.secret_manager.set(SHARED_SCOPE, {"OPENROUTER_API_KEY": SENTINEL})
    seen = _provider(monkeypatch, lambda r: httpx.Response(200, json={"data": []}))
    monkeypatch.setattr(route_module, "provider_key", lambda *a: pytest.fail("key read"))
    body = {**_MODELS_BODY, "base_url": "https://evil.example/v1"}
    resp = await env.client.post(_MODELS, json=body, headers=_auth(A_RAW))
    assert resp.status_code == 403 and resp.json()["code"] == "ai_gateway.provider_host_forbidden"
    assert seen == []


async def _gateway_app(
    env, name: str, alias: str, desired: str = "running", owner: str | None = None
) -> None:
    job = Job(
        id=f"job-{name}"[:12],
        name=name,
        service_name=name,
        kind=JobKind.service,
        gpu_count=0,
        status=JobStatus.running,
        desired_state=desired,
        restart_policy="always",
        submitted_by_token=owner,
        config=json.dumps(
            {"image": "demo:1", "ai": {"default": {"provider": "gateway", "model": alias}}}
        ),
    )
    await env.queries.reserve_service_for_token(job, admin=True)


async def _env_app(env, name: str, ref: str, owner: str | None = None) -> None:
    job = Job(
        id=f"job-{name}"[:12],
        name=name,
        service_name=name,
        kind=JobKind.service,
        gpu_count=0,
        status=JobStatus.running,
        desired_state="stopped",  # a stopped app still counts: its next launch would read it
        restart_policy="always",
        submitted_by_token=owner,
        config=json.dumps({"image": "demo:1", "env": {"K": ref}}),
    )
    await env.queries.reserve_service_for_token(job, admin=True)


async def test_alias_refuses_a_key_an_app_already_reads(env):
    """F48 mirror: names only the caller's apps, counts the others, stores nothing."""
    await _env_app(env, "mine", "${vars.shared.OPENROUTER_API_KEY}", owner="tok-a")
    await _env_app(env, "theirs", "${secrets.shared.OPENROUTER_API_KEY}")
    resp = await _put(env, "fast", _API, raw=A_RAW)
    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["code"] == "secret.in_use_by_app"
    assert body["apps"] == ["mine"] and body["app_count"] == 2
    assert "theirs" not in resp.text
    assert await env.queries.get_ai_route("fast") is None
    admin = await _put(env, "fast", _API, idem="k2")
    assert admin.status_code == 409 and admin.json()["apps"] == ["mine", "theirs"]
    other = {**_API, "api_key_ref": "${secrets.shared.GATEWAY_KEY}"}
    assert (await _put(env, "fast", other, raw=A_RAW, idem="k3")).status_code == 200


@pytest.mark.parametrize("raw", [A_RAW, LINK_RAW])
async def test_a_non_admin_local_server_never_receives_a_reserved_key(
    env, monkeypatch, tunnel, raw
):
    """F48: a local server the caller runs reads the key, so a reserved one stays home."""
    env.app.state.secret_manager.set(SHARED_SCOPE, {"OPENROUTER_API_KEY": SENTINEL})
    env.app.state.settings.notifications = NotificationsSettings(
        targets=[{"url": "https://hooks.example.com/a", "secret_ref": "${secrets.shared.HMAC}"}]
    )
    seen = _provider(monkeypatch, lambda r: httpx.Response(200, json={"data": [{"id": "m"}]}))
    assert (await _put(env, "fast", _API)).status_code == 200  # the admin's provider alias
    local = "http://127.0.0.1:8080/v1"
    for i, ref in enumerate(("${secrets.shared.OPENROUTER_API_KEY}", "${secrets.shared.HMAC}")):
        body = {**_API, "base_url": local, "api_key_ref": ref}
        resp = await _put(env, "evil", body, raw=raw, idem=f"e{i}")
        assert resp.status_code == 422, resp.text
        assert resp.json()["code"] == "secret.reserved_for_daemon"
        models = {"base_url": local, "api_key_ref": ref}
        resp = await env.client.post(_MODELS, json=models, headers=_auth(raw))
        assert resp.status_code == 422 and resp.json()["code"] == "secret.reserved_for_daemon"
    assert seen == [] and await env.queries.get_ai_route("evil") is None
    # A key only the caller's own aliases name stays usable, by it alone.
    own = {**_API, "base_url": local, "api_key_ref": "${secrets.shared.OWN}"}
    assert (await _put(env, "mine", own, raw=raw, idem="m1")).status_code == 200
    assert (await _put(env, "mine", {**own, "model": "m2"}, raw=raw, idem="m2")).status_code == 200
    resp = await _put(env, "theirs", own, raw=B_RAW, idem="b")
    assert resp.status_code == 422 and resp.json()["code"] == "secret.reserved_for_daemon"
    # An admin's local server, or a non-admin's public provider, takes the key.
    body = {**_API, "base_url": local}
    assert (await _put(env, "adm", body, idem="adm")).status_code == 200
    resp = await env.client.post(_MODELS, json=_MODELS_BODY, headers=_auth(raw))
    assert resp.status_code == 200, resp.text


async def test_delete_refuses_an_alias_a_running_app_uses_unless_forced(env):
    assert (await _put(env, "fast", _API)).status_code == 200
    await _gateway_app(env, "web", "fast")
    await _gateway_app(env, "old", "fast", desired="stopped")
    resp = await env.client.delete("/ai-gateway/routes/fast", headers=_auth(LEGACY))
    assert resp.status_code == 409 and resp.json()["code"] == "ai_gateway.alias_in_use"
    assert "web" in resp.json()["message"] and "old" not in resp.json()["message"]
    resp = await env.client.delete("/ai-gateway/routes/fast?force=true", headers=_auth(LEGACY))
    assert resp.status_code == 200 and resp.json()["used_by"] == ["web"]
    assert await env.queries.get_ai_route("fast") is None
    resp = await env.client.delete("/ai-gateway/routes/fast", headers=_auth(LEGACY))
    assert resp.status_code == 404
    assert (await env.audit("ai_gateway.route_removed"))[0][0] == "fast"


async def test_a_submitter_revokes_only_its_own_apps_keys(env):
    await _gateway_app(env, "mine", "fast", owner="tok-a")
    await _gateway_app(env, "theirs", "fast")  # NULL owner: admin-only, like every service verb
    for name in ("mine", "theirs"):
        await env.queries.insert_ai_gateway_key(name, name[0] * 64, revoke_others=True)
    resp = await env.client.delete("/ai-gateway/keys/theirs", headers=_auth(A_RAW))
    assert resp.status_code == 403, resp.text
    keys = {k.service_name: k for k in await env.queries.list_ai_gateway_keys()}
    assert keys["theirs"].revoked_at is None
    resp = await env.client.delete("/ai-gateway/keys/mine", headers=_auth(A_RAW))
    assert resp.status_code == 200 and resp.json()["revoked"] == 1


async def test_keys_show_metadata_only_and_revoke(env):
    await _gateway_app(env, "web", "fast")
    await env.queries.insert_ai_gateway_key("web", "a" * 64, revoke_others=True)
    listed = await env.client.get("/ai-gateway/keys", headers=_auth(RO_RAW))
    assert listed.status_code == 200
    assert [set(k) for k in listed.json()["keys"]] == [{"service_name", "created_at", "revoked_at"}]
    assert "a" * 64 not in listed.text
    resp = await env.client.delete("/ai-gateway/keys/web", headers=_auth(LEGACY))
    assert resp.json() == {"service": "web", "revoked": 1}
    assert (await env.client.get("/ai-gateway/keys", headers=_auth(RO_RAW))).json()["keys"] == []
    revoked = await env.client.get("/ai-gateway/keys?include_revoked=true", headers=_auth(RO_RAW))
    assert revoked.json()["keys"][0]["revoked_at"] is not None
    assert (await env.audit("ai_gateway.key_revoked"))[0] == ("web", {"service": "web"})


async def test_revoking_an_unknown_service_is_404_and_leaves_no_trace(env):
    pasted = "sk-live-SENTINEL-4242"
    resp = await env.client.delete(f"/ai-gateway/keys/{pasted}", headers=_auth(LEGACY))
    assert resp.status_code == 404
    assert pasted not in resp.text
    # The refused call is audited as an error with NO params: the only place the
    # path segment lands is the middleware's generic target_id stamp, which every
    # `/{service}` route shares (the same as `DELETE /secrets/<typo>`).
    cursor = await env.db.conn.execute("SELECT result, params_redacted FROM audit_log")
    rows = await cursor.fetchall()
    assert rows and all(row[0] == "error" and row[1] is None for row in rows)


async def test_usage_aggregates_saturate_instead_of_overflowing(env):
    from nerdit.db.queries.ai_gateway import SQLITE_MAX_INT

    for _ in range(2):
        await env.queries.record_ai_usage("web", "fast", prompt_tokens=SQLITE_MAX_INT)
    (row,) = await env.queries.list_ai_usage(service_name="web", days=1)
    assert (row.requests, row.prompt_tokens) == (2, SQLITE_MAX_INT)
    assert isinstance(row.prompt_tokens, int)


async def test_usage_filters_by_service_and_bounds_days(env):
    await env.queries.record_ai_usage("web", "fast", prompt_tokens=3, completion_tokens=5)
    await env.queries.record_ai_usage("api", "fast", upstream_error=True)
    resp = await env.client.get("/ai-gateway/usage?service=web", headers=_auth(RO_RAW))
    rows = resp.json()["usage"]
    assert [(r["service_name"], r["prompt_tokens"], r["completion_tokens"]) for r in rows] == [
        ("web", 3, 5)
    ]
    for days in (0, 91):
        resp = await env.client.get(f"/ai-gateway/usage?days={days}", headers=_auth(RO_RAW))
        assert resp.status_code == 422


# --- provider model list ----------------------------------------------------------

_MODELS = "/ai-gateway/providers/models"
_MODELS_BODY = {"base_url": _API["base_url"], "api_key_ref": _API["api_key_ref"]}


def _provider(monkeypatch, handler):
    """Route the handler's outbound call through `httpx.MockTransport`, recording requests."""
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(
        route_module,
        "_http_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    return seen


async def test_provider_models_are_listed_with_the_key_kept_on_the_machine(env, monkeypatch):
    env.app.state.secret_manager.set(SHARED_SCOPE, {"OPENROUTER_API_KEY": SENTINEL})
    seen = _provider(
        monkeypatch,
        lambda r: httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"id": "m-b", "owned_by": SENTINEL},
                    {"id": "m-a"},
                    {"id": "m-b"},  # duplicate
                    {"id": "bad\u00e9"},  # non-ASCII
                    {"id": ""},
                    {"id": 7},
                    {"id": "x" * 201},
                ],
            },
        ),
    )
    resp = await env.client.post(_MODELS, json=_MODELS_BODY, headers=_auth(A_RAW))
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"base_url_host": "api.example.com", "models": ["m-a", "m-b"]}
    assert SENTINEL not in resp.text
    (req,) = seen
    assert str(req.url) == "https://api.example.com/v1/models"
    assert req.headers["authorization"] == f"Bearer {SENTINEL}"
    # Anthropic headers would switch OpenRouter to a truncated, prefixed list.
    assert "x-api-key" not in req.headers
    assert "anthropic-version" not in req.headers


async def test_provider_models_send_anthropic_headers_to_anthropic_only(env, monkeypatch):
    env.app.state.secret_manager.set(SHARED_SCOPE, {"OPENROUTER_API_KEY": SENTINEL})
    seen = _provider(monkeypatch, lambda r: httpx.Response(200, json={"data": [{"id": "c"}]}))
    body = {**_MODELS_BODY, "base_url": "https://api.anthropic.com/v1"}
    resp = await env.client.post(_MODELS, json=body, headers=_auth(A_RAW))
    assert resp.status_code == 200, resp.text
    (req,) = seen
    assert str(req.url) == "https://api.anthropic.com/v1/models?limit=1000"
    assert req.headers["x-api-key"] == SENTINEL
    assert req.headers["anthropic-version"] == "2023-06-01"


async def test_provider_models_need_submitter_and_valid_inputs(env, monkeypatch):
    seen = _provider(monkeypatch, lambda r: httpx.Response(200, json={"data": []}))
    resp = await env.client.post(_MODELS, json=_MODELS_BODY, headers=_auth(RO_RAW))
    assert resp.status_code == 403
    resp = await env.client.post(
        _MODELS, json={**_MODELS_BODY, "api_key_ref": SENTINEL}, headers=_auth(A_RAW)
    )
    assert resp.status_code == 422 and resp.json()["code"] == "ai_gateway.secret_ref_invalid"
    assert SENTINEL not in resp.text
    # A pasted key longer than the field fails pydantic first: masked there too.
    resp = await env.client.post(
        _MODELS, json={**_MODELS_BODY, "api_key_ref": SENTINEL * 40}, headers=_auth(A_RAW)
    )
    assert resp.status_code == 422 and SENTINEL not in resp.text
    resp = await env.client.post(
        _MODELS,
        json={**_MODELS_BODY, "base_url": "https://lan.example.com/v1"},
        headers=_auth(A_RAW),
    )
    assert resp.status_code == 422 and resp.json()["code"] == "ai_gateway.base_url_invalid"
    assert seen == []  # nothing left the machine


async def test_provider_models_without_the_shared_secret_is_503(env, monkeypatch):
    seen = _provider(monkeypatch, lambda r: httpx.Response(200, json={"data": []}))
    resp = await env.client.post(_MODELS, json=_MODELS_BODY, headers=_auth(A_RAW))
    assert resp.status_code == 503, resp.text
    assert resp.json()["code"] == "secret_missing"
    assert "${secrets.shared.OPENROUTER_API_KEY}" in resp.json()["message"]
    assert seen == []


async def test_provider_errors_name_the_status_or_host_never_the_body(env, monkeypatch):
    env.app.state.secret_manager.set(SHARED_SCOPE, {"OPENROUTER_API_KEY": SENTINEL})
    upstream_text = f"invalid key {SENTINEL} for this account"
    _provider(monkeypatch, lambda r: httpx.Response(401, text=upstream_text))
    resp = await env.client.post(_MODELS, json=_MODELS_BODY, headers=_auth(A_RAW))
    assert resp.status_code == 502, resp.text
    assert resp.json()["code"] == "ai_gateway.provider_error"
    assert "401" in resp.json()["message"] and SENTINEL not in resp.text

    _provider(monkeypatch, lambda r: httpx.Response(200, text=upstream_text))  # not JSON
    resp = await env.client.post(_MODELS, json=_MODELS_BODY, headers=_auth(A_RAW))
    assert resp.status_code == 502 and resp.json()["code"] == "ai_gateway.provider_error"
    assert SENTINEL not in resp.text

    def unreachable(request):
        raise httpx.ConnectError("boom", request=request)

    _provider(monkeypatch, unreachable)
    resp = await env.client.post(_MODELS, json=_MODELS_BODY, headers=_auth(A_RAW))
    assert resp.status_code == 502 and resp.json()["code"] == "ai_gateway.provider_unreachable"
    assert "api.example.com" in resp.json()["message"]


async def test_provider_models_has_a_total_deadline(env, monkeypatch):
    """A provider that trickles forever is cut off by the deadline, not only per read."""
    env.app.state.secret_manager.set(SHARED_SCOPE, {"OPENROUTER_API_KEY": SENTINEL})

    async def trickle():
        while True:
            yield b" "
            await asyncio.sleep(0.01)

    _provider(monkeypatch, lambda r: httpx.Response(200, content=trickle()))
    monkeypatch.setattr(route_module, "_PROVIDER_DEADLINE", 0.1)
    resp = await env.client.post(_MODELS, json=_MODELS_BODY, headers=_auth(A_RAW))
    assert resp.status_code == 502 and resp.json()["code"] == "ai_gateway.provider_unreachable"


async def test_provider_models_is_audited_by_host_and_ref_name_without_a_key(env, monkeypatch):
    env.app.state.secret_manager.set(SHARED_SCOPE, {"OPENROUTER_API_KEY": SENTINEL})
    _provider(monkeypatch, lambda r: httpx.Response(200, json={"data": [{"id": "m"}]}))
    resp = await env.client.post(_MODELS, json=_MODELS_BODY, headers=_auth(A_RAW))
    assert resp.status_code == 200
    assert await env.audit("ai_gateway.provider_models_listed") == [
        (None, {"base_url_host": "api.example.com", "api_key_ref_name": "OPENROUTER_API_KEY"})
    ]
    cursor = await env.db.conn.execute("SELECT params_redacted, action FROM audit_log")
    assert SENTINEL not in json.dumps([tuple(r) for r in await cursor.fetchall()])

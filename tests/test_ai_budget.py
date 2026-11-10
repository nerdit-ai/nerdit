"""The AI gateway's optional monthly token limit per app.

Three layers: the gateway's refusal and events (the `test_ai_gateway` rig), the
`/ai-gateway/budgets` routes and their D-BUD-3 authorization matrix (the
`test_ai_gateway_route` rig), and `[limits]` at deploy (the `test_apply_route`
rig, plus the applier driven directly for the cloud principal).
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

from nerdit.cli.client import NerditClient
from nerdit.cli.commands.ai import ai_app
from nerdit.config.app_config import validate_limits_section
from nerdit.config.project import DeclarationError, parse_project_declaration
from nerdit.config.settings import AiGatewaySettings
from nerdit.core.ai_gateway.keys import mint_key
from nerdit.core.ai_gateway.proxy import Gateway
from nerdit.core.eventlog import EventRecorder, set_recorder
from nerdit.daemon.auth import CLOUD_CONTROL_HEADER, LEGACY_ADMIN, Principal
from nerdit.daemon.deploy_pipeline import _apply_declared_limit
from nerdit.daemon.errors import NerditError
from nerdit.db.models import TokenRole
from nerdit.db.queries.ai_gateway import next_month, utc_month
from nerdit.mcp.tools import ai_gateway as tools
from tests.test_ai_binding_resolve import _svc_job
from tests.test_ai_gateway import _auth as _key_auth
from tests.test_ai_gateway import setup as setup  # noqa: F401
from tests.test_ai_gateway_route import LINK_RAW, _gateway_app
from tests.test_ai_gateway_route import env as env  # noqa: F401
from tests.test_ai_gateway_route import tunnel as tunnel  # noqa: F401
from tests.test_projects_route import A_RAW, B_RAW, LEGACY, RO_RAW, SCOPED_RAW, _auth

_CHAT = {"model": "fast", "messages": []}
_CLOUD = {CLOUD_CONTROL_HEADER: "ai-budget"}


@pytest.fixture
async def events(queries):
    set_recorder(EventRecorder(queries))
    yield
    set_recorder(None)


async def _events(queries) -> list[tuple[str, str, dict]]:
    cursor = await queries._db.conn.execute(
        "SELECT type, service_name, data FROM events WHERE type LIKE 'ai.budget.%' ORDER BY id"
    )
    return [(r[0], r[1], json.loads(r[2])) for r in await cursor.fetchall()]


async def _spend(queries, service: str, tokens: int, day: str | None = None) -> None:
    await queries._db.conn.execute(
        "INSERT INTO ai_gateway_usage (day, service_name, alias, requests, prompt_tokens) "
        "VALUES (?, ?, 'fast', 1, ?) ON CONFLICT(day, service_name, alias) DO UPDATE SET "
        "prompt_tokens = prompt_tokens + excluded.prompt_tokens",
        (day or datetime.now(UTC).date().isoformat(), service, tokens),
    )
    await queries._db.conn.commit()


async def _limit(queries, service: str, tokens: int) -> None:
    allowed, _ = await queries.set_ai_budget(service, tokens, may_raise=True)
    assert allowed


async def _post(client, key):
    return await client.post("/v1/chat/completions", json=_CHAT, headers=_key_auth(key))


# --- the gateway ------------------------------------------------------------------


async def test_under_the_limit_forwards_at_and_over_it_refuses_429_without_a_usage_row(
    setup,  # noqa: F811
    events,
):
    gw, upstream, key, client = setup
    await _limit(gw.queries, "app", 10)
    assert (await _post(client, key)).status_code == 200  # 8 tokens counted
    assert (await _post(client, key)).status_code == 200  # 16 >= 10 now, counted after
    before = await gw.queries.list_ai_usage(days=1)
    for _ in range(3):
        resp = await _post(client, key)
        assert resp.status_code == 429
        err = resp.json()["error"]
        assert err["code"] == "budget_exceeded" and err["type"] == "invalid_request_error"
        assert "'app'" in err["message"] and f"{next_month(utc_month())}-01" in err["message"]
    assert len(upstream.requests) == 2
    assert await gw.queries.list_ai_usage(days=1) == before  # a refusal writes nothing


async def test_another_app_on_the_same_provider_key_is_unaffected(setup):  # noqa: F811
    gw, upstream, key, client = setup
    other = await mint_key(gw.queries, "other", revoke_others=True)
    await _limit(gw.queries, "app", 5)
    await _spend(gw.queries, "app", 5)
    blocked = await _post(client, key)
    assert blocked.status_code == 429 and "other" not in blocked.text
    assert (await _post(client, other)).status_code == 200
    assert upstream.requests[0].headers["authorization"].startswith("Bearer sk-")


async def test_the_80_percent_and_exceeded_events_fire_once_a_month(setup, events):  # noqa: F811
    gw, upstream, key, client = setup
    await _limit(gw.queries, "app", 100)
    await _spend(gw.queries, "app", 80)
    for _ in range(2):
        assert (await _post(client, key)).status_code == 200  # 80 then 88: the warning band
    await _spend(gw.queries, "app", 20)
    for _ in range(2):
        assert (await _post(client, key)).status_code == 429
    # A restarted daemon (a fresh Gateway) reads the month markers, not memory.
    fresh = Gateway(gw.queries, gw.secrets, gw.settings, gw.client)
    assert await fresh.over_budget("app", 100) is not None
    assert await fresh.over_budget("app", None) is None  # no own limit, no default
    assert await _events(gw.queries) == [
        ("ai.budget.warning", "app", {"service": "app", "tokens_month": 100, "used": 80}),
        ("ai.budget.exceeded", "app", {"service": "app", "tokens_month": 100, "used": 116}),
    ]


async def test_last_months_usage_and_markers_do_not_count(setup, events):  # noqa: F811
    gw, upstream, key, client = setup
    await _limit(gw.queries, "app", 100)
    last_day = datetime.now(UTC).date().replace(day=1) - timedelta(days=1)
    await _spend(gw.queries, "app", 1000, day=last_day.isoformat())
    await gw.queries._db.conn.execute(
        "UPDATE ai_gateway_budgets SET warned_month = ?, blocked_month = ?",
        (last_day.strftime("%Y-%m"),) * 2,
    )
    await gw.queries._db.conn.commit()
    assert (await _post(client, key)).status_code == 200
    await _spend(gw.queries, "app", 90)
    assert (await _post(client, key)).status_code == 200
    assert [e[0] for e in await _events(gw.queries)] == ["ai.budget.warning"]
    assert next_month("2026-12") == "2027-01" and next_month("2026-01") == "2026-02"


async def test_the_machine_default_applies_without_a_row_of_its_own(setup, events, caplog):  # noqa: F811
    gw, upstream, key, client = setup
    gw.settings = AiGatewaySettings(enabled=True, max_body_bytes=4096, default_tokens_month=5)
    await _spend(gw.queries, "app", 5)
    with caplog.at_level(logging.WARNING, logger="nerdit.core.ai_gateway.proxy"):
        for _ in range(3):
            assert (await _post(client, key)).status_code == 429
    assert sum("refusing with 429" in r.getMessage() for r in caplog.records) == 1
    assert [e[0] for e in await _events(gw.queries)] == ["ai.budget.exceeded"]
    assert upstream.requests == []
    await _limit(gw.queries, "app", 50)  # its own limit wins over the default
    assert (await _post(client, key)).status_code == 200


async def test_no_limit_and_no_default_costs_no_read(setup, monkeypatch):  # noqa: F811
    gw, upstream, key, client = setup

    async def boom(*args, **kwargs):
        raise AssertionError("an unlimited app must not read its usage")

    monkeypatch.setattr(gw.queries, "ai_tokens_in_month", boom)
    assert (await _post(client, key)).status_code == 200


async def test_only_a_delete_allowed_to_remove_a_limit_drops_it(queries):
    # An owner's delete keeps the limit: delete + redeploy must not lift an admin's ceiling.
    job = _svc_job("app")
    await queries.create_job(job)
    await _limit(queries, "app", 10)
    assert await queries.delete_service_checked(job.id) == []
    assert await queries.list_ai_budgets() == {"app": 10}
    assert await queries.set_ai_budget("app", 11, may_raise=False) == (False, 10)
    again = _svc_job("app")
    await queries.create_job(again)
    assert await queries.delete_service_checked(again.id, drop_ai_budget=True) == []
    assert await queries.list_ai_budgets() == {}


async def test_sums_saturate_instead_of_overflowing(queries):
    big = 2**63 - 1
    await _spend(queries, "app", big)
    await queries._db.conn.execute("UPDATE ai_gateway_usage SET completion_tokens = ?", (big,))
    assert (await queries.ai_tokens_in_month(utc_month(), "app")) == {"app": big}


# --- REST: the D-BUD-3 matrix ----------------------------------------------------


async def _put(env, service, tokens, *, raw=LEGACY, idem="k1", headers=None):  # noqa: F811
    h = {**_auth(raw), **({"Idempotency-Key": idem} if idem else {}), **(headers or {})}
    return await env.client.put(
        f"/ai-gateway/budgets/{service}", json={"tokens_month": tokens}, headers=h
    )


async def _delete(env, service, *, raw=LEGACY, idem="d1", headers=None):  # noqa: F811
    h = {**_auth(raw), **({"Idempotency-Key": idem} if idem else {}), **(headers or {})}
    return await env.client.delete(f"/ai-gateway/budgets/{service}", headers=h)


async def _own(env, service):  # noqa: F811
    return (await env.queries.list_ai_budgets()).get(service)


def _code(resp) -> str:
    return resp.json()["code"]


async def test_admin_sets_raises_and_removes_and_every_write_is_audited(env):  # noqa: F811
    await _gateway_app(env, "web", "fast", owner="tok-a")
    resp = await _put(env, "web", 1000)
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"service": "web", "tokens_month": 1000, "used_tokens": 0}
    assert (await _put(env, "web", 5000, idem="k2")).status_code == 200
    assert await _own(env, "web") == 5000
    resp = await _delete(env, "web")
    assert resp.status_code == 200 and resp.json() == {"service": "web", "removed": True}
    assert (await _delete(env, "web", idem="d2")).json()["removed"] is False
    assert [p for _, p in await env.audit("ai_budget.set")] == [
        {"service": "web", "tokens_month": 1000, "previous": None},
        {"service": "web", "tokens_month": 5000, "previous": 1000},
    ]
    assert [p for _, p in await env.audit("ai_budget.removed")] == [
        {"service": "web", "tokens_month": None, "previous": 5000},
        {"service": "web", "tokens_month": None, "previous": None},
    ]


async def test_a_submitter_lowers_its_own_apps_limit_but_never_raises_or_removes_it(env):  # noqa: F811
    await _gateway_app(env, "web", "fast", owner="tok-a")
    assert (await _put(env, "web", 20000, raw=A_RAW)).status_code == 200  # none in force
    resp = await _put(env, "web", 5000000, raw=A_RAW, idem="k2")
    assert resp.status_code == 403 and _code(resp) == "ai_budget.raise_forbidden"
    assert resp.json()["hint"] == "Set it in the console, or ask an admin."
    assert (await _put(env, "web", 20000, raw=A_RAW, idem="k3")).status_code == 200  # equal
    assert (await _put(env, "web", 10000, raw=A_RAW, idem="k4")).status_code == 200
    resp = await _delete(env, "web", raw=A_RAW)
    assert resp.status_code == 403 and _code(resp) == "ai_budget.raise_forbidden"
    assert await _own(env, "web") == 10000
    # The denial is audited with the refused value.
    denied = await env.audit("ai_budget.set")
    assert {"service": "web", "tokens_month": 5000000, "previous": 20000} in [p for _, p in denied]


async def test_a_first_set_above_the_machine_default_is_a_raise(env):  # noqa: F811
    env.app.state.settings.ai_gateway = AiGatewaySettings(default_tokens_month=1_000_000)
    await _gateway_app(env, "web", "fast", owner="tok-a")
    resp = await _put(env, "web", 5_000_000, raw=A_RAW)
    assert resp.status_code == 403 and _code(resp) == "ai_budget.raise_forbidden"
    assert await _own(env, "web") is None
    assert (await _put(env, "web", 500_000, raw=A_RAW, idem="k2")).status_code == 200


async def test_others_apps_readonly_and_unknown_services_are_refused(env):  # noqa: F811
    await _gateway_app(env, "web", "fast", owner="tok-a")
    await _gateway_app(env, "legacy", "fast")  # NULL owner: admin-only
    for raw, service in ((B_RAW, "web"), (A_RAW, "legacy"), (SCOPED_RAW, "web")):
        resp = await _put(env, service, 1, raw=raw)
        assert resp.status_code == 403 and _code(resp) == "forbidden", (raw, resp.text)
    for resp in (await _put(env, "web", 1, raw=RO_RAW), await _delete(env, "web", raw=RO_RAW)):
        assert resp.status_code == 403 and _code(resp) == "forbidden"
    pasted = "sk-live-SENTINEL-77"
    resp = await _put(env, pasted, 1)
    assert resp.status_code == 404 and _code(resp) == "service.not_found"
    assert pasted not in resp.text
    for bad in (0, -5, 2**63):
        resp = await _put(env, "web", bad)
        assert resp.status_code == 422 and _code(resp) == "ai_budget.invalid"
    assert (await _put(env, "web", True)).status_code == 422  # not an integer
    resp = await _put(env, "web", 1, idem=None)
    assert resp.status_code == 400 and _code(resp) == "idempotency_key_required"
    resp = await _delete(env, "web", idem=None)
    assert resp.status_code == 400 and _code(resp) == "idempotency_key_required"
    assert await env.queries.list_ai_budgets() == {}


async def test_the_cloud_principal_raises_and_removes_only_with_its_header(env, tunnel):  # noqa: F811
    await _gateway_app(env, "web", "fast", owner="link:n1")
    await _gateway_app(env, "local", "fast", owner="tok-a")
    # Without the header the tunnel principal is a plain submitter.
    assert (await _put(env, "web", 1000, raw=LINK_RAW)).status_code == 200
    resp = await _put(env, "web", 9000, raw=LINK_RAW, idem="k2")
    assert resp.status_code == 403 and _code(resp) == "ai_budget.raise_forbidden"
    resp = await _delete(env, "web", raw=LINK_RAW)
    assert resp.status_code == 403 and _code(resp) == "ai_budget.raise_forbidden"
    assert (await _put(env, "local", 1, raw=LINK_RAW, idem="k3")).status_code == 403
    # With it: any value on any app (a hosted box has no admin).
    assert (
        await _put(env, "web", 9000, raw=LINK_RAW, idem="k4", headers=_CLOUD)
    ).status_code == 200
    assert (await _put(env, "local", 7, raw=LINK_RAW, idem="k5", headers=_CLOUD)).status_code == 200
    resp = await _delete(env, "web", raw=LINK_RAW, idem="d2", headers=_CLOUD)
    assert resp.status_code == 200 and resp.json()["removed"] is True
    # The header means nothing on an operator token, nor with a wrong value.
    await _put(env, "local", 100, idem="k6")
    resp = await _put(env, "local", 900, raw=A_RAW, idem="k7", headers=_CLOUD)
    assert resp.status_code == 403 and _code(resp) == "ai_budget.raise_forbidden"
    wrong = {CLOUD_CONTROL_HEADER: "entitlement"}
    resp = await _put(env, "web", 9, raw=LINK_RAW, idem="k8", headers=wrong)
    assert resp.status_code == 200  # no row any more: any value lowers "unlimited"
    resp = await _put(env, "web", 99, raw=LINK_RAW, idem="k9", headers=wrong)
    assert resp.status_code == 403
    assert await env.queries.list_ai_budgets() == {"local": 100, "web": 9}


async def test_the_list_shows_own_apps_to_non_admins_and_every_app_under_a_default(env):  # noqa: F811
    await _gateway_app(env, "mine", "fast", owner="tok-a")
    await _gateway_app(env, "theirs", "fast", owner="tok-b")
    await _gateway_app(env, "free", "fast", owner="tok-a")
    await _put(env, "mine", 10)
    await _put(env, "theirs", 100, idem="k2")
    await _spend(env.queries, "mine", 10)
    await _spend(env.queries, "theirs", 80)

    def rows(resp):
        assert resp.status_code == 200, resp.text
        return {
            b["service"]: (b["tokens_month"], b["used_tokens"], b["state"], b["own"])
            for b in resp.json()["budgets"]
        }

    admin = await env.client.get("/ai-gateway/budgets", headers=_auth(LEGACY))
    assert admin.json()["default_tokens_month"] == 0
    assert rows(admin) == {"mine": (10, 10, "exceeded", True), "theirs": (100, 80, "warning", True)}
    assert admin.json()["budgets"][0]["month"] == utc_month()
    assert rows(await env.client.get("/ai-gateway/budgets", headers=_auth(A_RAW))) == {
        "mine": (10, 10, "exceeded", True)
    }
    assert rows(await env.client.get("/ai-gateway/budgets", headers=_auth(RO_RAW))) == {}
    env.app.state.settings.ai_gateway = AiGatewaySettings(default_tokens_month=50)
    assert rows(await env.client.get("/ai-gateway/budgets", headers=_auth(A_RAW))) == {
        "mine": (10, 10, "exceeded", True),
        "free": (50, 0, "ok", False),
    }


# --- [limits] at deploy ---------------------------------------------------------


@pytest.mark.parametrize(
    "section",
    [
        {"ai_tokens_month": 0},
        {"ai_tokens_month": -1},
        {"ai_tokens_month": 1.5},
        {"ai_tokens_month": True},
        {"ai_tokens_month": "9"},
        {"other": 1},
        [1],
    ],
)
def test_limits_section_is_validated(section):
    with pytest.raises(NerditError) as exc:
        validate_limits_section(section, source="nerdit.toml")
    assert exc.value.code == "deploy.invalid_limits"


def test_limits_section_accepts_an_integer_or_nothing():
    assert validate_limits_section({"ai_tokens_month": 5_000_000}).ai_tokens_month == 5_000_000
    assert validate_limits_section({}).ai_tokens_month is None


def test_a_project_root_limits_table_is_refused():
    data = {"project": {"name": "asso"}, "services": {"web": {"port": 8000}}, "limits": {}}
    with pytest.raises(DeclarationError, match=r"\[limits\] is for a single-app"):
        parse_project_declaration(data)


def _deploy_request(queries, principal, headers=None, default=0):
    return SimpleNamespace(
        state=SimpleNamespace(principal=principal, audit_params={}),
        headers=headers or {},
        app=SimpleNamespace(
            state=SimpleNamespace(
                settings=SimpleNamespace(ai_gateway=AiGatewaySettings(default_tokens_month=default))
            )
        ),
    )


_SUBMITTER = Principal(token_id="tok-a", name="a", role=TokenRole.submitter)
_LINK = Principal(token_id="link:n1", name="node-link", role=TokenRole.submitter)


@pytest.mark.parametrize(
    ("principal", "headers", "default", "steps"),
    [
        # (declared, limit after): a submitter sets a first value and lowers, never raises.
        (_SUBMITTER, None, 0, [(1000, 1000), (5000, 1000), (500, 500)]),
        (_SUBMITTER, None, 2000, [(3000, None), (1500, 1500)]),
        (_LINK, None, 0, [(1000, 1000), (5000, 1000)]),
        (_LINK, _CLOUD, 2000, [(3000, 3000), (9000, 9000), (10, 10)]),
        (LEGACY_ADMIN, None, 2000, [(3000, 3000), (9000, 9000)]),
    ],
)
async def test_declared_limits_apply_under_the_deployers_rule(
    queries, principal, headers, default, steps
):
    job = _svc_job("shop")
    for declared, after in steps:
        request = _deploy_request(queries, principal, headers, default)
        await _apply_declared_limit(request, queries, "shop", job, declared)
        assert (await queries.list_ai_budgets()).get("shop") == after
        applied = after == declared
        assert request.state.audit_params == {
            "ai_tokens_month": {"declared": declared, "applied": applied}
        }


# --- MCP and CLI projections ------------------------------------------------------


def _recording_client(seen: list, body: dict):
    def record(request):
        seen.append(request)
        return httpx.Response(200, json=body)

    return NerditClient("localhost", 9321, token="t", transport=httpx.MockTransport(record))


async def test_mcp_tools_are_thin_projections_with_a_minted_key():
    seen: list = []
    client = _recording_client(seen, {"ok": True})
    await tools._set_ai_budget_impl(client, "asso/api", tokens_month=500)
    await tools._list_ai_budgets_impl(client)
    assert [(r.method, r.url.raw_path.decode()) for r in seen] == [
        ("PUT", "/api/ai-gateway/budgets/api--asso"),
        ("GET", "/api/ai-gateway/budgets"),
    ]
    assert json.loads(seen[0].content) == {"tokens_month": 500}
    uuid.UUID(seen[0].headers["idempotency-key"])
    assert "idempotency-key" not in seen[1].headers
    assert not hasattr(tools, "remove_ai_budget")  # an agent cannot remove a limit


def test_cli_budget_commands_hit_the_three_routes(monkeypatch):
    seen: list = []
    body = {
        "default_tokens_month": 0,
        "budgets": [
            {
                "service": "digest",
                "tokens_month": 20000,
                "used_tokens": 20133,
                "month": "2026-11",
                "state": "exceeded",
                "own": True,
            }
        ],
        "service": "digest",
        "tokens_month": 20000,
        "used_tokens": 0,
        "removed": True,
    }
    client = _recording_client(seen, body)
    monkeypatch.setattr("nerdit.cli.client.get_configured_client", lambda: client)
    runner = CliRunner()
    listed = runner.invoke(ai_app, ["budget", "list"])
    assert listed.exit_code == 0 and "digest: 20000, used 20133" in listed.output
    assert "exceeded" in listed.output
    assert runner.invoke(ai_app, ["budget", "set", "digest", "20000"]).exit_code == 0
    assert runner.invoke(ai_app, ["budget", "rm", "digest"]).exit_code == 0
    assert runner.invoke(ai_app, ["budget", "set", "digest", "0"]).exit_code != 0
    assert [(r.method, r.url.path) for r in seen] == [
        ("GET", "/api/ai-gateway/budgets"),
        ("PUT", "/api/ai-gateway/budgets/digest"),
        ("DELETE", "/api/ai-gateway/budgets/digest"),
    ]
    assert all("idempotency-key" in r.headers for r in seen[1:])

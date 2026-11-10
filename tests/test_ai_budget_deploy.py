"""`[limits]` at deploy through the real deploy route (the `test_apply_route` rig)."""

from __future__ import annotations

from nerdit.config.settings import AiGatewaySettings
from tests.test_apply_route import A_RAW, B_RAW, LEGACY, _auth, _zip
from tests.test_apply_route import env as env  # noqa: F401

_TOML = "[limits]\nai_tokens_month = {}\n"


async def _deploy(env, tokens, *, raw=A_RAW, name="shop", dry_run=False):  # noqa: F811
    return await env.client.post(
        "/deploy",
        files={"archive": ("a.zip", _zip(_TOML.format(tokens)), "application/zip")},
        data={"name": name},
        params={"dry_run": "true"} if dry_run else None,
        headers=_auth(raw),
    )


async def test_declared_limit_is_applied_skipped_or_refused_by_the_deployers_rule(env):  # noqa: F811
    env.app.state.settings.ai_gateway = AiGatewaySettings(default_tokens_month=2000)
    budgets = env.queries.list_ai_budgets
    assert (await _deploy(env, 1000, dry_run=True)).status_code == 200
    assert await budgets() == {}
    assert (await _deploy(env, 1000)).status_code == 201
    assert await budgets() == {"shop": 1000}
    # A raise by the submitter is skipped, never an error; the audit row says so.
    resp = await _deploy(env, 5000)
    assert resp.status_code in (200, 201), resp.text
    assert await budgets() == {"shop": 1000}
    audit = (await env.audit("deploy.create"))[-1][1]
    assert audit["ai_tokens_month"] == {"declared": 5000, "applied": False}
    # An admin's redeploy applies it.
    assert (await _deploy(env, 5000, raw=LEGACY)).status_code in (200, 201)
    assert await budgets() == {"shop": 5000}
    # A first value above the machine default is a raise for a submitter.
    assert (await _deploy(env, 3000, raw=B_RAW, name="other")).status_code == 201
    assert "other" not in await budgets()


async def test_an_invalid_limits_section_is_422_before_any_write(env):  # noqa: F811
    resp = await _deploy(env, "0")
    assert resp.status_code == 422 and resp.json()["code"] == "deploy.invalid_limits"
    assert await env.queries.list_ai_budgets() == {}
    assert await env.queries.get_service_by_name("shop") is None

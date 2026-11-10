"""The schedule routes, and `[schedules.*]` at deploy, through the real stack.

The `test_apply_route` rig: a real in-memory database under the real routers
and the real auth + audit middleware.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from nerdit.core.schedules import (
    TOKEN_HEADER,
    ScheduleRunner,
    ensure_schedule_token,
    load_schedule_token,
)
from nerdit.daemon.routes.schedules import router as schedules_router
from nerdit.daemon.views.service import _resolve_service
from nerdit.db.models import Job, JobKind, JobStatus
from tests.test_apply_route import A_RAW, B_RAW, LEGACY, RO_RAW, _auth, _zip
from tests.test_apply_route import env as env  # noqa: F401

DAILY = {"name": "daily", "cron": "0 7 * * 1-5", "path": "/_agent/run"}
TOML = """
[schedules.daily]
cron = "0 7 * * 1-5"
path = "/_agent/run"
timezone = "Europe/Paris"
"""


@pytest.fixture
async def rig(env):  # noqa: F811
    env.app.include_router(schedules_router)
    resp = await _deploy(env)
    assert resp.status_code == 201, resp.text
    return env


async def _deploy(env, toml: str | None = None, *, dry_run: bool = False):  # noqa: F811
    return await env.client.post(
        "/deploy",
        files={"archive": ("a.zip", _zip(toml), "application/zip")},
        data={"name": "shop"},
        params={"dry_run": "true"} if dry_run else None,
        headers=_auth(A_RAW),
    )


async def _add(env, raw: str = A_RAW, *, key: str | None = "k1", app: str = "shop", **body):  # noqa: F811
    headers = _auth(raw) | ({"Idempotency-Key": key} if key else {})
    return await env.client.post(f"/services/{app}/schedules", json=body or DAILY, headers=headers)


async def _rows(env) -> list[tuple[str, str, str | None]]:  # noqa: F811
    cursor = await env.db.conn.execute(
        "SELECT name, cron, revoked_at FROM schedules ORDER BY created_at, name"
    )
    return [tuple(r) for r in await cursor.fetchall()]


async def _job(env) -> Job:  # noqa: F811
    job = await _resolve_service(env.queries, "shop")
    assert job is not None
    return job


async def _running(env, *, token: bool = True) -> Job:  # noqa: F811
    job = await _job(env)
    await env.queries.update_job_status(job.id, JobStatus.running)
    await env.queries.acquire_service_port("shop", job.id, 8000, (9400, 9499))
    if token:
        ensure_schedule_token(env.app.state.secret_manager, job.id)
    return await _job(env)


async def _dump(env) -> str:  # noqa: F811
    cursor = await env.db.conn.execute("SELECT * FROM audit_log")
    return json.dumps([list(r) for r in await cursor.fetchall()], default=str)


async def test_add_upserts_by_name_and_list_is_owner_or_admin(rig):
    first = await _add(rig)
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["created"] is True
    assert body["schedule"]["timezone"] == "UTC" and body["schedule"]["timeout_s"] == 300
    assert body["schedule"]["next_run_at"] is not None and body["schedule"]["last_run"] is None

    again = await _add(rig, key="k2")
    assert again.status_code == 200 and again.json()["created"] is False
    changed = await _add(rig, key="k3", **{**DAILY, "cron": "30 8 * * *", "timezone": "Asia/Tokyo"})
    assert changed.json()["created"] is False
    assert changed.json()["schedule"]["cron"] == "30 8 * * *"
    assert [r[:2] for r in await _rows(rig)] == [("daily", "30 8 * * *")]

    for raw in (A_RAW, LEGACY):
        listed = await rig.client.get("/services/shop/schedules", headers=_auth(raw))
        assert listed.status_code == 200, listed.text
        assert [s["name"] for s in listed.json()["schedules"]] == ["daily"]
    for raw in (B_RAW, RO_RAW):
        assert (
            await rig.client.get("/services/shop/schedules", headers=_auth(raw))
        ).status_code == 403
    missing = await rig.client.get("/services/nope/schedules", headers=_auth(A_RAW))
    assert missing.status_code == 404


async def test_every_write_requires_an_idempotency_key(rig):
    resp = await _add(rig, key=None)
    assert resp.status_code == 400 and resp.json()["code"] == "idempotency_key_required"
    assert await _rows(rig) == []
    await _add(rig)
    for method, path in (
        ("DELETE", "/services/shop/schedules/daily"),
        ("POST", "/services/shop/schedules/daily/run"),
    ):
        resp = await rig.client.request(method, path, headers=_auth(A_RAW))
        assert resp.status_code == 400, resp.text
        assert resp.json()["code"] == "idempotency_key_required"
    assert [r[2] for r in await _rows(rig)] == [None]


@pytest.mark.parametrize(
    ("over", "code"),
    [
        ({"name": "Bad_Name"}, "schedule.name_invalid"),
        ({"cron": "* * * * *"}, "schedule.too_frequent"),
        ({"cron": "0 7 * * MON"}, "schedule.cron_invalid"),
        ({"cron": "whsec_pasted"}, "schedule.cron_invalid"),
        ({"path": "no-slash"}, "schedule.path_invalid"),
        ({"path": "/run#frag"}, "schedule.path_invalid"),
        ({"timezone": "Nope/Nowhere"}, "schedule.timezone_unknown"),
    ],
)
async def test_invalid_fields_are_422_with_their_code_and_no_value(rig, over, code):
    resp = await _add(rig, **{**DAILY, **over})
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == code and resp.json()["hint"]
    (value,) = over.values()
    assert value not in resp.text
    assert await _rows(rig) == []


@pytest.mark.parametrize("timeout_s", [4, 901])
async def test_timeout_outside_5_to_900_is_422(rig, timeout_s):
    resp = await _add(rig, **{**DAILY, "timeout_s": timeout_s})
    assert resp.status_code == 422, resp.text
    assert await _rows(rig) == []


async def test_a_model_or_database_cannot_be_scheduled(rig):
    for kind in (JobKind.model, JobKind.database):
        await rig.queries.create_job(
            Job(
                id=f"job-{kind.value}",
                name=f"x-{kind.value}",
                service_name=f"x-{kind.value}",
                kind=kind,
                gpu_count=0,
                status=JobStatus.running,
                submitted_by_token="tok-a",
                config="{}",
            )
        )
        resp = await _add(rig, app=f"x-{kind.value}")
        assert resp.status_code == 422 and resp.json()["code"] == "schedule.kind_unsupported"


async def test_readonly_and_foreign_owner_tokens_are_refused(rig):
    for raw in (RO_RAW, B_RAW):
        assert (await _add(rig, raw)).status_code == 403
        for method, path in (
            ("DELETE", "/services/shop/schedules/daily"),
            ("POST", "/services/shop/schedules/daily/run"),
            ("GET", "/services/shop/schedules/daily/runs"),
        ):
            resp = await rig.client.request(
                method, path, headers=_auth(raw) | {"Idempotency-Key": "d"}
            )
            assert resp.status_code == 403, (method, path, resp.text)
    assert await _rows(rig) == []


async def test_a_running_container_without_the_token_needs_a_restart(rig):
    job = await _running(rig, token=False)
    resp = await _add(rig)
    assert resp.status_code == 409 and resp.json()["code"] == "schedule.restart_required"
    assert "nerdit restart shop" in resp.json()["hint"]
    assert await _rows(rig) == []
    ensure_schedule_token(rig.app.state.secret_manager, job.id)
    assert (await _add(rig, key="k2")).status_code == 200


async def test_run_now_calls_the_app_and_the_runs_route_reads_the_outcome(rig):
    await _add(rig)
    headers = _auth(A_RAW) | {"Idempotency-Key": "r1"}
    stopped = await rig.client.post("/services/shop/schedules/daily/run", headers=headers)
    assert stopped.status_code == 409 and stopped.json()["code"] == "schedule.service_not_running"

    job = await _running(rig)
    seen: list[httpx.Request] = []

    def app(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text="a body the daemon never reads")

    client = httpx.AsyncClient(transport=httpx.MockTransport(app), follow_redirects=False)
    runner = ScheduleRunner(rig.queries, rig.app.state.secret_manager, client=client)
    rig.app.state.schedule_runner = runner
    started = await rig.client.post(
        "/services/shop/schedules/daily/run", headers=headers | {"Idempotency-Key": "r2"}
    )
    assert started.status_code == 202, started.text
    assert started.json()["outcome"] == "running"
    await asyncio.gather(*list(runner._tasks))
    token = load_schedule_token(rig.app.state.secret_manager, job.id)
    assert token and seen[0].headers[TOKEN_HEADER] == token
    assert token not in started.text

    runs = await rig.client.get("/services/shop/schedules/daily/runs", headers=_auth(A_RAW))
    assert runs.status_code == 200, runs.text
    (run,) = runs.json()["runs"]
    assert run["run_id"] == started.json()["run_id"]
    assert (run["trigger"], run["outcome"], run["status_code"]) == ("manual", "ok", 200)
    listed = await rig.client.get("/services/shop/schedules", headers=_auth(A_RAW))
    assert listed.json()["schedules"][0]["last_run"]["outcome"] == "ok"

    unknown = await rig.client.post(
        "/services/shop/schedules/nope/run", headers=headers | {"Idempotency-Key": "r3"}
    )
    assert unknown.status_code == 404 and unknown.json()["code"] == "schedule.not_found"
    audited = await rig.audit("schedule.run")
    assert audited[-2][1] == {
        "service": "shop",
        "name": "daily",
        "cron": "0 7 * * 1-5",
        "trigger": "manual",
    }
    assert token not in await _dump(rig)
    await runner.aclose()


async def test_writes_are_audited_without_refused_values_or_the_token(rig):
    job = await _running(rig)
    await _add(rig)
    await _add(rig, key="k2", name="Bad_Name", cron="whsec_pasted", path="/x")
    created = await rig.audit("schedule.created")
    assert created[0][1] == {"service": "shop", "name": "daily", "cron": "0 7 * * 1-5"}
    assert created[1][1] == {"service": "shop", "name": "<refused>", "cron": "<refused>"}
    for expected in (True, False):
        resp = await rig.client.delete(
            "/services/shop/schedules/daily",
            headers=_auth(A_RAW) | {"Idempotency-Key": f"d{expected}"},
        )
        assert resp.json() == {"service_name": "shop", "name": "daily", "removed": expected}
    assert [r[1]["name"] for r in await rig.audit("schedule.removed")] == ["daily", "daily"]
    assert [r[2] is not None for r in await _rows(rig)] == [True]  # revoked
    dump = await _dump(rig)
    token = load_schedule_token(rig.app.state.secret_manager, job.id)
    assert token and token not in dump and "whsec_pasted" not in dump


async def test_the_eleventh_schedule_is_409_on_the_route_and_in_nerdit_toml(rig):
    for i in range(10):
        resp = await _add(rig, key=f"k{i}", **{**DAILY, "name": f"s{i}"})
        assert resp.status_code == 200, resp.text
    over = await _add(rig, key="k10", **{**DAILY, "name": "s10"})
    assert over.status_code == 409 and over.json()["code"] == "schedule.limit_reached"
    for dry_run in (True, False):
        resp = await _deploy(rig, TOML.replace("daily", "extra"), dry_run=dry_run)
        assert resp.status_code == 409, resp.text
        assert resp.json()["code"] == "schedule.limit_reached"
    assert len(await _rows(rig)) == 10


async def test_deploy_upserts_declared_schedules_and_dry_run_writes_none(env):  # noqa: F811
    env.app.include_router(schedules_router)
    dry = await _deploy(env, TOML, dry_run=True)
    assert dry.status_code == 200, dry.text
    assert await _rows(env) == []
    real = await _deploy(env, TOML)
    assert real.status_code == 201, real.text
    listed = (await env.client.get("/services/shop/schedules", headers=_auth(A_RAW))).json()
    assert [(s["name"], s["timezone"]) for s in listed["schedules"]] == [("daily", "Europe/Paris")]
    assert (await env.audit("deploy.create"))[-1][1]["schedules"] == ["daily"]


async def test_deploy_with_an_invalid_schedules_section_is_422_without_the_literal(env):  # noqa: F811
    literal = "whsec_literal_in_the_file"  # noqa: S105 - a test literal
    resp = await _deploy(env, TOML.replace("0 7 * * 1-5", literal))
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == "deploy.invalid_schedules"
    assert literal not in resp.text
    assert await _rows(env) == []


async def test_next_schedule_is_readable_by_any_role(rig):
    empty = await rig.client.get("/schedules/next", headers=_auth(RO_RAW))
    assert empty.status_code == 200 and empty.json() == {"next_run_at": None}
    await _add(rig)
    await _add(rig, key="k2", **{**DAILY, "name": "often", "cron": "*/5 * * * *"})
    for raw in (RO_RAW, A_RAW, LEGACY):
        resp = await rig.client.get("/schedules/next", headers=_auth(raw))
        assert resp.status_code == 200, resp.text
        assert resp.json()["next_run_at"] is not None
    assert "shop" not in resp.text


async def test_deleting_the_service_revokes_its_schedules(rig):
    job = await _running(rig)
    await _add(rig)
    assert await rig.queries.delete_service_checked(job.id) == []  # no dependents: deleted
    assert await rig.queries.list_all_live_schedules() == []
    cursor = await rig.db.conn.execute("SELECT COUNT(*) FROM schedule_runs")
    assert (await cursor.fetchone())[0] == 0


async def test_no_secrets_route_can_address_the_reserved_token_scope(rig):
    job = await _running(rig)
    token = load_schedule_token(rig.app.state.secret_manager, job.id)
    for method, path, body in (
        ("GET", "/secrets/_schedule-tokens", None),
        ("POST", "/secrets/_schedule-tokens", {"values": {"X": "y"}}),
        ("DELETE", "/secrets/_schedule-tokens", None),
        ("GET", "/secrets/shop", None),
    ):
        resp = await rig.client.request(method, path, json=body, headers=_auth(LEGACY))
        assert token not in resp.text
        if "_schedule" in path:
            assert resp.status_code >= 400, (method, path, resp.text)
    assert load_schedule_token(rig.app.state.secret_manager, job.id) == token

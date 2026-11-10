"""NERDIT_SCHEDULE_TOKEN in the launch env, and `[schedules]` in nerdit.toml."""

from __future__ import annotations

import json

import pytest

from nerdit.config.project import parse_project_declaration, parse_schedules
from nerdit.core.schedules import TOKEN_ENV, drop_schedule_token, load_schedule_token
from nerdit.core.secrets import SCHEDULE_TOKEN_SCOPE, SecretManager
from nerdit.core.services import ServiceController
from nerdit.db.models import Job, JobKind, JobStatus

CONFIG = {"image": "demo:1", "port": 8000, "env": {TOKEN_ENV: "user-set"}}


async def _job(queries, kind: JobKind = JobKind.service) -> Job:  # noqa: ANN001
    return await queries.create_job(
        Job(
            name="shop",
            kind=kind,
            service_name="shop",
            gpu_count=0,
            status=JobStatus.building,
            desired_state="running",
            config=json.dumps(CONFIG),
        )
    )


async def test_the_token_is_injected_stable_and_protected(queries, tmp_path) -> None:  # noqa: ANN001
    store = SecretManager(tmp_path / "secrets")
    store.set("shop", {TOKEN_ENV: "secret-set"})
    job = await _job(queries)
    controller = ServiceController(queries=queries, runtime=None, secrets=store)  # type: ignore[arg-type]

    # A one-off run or a release never mints: only the main launch does.
    before = await controller._resolve_launch_env(job, CONFIG, 8000, None, None)
    assert before.env[TOKEN_ENV] == "secret-set" and load_schedule_token(store, job.id) is None

    first = await controller._resolve_launch_env(
        job, CONFIG, 8000, None, None, mint_schedule_token=True
    )
    second = await controller._resolve_launch_env(job, CONFIG, 8000, None, None)

    token = first.env[TOKEN_ENV]
    assert len(token) == 64 and token not in ("user-set", "secret-set")
    assert second.env[TOKEN_ENV] == token == load_schedule_token(store, job.id)
    assert TOKEN_ENV in first.injected_keys
    # Stored encrypted under the reserved scope, never in clear.
    assert all(
        token.encode() not in p.read_bytes()
        for p in (tmp_path / "secrets").rglob("*")
        if p.is_file()
    )

    drop_schedule_token(store, job.id)
    assert load_schedule_token(store, job.id) is None


async def test_a_model_gets_no_schedule_token(queries, tmp_path) -> None:  # noqa: ANN001
    store = SecretManager(tmp_path / "secrets")
    model = await _job(queries, JobKind.model)
    resolved = await ServiceController(
        queries=queries, runtime=None, secrets=store
    )._resolve_launch_env(  # type: ignore[arg-type]
        model, CONFIG, 8000, None, None
    )
    assert resolved.env.get(TOKEN_ENV) == "user-set"
    assert load_schedule_token(store, model.id) is None


def test_the_token_is_scrubbed_from_job_log_tails() -> None:
    from nerdit.core.app_build import _is_credential_key

    assert _is_credential_key(TOKEN_ENV)


def test_the_reserved_scope_is_not_a_service_name() -> None:
    from nerdit.config.project import HOOK_NAME_RE

    assert SCHEDULE_TOKEN_SCOPE.startswith("_")
    assert not HOOK_NAME_RE.fullmatch(SCHEDULE_TOKEN_SCOPE)


def test_parse_schedules_defaults_and_refusals() -> None:
    parsed = parse_schedules({"daily": {"cron": "0 7 * * *", "path": "/run"}})
    assert parsed["daily"].timezone == "UTC" and parsed["daily"].timeout_s == 300
    for raw in (
        {"Bad": {"cron": "0 7 * * *", "path": "/run"}},
        {"daily": {"cron": "* * * * *", "path": "/run"}},
        {"daily": {"cron": "0 7 * * *", "path": "run"}},
        {"daily": {"cron": "0 7 * * *", "path": "/run", "secret": "x"}},
        {"daily": {"cron": "0 7 * * *", "path": "/run", "timeout_s": 1000}},
        {"daily": "0 7 * * *"},
        "not-a-table",
    ):
        with pytest.raises(ValueError) as caught:
            parse_schedules(raw)
        assert "whsec" not in str(caught.value)


def test_a_project_declaration_refuses_a_root_schedules_table() -> None:
    data = {
        "project": {"name": "asso"},
        "services": {"web": {"image": "demo:1", "port": 8000}},
        "schedules": {"daily": {"cron": "0 7 * * *", "path": "/run"}},
    }
    with pytest.raises(Exception, match="schedules"):
        parse_project_declaration(data)

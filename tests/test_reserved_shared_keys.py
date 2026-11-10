"""F48: a shared key the daemon consumes is never handed to an app."""

from __future__ import annotations

import json
from functools import partial
from types import SimpleNamespace

import pytest

from nerdit.config.settings import NotificationsSettings
from nerdit.config.store import ConfigStore
from nerdit.core.secrets import SHARED_SCOPE, SecretManager
from nerdit.core.services import LaunchEnvNotReady, ServiceController
from nerdit.daemon.secret_scope import app_referenced_shared_keys, daemon_reserved_shared_keys
from nerdit.db.models import Job, JobKind, JobStatus

_API = "https://api.example.com/v1"
_SENTINEL = "sk-provider-SENTINEL"


def _settings(*targets: dict) -> SimpleNamespace:
    return SimpleNamespace(notifications=NotificationsSettings(targets=list(targets)))


async def _alias(queries, alias: str, ref: str | None) -> None:  # noqa: ANN001
    await queries.upsert_ai_route(
        alias,
        provider="api" if ref else "ollama",
        model="m",
        base_url=_API if ref else None,
        api_key_ref=ref,
        owner_token_id="admin",
        admin=True,
    )


async def _service(queries, name: str, cfg: dict, desired: str = "running") -> None:  # noqa: ANN001
    job = Job(
        name=name,
        service_name=name,
        kind=JobKind.service,
        gpu_count=0,
        status=JobStatus.running,
        desired_state=desired,
        config=json.dumps(cfg),
    )
    await queries.reserve_service_for_token(job, admin=True)


def _job() -> Job:
    return Job(name="app", kind=JobKind.service, service_name="app", gpu_count=0)


async def test_reserved_set_is_alias_notification_and_git_keys(queries, tmp_path) -> None:  # noqa: ANN001
    await _alias(queries, "fast", "${secrets.shared.PK}")
    await _alias(queries, "local", None)
    await _service(queries, "git", {"source": {"token_ref": "${secrets.shared.GH}"}}, "stopped")
    await _service(queries, "own", {"source": {"token_ref": "${secrets.GH_OWN}"}})
    await _service(queries, "app", {"source": {"token_ref": "${github.installation}"}})
    live = _settings(
        {
            "url": "https://hooks.example.com/a",
            "secret_ref": "${secrets.shared.HMAC}",
            "auth_header_ref": "${secrets.shared.BEARER}",
        }
    )
    path = tmp_path / "config.toml"
    path.write_text(
        "[[notifications.targets]]\n"
        'url = "https://hooks.example.com/b"\n'
        'secret_ref = "${secrets.shared.STAGED}"\n'
    )
    expected = {"PK", "GH", "HMAC", "BEARER"}
    assert await daemon_reserved_shared_keys(queries, live) == expected
    assert await daemon_reserved_shared_keys(queries, live, ConfigStore(path)) == {
        *expected,
        "STAGED",
    }
    # A hand-edit that breaks the file leaves the running refs, not a 500.
    path.write_text("[notifications\n")
    assert await daemon_reserved_shared_keys(queries, live, ConfigStore(path)) == expected


async def test_app_references_map_every_spelling_to_its_rows(queries) -> None:  # noqa: ANN001
    await _service(
        queries,
        "web",
        {
            "env": {
                "A": "${vars.shared.ENV_V}",
                "B": "${secrets.shared.ENV_S}",
                "C": "${secrets.X}",
            },
            "ai": {"x": {"provider": "api", "api_key": "${secrets.shared.AI}"}},
            "db": {"y": {"provider": "external", "password": "${secrets.shared.DB}"}},
            "edge_auth": {"user": "ops", "password": "${secrets.shared.EDGE}"},
            "source": {"token_ref": "${secrets.shared.GH}"},
        },
        "stopped",
    )
    await _service(queries, "api", {"env": {"B": "${secrets.shared.ENV_S}", "D": "plain"}})
    users = await app_referenced_shared_keys(queries)
    assert {k: sorted(j.service_name or "" for j in v) for k, v in users.items()} == {
        "ENV_V": ["web"],
        "ENV_S": ["api", "web"],
        "AI": ["web"],
        "DB": ["web"],
        "EDGE": ["web"],
    }


# --- launch backstop ------------------------------------------------------------


def _controller(queries, mgr: SecretManager) -> ServiceController:  # noqa: ANN001
    return ServiceController(
        queries=queries,
        runtime=None,  # type: ignore[arg-type]
        secrets=mgr,
        reserved_shared_keys=partial(daemon_reserved_shared_keys, queries, _settings()),
    )


@pytest.mark.parametrize(
    ("cfg", "ai", "db_specs"),
    [
        ({"env": {"X": "${vars.shared.PK}"}}, None, None),
        (
            {},
            {
                "x": {
                    "provider": "api",
                    "model": "m",
                    "base_url": _API,
                    "api_key": "${secrets.shared.PK}",
                }
            },
            None,
        ),
        (
            {},
            None,
            {
                "y": {
                    "provider": "external",
                    "url": "redis://h:6379/0",
                    "password": "${secrets.shared.PK}",
                }
            },
        ),
    ],
    ids=["env", "ai", "db"],
)
async def test_launch_refuses_a_reserved_key_with_the_reason(
    queries, tmp_path, cfg, ai, db_specs
) -> None:  # noqa: ANN001
    mgr = SecretManager(tmp_path / "secrets")
    mgr.set(SHARED_SCOPE, {"PK": _SENTINEL})
    await _alias(queries, "fast", "${secrets.shared.PK}")
    with pytest.raises(LaunchEnvNotReady) as exc:
        await _controller(queries, mgr)._resolve_launch_env(_job(), cfg, 8000, ai, db_specs)
    assert exc.value.kind == "env_ref"
    assert "${secrets.shared.PK} is reserved for the daemon" in exc.value.message
    assert _SENTINEL not in exc.value.message


async def test_launch_keeps_other_and_shadowed_shared_refs(queries, tmp_path) -> None:  # noqa: ANN001
    mgr = SecretManager(tmp_path / "secrets")
    mgr.set(SHARED_SCOPE, {"PK": _SENTINEL, "APPK": "app-value"})
    mgr.set("app", {"PK": "own-value"})
    await _alias(queries, "fast", "${secrets.shared.PK}")
    env = {"A": "${secrets.shared.APPK}", "B": "${secrets.shared.PK}"}
    resolved = await _controller(queries, mgr)._resolve_launch_env(
        _job(), {"env": env}, 8000, None, None
    )
    assert resolved.env["A"] == "app-value" and resolved.env["B"] == "own-value"


async def test_launch_with_only_shadowed_shared_refs_never_computes_the_reserved_set(
    tmp_path,
) -> None:  # noqa: ANN001
    async def boom() -> frozenset[str]:
        raise AssertionError("reserved set computed")

    mgr = SecretManager(tmp_path / "secrets")
    mgr.set("app", {"PK": "own-value"})
    controller = ServiceController(
        queries=None,  # type: ignore[arg-type]
        runtime=None,  # type: ignore[arg-type]
        secrets=mgr,
        reserved_shared_keys=boom,
    )
    env = {"A": "${secrets.PK}", "B": "${secrets.shared.PK}"}
    resolved = await controller._resolve_launch_env(_job(), {"env": env}, 8000, None, None)
    assert resolved.env["A"] == resolved.env["B"] == "own-value"

"""Test git deployment with real validation, middleware and buildpack detection.

Mock only outbound cloning and queries; materialize a real Node context. Cover
SSRF and credential rejection, initial deployment, redeploy source replacement,
secret-reference resolution and redaction, error envelopes, and authorization
before cloning.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import nerdit.daemon.deploy_pipeline as pipeline
import nerdit.daemon.routes.deploy as deploy_mod
from nerdit.core.gitsource import GitSourceError, GitSourceInfo, canonical_repo
from nerdit.daemon.audit import AuditMiddleware, derive_action
from nerdit.daemon.auth import hash_token
from nerdit.daemon.errors import RequestIdMiddleware, register_error_handlers
from nerdit.daemon.middleware import ScopedTokenAuthMiddleware
from nerdit.daemon.routes.deploy import router as deploy_router
from nerdit.db.models import (
    ApiToken,
    Job,
    JobKind,
    JobStatus,
    Project,
    SecretClaim,
    TokenRole,
)
from nerdit.db.queries import ServiceNameClaimed

LEGACY = "legacy-global"
SUB_RAW = "sub-raw"
RO_RAW = "ro-raw"
REPO = "https://github.com/owner/repo"

_TOKENS = {
    hash_token(SUB_RAW): ApiToken(
        id="tok-sub", name="s", role=TokenRole.submitter, token_hash=hash_token(SUB_RAW)
    ),
    hash_token(RO_RAW): ApiToken(
        id="tok-ro", name="r", role=TokenRole.readonly, token_hash=hash_token(RO_RAW)
    ),
}


def _queries(existing: Job | None = None) -> AsyncMock:
    q = AsyncMock()
    q.get_api_token_by_hash = AsyncMock(side_effect=lambda h: _TOKENS.get(h))
    q.insert_audit_log = AsyncMock()
    q.touch_api_token = AsyncMock()
    q.get_service_by_name = AsyncMock(return_value=existing)
    q.get_model_by_ref = AsyncMock(return_value=None)
    q.get_service_endpoint = AsyncMock(return_value=None)
    q.get_job_gpus = AsyncMock(return_value=[])
    q.reserve_service_for_token = AsyncMock(side_effect=lambda job, **kw: job)
    q.get_secret_claim = AsyncMock(return_value=None)
    # (P40b) No `projects` row unless a test plants one: a bare AsyncMock would
    # return a truthy MagicMock and read as a foreign project.
    q.get_project_by_name = AsyncMock(return_value=None)
    q.update_service_config = AsyncMock()  # rollback / app-build revert
    q.update_service_config_guarded = AsyncMock()  # redeploy (CAS on max_version)
    return q


def _secret_manager(store: dict[str, dict[str, str]] | None = None) -> MagicMock:
    """A SecretManager double whose ``load(scope)`` returns *store*[scope] or {}."""
    mgr = MagicMock()
    data = store or {}
    mgr.load = MagicMock(side_effect=lambda scope: data.get(scope, {}))
    mgr.list_keys = MagicMock(side_effect=lambda scope: sorted(data.get(scope, {})))
    return mgr


def _make_app(
    queries: AsyncMock,
    tmp_path,
    *,
    with_audit: bool = False,
    git_enabled: bool = True,
    secret_manager: MagicMock | None = None,
) -> FastAPI:
    app = FastAPI()
    register_error_handlers(app)
    app.include_router(deploy_router)
    app.state.queries = queries
    settings = MagicMock()
    settings.daemon.max_upload_bytes = 10 * 1024 * 1024
    settings.daemon.upload_dir = str(tmp_path / "uploads")
    settings.daemon.max_concurrent_ingress = 4
    settings.git.enabled = git_enabled
    settings.git.allowed_hosts = ["github.com"]
    settings.git.github_host = "github.com"
    settings.git.clone_timeout_s = 120
    settings.git.max_clone_bytes = 10 * 1024 * 1024
    app.state.settings = settings
    app.state.secret_manager = secret_manager or _secret_manager()
    if with_audit:
        app.add_middleware(AuditMiddleware, get_queries=lambda: queries, get_event_bus=lambda: None)
    app.add_middleware(ScopedTokenAuthMiddleware, token=LEGACY, get_queries=lambda: queries)
    app.add_middleware(RequestIdMiddleware)
    return app


def _client(queries: AsyncMock, tmp_path, **kw) -> TestClient:
    return TestClient(_make_app(queries, tmp_path, **kw), raise_server_exceptions=False)


def _auth(raw: str) -> dict:
    return {"Authorization": f"Bearer {raw}"}


def _fake_clone(commit: str = "a" * 40, resolved: str = "main") -> AsyncMock:
    """An AsyncMock clone that materializes a real Node context dir under dest_dir."""

    async def _run(repo_url, *, dest_dir, ref=None, subdir=None, **_kw) -> GitSourceInfo:
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        # The context dir is the subdir when given; materialize the Node app there.
        ctx = dest / subdir if subdir else dest
        ctx.mkdir(parents=True, exist_ok=True)
        (ctx / "package.json").write_text(
            json.dumps({"name": "demo", "scripts": {"start": "node index.js"}})
        )
        (ctx / "index.js").write_text("console.log('hi')")
        return GitSourceInfo(commit_sha=commit, resolved_ref=ref or resolved, context_dir=ctx)

    return AsyncMock(side_effect=_run)


def _post(client: TestClient, monkeypatch, clone: AsyncMock, raw: str = SUB_RAW, **body):
    monkeypatch.setattr(pipeline, "clone_source", clone)
    payload = {"repo_url": REPO, "name": "demo"}
    payload.update(body)
    return client.post("/deploy/git", json=payload, headers=_auth(raw))


def _existing(cfg: dict | None = None, *, owner: str = "tok-sub") -> Job:
    base = {"image": "nerdit-app/demo:1", "build_version": 1, "max_version": 1, "port": 8000}
    if cfg:
        base.update(cfg)
    return Job(
        id="svc-1",
        service_name="demo",
        name="demo",
        kind=JobKind.service,
        gpu_count=0,
        submitted_by_token=owner,
        config=json.dumps(base),
    )


# --- R1: fresh 201 + source stamp --------------------------------------------


def test_r1_fresh_deploy_stamps_git_source(tmp_path, monkeypatch):
    q = _queries()
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["name"] == "demo"
    assert body["status"] == JobStatus.building.value

    job = q.reserve_service_for_token.call_args.args[0]
    cfg = json.loads(job.config)
    assert cfg["source"] == {
        "type": "git",
        "repo_url": REPO,
        "repo": "github.com/owner/repo",  # P33 D-GH-6 canonical identity
        "ref": "main",
        "commit_sha": "a" * 40,
    }
    # (P33 D-GH-10) The generation carries the same provenance, resolved at
    # clone time, plus a null remediation_code until it settles.
    ld = cfg["last_deploy"]
    assert (ld["repo"], ld["ref"], ld["sha"], ld["remediation_code"]) == (
        "github.com/owner/repo",
        "main",
        "a" * 40,
        None,
    )
    assert "subdir" not in cfg["source"]
    assert cfg["image"] == "nerdit-app/demo:1"
    clone.assert_awaited_once()


def test_r1_idempotency_key_persisted(tmp_path, monkeypatch):
    q = _queries()
    monkeypatch.setattr(pipeline, "clone_source", _fake_clone())
    resp = _client(q, tmp_path).post(
        "/deploy/git",
        json={"repo_url": REPO, "name": "demo"},
        headers={**_auth(SUB_RAW), "Idempotency-Key": "key-123"},
    )
    assert resp.status_code == 201, resp.text
    job = q.reserve_service_for_token.call_args.args[0]
    assert job.idempotency_key == "key-123"


def test_r1_fresh_git_deploy_stamps_queued_last_deploy(tmp_path, monkeypatch):
    """P13 WP2: the git ingress seeds ``config['last_deploy']`` = queued through the
    shared ``_finalize_deploy`` (create, version 1, forensics-clear) and the 201
    body projects it."""
    q = _queries()
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone())
    assert resp.status_code == 201, resp.text
    cfg = json.loads(q.reserve_service_for_token.call_args.args[0].config)
    ld = cfg["last_deploy"]
    assert ld["phase"] == "queued"
    assert ld["action"] == "create"
    assert ld["version"] == 1
    assert ld["reason"] is None
    assert ld["image"] == "nerdit-app/demo:1"
    # No stale crash forensics on a fresh generation.
    for key in ("last_exit_code", "oom_killed", "last_crash_at"):
        assert key not in cfg
    # The 201 body carries the stamp (ServiceResponse.last_deploy projection).
    assert resp.json()["last_deploy"] == ld


def test_r2_git_redeploy_stamps_queued_and_clears_forensics(tmp_path, monkeypatch):
    """P13 WP2: a git redeploy re-seeds queued at the bumped version and drops the
    previous generation's crash forensics carried by the dict(prev_cfg) copy."""
    existing = _existing(
        {
            "last_exit_code": 137,
            "oom_killed": True,
            "last_crash_at": "2026-07-09T00:00:00+00:00",
            "last_deploy": {"version": 1, "action": "create", "phase": "failed"},
        }
    )
    q = _queries(existing)
    written: dict = {}

    async def _apply(job_id, config_json, **kwargs):
        written["cfg"] = json.loads(config_json)
        existing.config = config_json
        return True

    q.update_service_config_guarded = AsyncMock(side_effect=_apply)
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone(commit="b" * 40))
    assert resp.status_code == 201, resp.text
    cfg = written["cfg"]
    for key in ("last_exit_code", "oom_killed", "last_crash_at"):
        assert key not in cfg
    ld = cfg["last_deploy"]
    assert ld["phase"] == "queued"
    assert ld["action"] == "redeploy"
    assert ld["version"] == 2
    assert ld["reason"] is None
    assert resp.json()["last_deploy"] == ld


def test_r1_subdir_recorded_in_source(tmp_path, monkeypatch):
    q = _queries()
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone(), subdir="services/api")
    assert resp.status_code == 201, resp.text
    cfg = json.loads(q.reserve_service_for_token.call_args.args[0].config)
    assert cfg["source"]["subdir"] == "services/api"


# --- edge-case #10: DNS-label name validated PRE-CLONE -----------------------


def test_bad_name_422_before_clone(tmp_path, monkeypatch):
    """A bad service name is a pydantic validation_error and never burns a clone."""
    q = _queries()
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone, name="Bad_Name")
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == "validation_error"
    clone.assert_not_awaited()


def test_long_name_422_before_clone(tmp_path, monkeypatch):
    q = _queries()
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone, name="a" * 64)
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == "validation_error"
    clone.assert_not_awaited()


def test_valid_name_reaches_clone(tmp_path, monkeypatch):
    q = _queries()
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone, name="good-name")
    assert resp.status_code == 201, resp.text
    clone.assert_awaited_once()


# --- edge-case #1: kind=model name rejected as a redeploy target -------------


def test_git_deploy_rejects_model_name_kind_mismatch(tmp_path, monkeypatch):
    model_row = Job(
        id="mdl-1",
        service_name="demo",
        name="demo",
        kind=JobKind.model,
        gpu_count=0,
        status=JobStatus.running,
        config="{}",
    )
    q = _queries(model_row)
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone)
    assert resp.status_code == 409, resp.text
    assert resp.json()["code"] == "deploy.kind_mismatch"
    clone.assert_not_awaited()


# --- R2: redeploy version bump + stamp replacement ---------------------------


def test_r2_redeploy_bumps_version_and_replaces_stamp(tmp_path, monkeypatch):
    existing = _existing({"source": {"type": "zip"}})
    q = _queries(existing)
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone(commit="b" * 40))
    assert resp.status_code == 201, resp.text
    q.reserve_service_for_token.assert_not_called()
    cfg = json.loads(q.update_service_config_guarded.call_args.args[1])
    assert cfg["image"] == "nerdit-app/demo:2"
    assert cfg["build_version"] == 2
    assert cfg["previous_image"] == "nerdit-app/demo:1"
    # Source stamp replaced wholesale (git over the prior zip stamp).
    assert cfg["source"]["type"] == "git"
    assert cfg["source"]["commit_sha"] == "b" * 40


# --- R3: token_ref resolution ------------------------------------------------


def _shared_referenced(q) -> list:
    return [
        c.kwargs
        for c in q.insert_audit_log.await_args_list
        if c.kwargs.get("action") == "secret.shared_referenced"
    ]


def test_r3a_shared_token_ref_resolves_and_stays_secret(tmp_path, monkeypatch):
    q = _queries()
    mgr = _secret_manager({"demo": {}, "_shared": {"GITHUB_TOKEN": "tok-value"}})
    clone = _fake_clone()
    client = _client(q, tmp_path, with_audit=True, secret_manager=mgr)
    resp = _post(client, monkeypatch, clone, token_ref="${secrets.shared.GITHUB_TOKEN}")
    assert resp.status_code == 201, resp.text
    # clone_source received the resolved raw token via its kwarg.
    assert clone.await_args.kwargs["token"] == "tok-value"
    # A shared-referenced audit row was recorded for the requester.
    calls = _shared_referenced(q)
    assert len(calls) == 1
    assert json.loads(calls[0]["params_redacted"]) == {"service": "demo", "keys": ["GITHUB_TOKEN"]}
    # The raw value never leaks: not in the persisted row, audit inserts, or body.
    row_cfg = json.dumps(json.loads(q.reserve_service_for_token.call_args.args[0].config))
    assert "tok-value" not in row_cfg
    assert "tok-value" not in json.dumps([c.kwargs for c in q.insert_audit_log.await_args_list])
    assert "tok-value" not in resp.text


def test_r3_shared_token_ref_an_app_reads_is_409_before_the_clone(tmp_path, monkeypatch):
    """F48 mirror: names only the apps the caller manages, counts the rest."""
    ref = "${secrets.shared.GITHUB_TOKEN}"
    q = _queries()
    q.list_jobs = AsyncMock(
        return_value=[
            Job(
                kind=JobKind.service,
                name="web",
                service_name="web",
                submitted_by_token="tok-sub",
                config=json.dumps({"env": {"GH": "${vars.shared.GITHUB_TOKEN}"}}),
            ),
            Job(
                kind=JobKind.service,
                name="foreign",
                service_name="foreign",
                submitted_by_token="tok-x",
                config=json.dumps({"ai": {"x": {"provider": "api", "api_key": ref}}}),
            ),
        ]
    )
    mgr = _secret_manager({"_shared": {"GITHUB_TOKEN": "tok-value"}})
    clone = _fake_clone()
    client = _client(q, tmp_path, with_audit=True, secret_manager=mgr)
    resp = _post(client, monkeypatch, clone, token_ref=ref)
    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["code"] == "secret.in_use_by_app"
    assert body["apps"] == ["web"] and body["app_count"] == 2
    assert "foreign" not in resp.text and "tok-value" not in resp.text
    clone.assert_not_awaited()
    q.reserve_service_for_token.assert_not_called()
    assert _shared_referenced(q) == []


def test_r3a_per_service_scope_takes_precedence(tmp_path, monkeypatch):
    """A per-service KEY overrides the shared store (P8 escape-hatch precedence).

    The per-service scope is only consulted for an OWNED existing service (a
    redeploy), so this exercises the precedence on a row owned by the poster.
    """
    q = _queries(_existing())  # owned by tok-sub (the SUB_RAW poster)
    mgr = _secret_manager({"demo": {"GITHUB_TOKEN": "svc-tok"}, "_shared": {"GITHUB_TOKEN": "sh"}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr),
        monkeypatch,
        clone,
        token_ref="${secrets.shared.GITHUB_TOKEN}",
    )
    assert resp.status_code == 201, resp.text
    assert clone.await_args.kwargs["token"] == "svc-tok"
    # Resolved from the per-service scope, so no shared-referenced row.
    assert _shared_referenced(q) == []


def test_r3a_unscoped_token_ref_resolves_on_owned_redeploy(tmp_path, monkeypatch):
    """An unscoped ${secrets.KEY} resolves the service scope only for an owner."""
    q = _queries(_existing())  # owned by tok-sub → per-service scope is legitimate
    mgr = _secret_manager({"demo": {"GH": "svc-value"}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr), monkeypatch, clone, token_ref="${secrets.GH}"
    )
    assert resp.status_code == 201, resp.text
    assert clone.await_args.kwargs["token"] == "svc-value"
    assert _shared_referenced(q) == []


def test_r3_fresh_deploy_unscoped_token_ref_forbidden(tmp_path, monkeypatch):
    """A per-service token_ref on a FRESH deploy is rejected before the clone:
    the row was never owner-checked, and secret files outlive a deleted service."""
    q = _queries()  # fresh — no existing row
    mgr = _secret_manager({"demo": {"GH": "svc-value"}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr), monkeypatch, clone, token_ref="${secrets.GH}"
    )
    assert resp.status_code == 403
    assert resp.json()["code"] == "deploy.git_token_scope"
    clone.assert_not_awaited()


def test_r3_fresh_deploy_ignores_leftover_service_scope(tmp_path, monkeypatch):
    """A fresh deploy reusing a deleted service's name must NOT resolve the
    previous owner's leftover per-service secret; a shared ref reads the shared
    store ALONE (the credential-reuse escalation Codex flagged on PR #65)."""
    q = _queries()  # fresh — name reused, no row
    mgr = _secret_manager(
        {"demo": {"GITHUB_TOKEN": "leftover-prev-owner"}, "_shared": {"GITHUB_TOKEN": "sh-value"}}
    )
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr),
        monkeypatch,
        clone,
        token_ref="${secrets.shared.GITHUB_TOKEN}",
    )
    assert resp.status_code == 201, resp.text
    # Resolved from the shared store, NEVER the leftover per-service scope.
    assert clone.await_args.kwargs["token"] == "sh-value"


def test_r3_token_ref_redacted_in_audit(tmp_path, monkeypatch):
    """token_ref is masked in the deploy.git_create audit row: neither the raw
    value nor the reference string (which reveals the secret scope/key) leaks."""
    q = _queries(_existing())  # owned redeploy → unscoped ref allowed, no shared row
    mgr = _secret_manager({"demo": {"GH": "svc-value"}})
    clone = _fake_clone()
    client = _client(q, tmp_path, with_audit=True, secret_manager=mgr)
    resp = _post(client, monkeypatch, clone, token_ref="${secrets.GH}")
    assert resp.status_code == 201, resp.text
    audit = [c.kwargs for c in q.insert_audit_log.await_args_list]
    dumped = json.dumps(audit)
    assert "svc-value" not in dumped  # the resolved value never
    assert "${secrets.GH}" not in dumped  # nor the reference string
    create = [c for c in audit if c.get("action") == "deploy.git_create"]
    assert create, "expected a deploy.git_create audit row"
    assert json.loads(create[0]["params_redacted"])["token_ref"] == "***"


def test_r3b_bad_token_ref_422_before_clone(tmp_path, monkeypatch):
    q = _queries()
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone, token_ref="${secrets.lower}")
    assert resp.status_code == 422
    assert resp.json()["code"] == "deploy.git_token_ref_invalid"
    clone.assert_not_awaited()


def test_r3c_missing_token_ref_key_422(tmp_path, monkeypatch):
    q = _queries()
    mgr = _secret_manager({"demo": {}, "_shared": {}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr),
        monkeypatch,
        clone,
        token_ref="${secrets.shared.MISSING}",
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "deploy.git_token_unresolved"
    clone.assert_not_awaited()


# --- R4: GitSourceError → structured envelope --------------------------------


def test_r4_git_unavailable_maps_to_envelope(tmp_path, monkeypatch):
    q = _queries()
    clone = AsyncMock(side_effect=GitSourceError(503, "deploy.git_unavailable", "no git binary"))
    resp = _post(_client(q, tmp_path), monkeypatch, clone)
    assert resp.status_code == 503
    assert resp.json()["code"] == "deploy.git_unavailable"


def test_r4_host_forbidden_before_clone(tmp_path, monkeypatch):
    """A non-allowed host is rejected by the REAL validator, clone never called."""
    q = _queries()
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone, repo_url="https://evil.com/o/r")
    assert resp.status_code == 422
    assert resp.json()["code"] == "deploy.git_host_forbidden"
    clone.assert_not_awaited()


# --- R5: pre-clone authz ordering + guard hygiene ----------------------------


def test_r5_redeploy_non_owner_forbidden_before_clone(tmp_path, monkeypatch):
    existing = _existing(owner="someone-else")
    q = _queries(existing)
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone)  # SUB_RAW = tok-sub
    assert resp.status_code == 403
    assert resp.json()["code"] == "forbidden"
    clone.assert_not_called()
    q.update_service_config_guarded.assert_not_called()


def test_r5_userinfo_url_422_leaves_no_audit_trace(tmp_path, monkeypatch):
    q = _queries()
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, with_audit=True),
        monkeypatch,
        clone,
        repo_url="https://user:tok@github.com/o/r",
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "deploy.git_url_credentials"
    clone.assert_not_awaited()
    # The guard runs before audit_params is set: no repo_url in any audit row.
    logged = json.dumps([c.kwargs for c in q.insert_audit_log.await_args_list])
    assert "repo_url" not in logged
    assert "github.com/o/r" not in logged


def test_r5_git_disabled_forbidden(tmp_path, monkeypatch):
    q = _queries()
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path, git_enabled=False), monkeypatch, clone)
    assert resp.status_code == 403
    assert resp.json()["code"] == "deploy.git_disabled"
    clone.assert_not_awaited()


def test_r5_reserved_name_422(tmp_path, monkeypatch):
    q = _queries()
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone(), name="shared")
    assert resp.status_code == 422
    assert resp.json()["code"] == "service.reserved_name"


def test_r5_readonly_blocked(tmp_path, monkeypatch):
    q = _queries()
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone, raw=RO_RAW)
    assert resp.status_code == 403
    clone.assert_not_awaited()


# --- R6: build_context_root stamping + clone-root cleanup (F3) ---------------


def test_r6_subdir_stamps_build_context_root(tmp_path, monkeypatch):
    q = _queries()
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone, subdir="services/api")
    assert resp.status_code == 201, resp.text
    dest = Path(clone.await_args.kwargs["dest_dir"])
    cfg = json.loads(q.reserve_service_for_token.call_args.args[0].config)
    # The clone ROOT is stamped so the controller cleans up the whole tree,
    # while the build context stays the nested subdir docker builds from.
    assert cfg["build_context_root"] == str(dest)
    assert cfg["build_context_dir"] == str(dest / "services/api")


def test_r6_subdir_finalize_failure_removes_clone_root(tmp_path, monkeypatch):
    q = _queries()

    async def _run(repo_url, *, dest_dir, ref=None, subdir=None, **_kw) -> GitSourceInfo:
        dest = Path(dest_dir)
        ctx = dest / subdir if subdir else dest
        ctx.mkdir(parents=True, exist_ok=True)  # clone root exists before finalize
        # No buildpack files → detect() raises → _finalize_deploy 400s.
        (ctx / "README.md").write_text("nothing to build here")
        return GitSourceInfo(commit_sha="a" * 40, resolved_ref=ref or "main", context_dir=ctx)

    clone = AsyncMock(side_effect=_run)
    resp = _post(_client(q, tmp_path), monkeypatch, clone, subdir="services/api")
    assert resp.status_code == 400, resp.text
    assert resp.json()["code"] == "deploy.no_buildpack"
    dest = Path(clone.await_args.kwargs["dest_dir"])
    assert not dest.exists()  # whole clone root removed, not just the subdir


# --- WP8: generated .dockerignore at the git ingress -------------------------


def test_git_deploy_generates_dockerignore(tmp_path, monkeypatch):
    """P13 WP8: a git buildpack deploy gets a generated .dockerignore in the
    build context — the guard the plan singles out (git ships node_modules/.venv
    into images today), pinned at the git route so it never regresses out of the
    shared ``_finalize_deploy``."""
    q = _queries()
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone)
    assert resp.status_code == 201, resp.text
    cfg = json.loads(q.reserve_service_for_token.call_args.args[0].config)
    ignore = Path(cfg["build_context_dir"]) / ".dockerignore"
    assert ignore.is_file()
    body = ignore.read_text()
    for pat in ("node_modules", ".git", "__pycache__", ".venv"):
        assert pat in body


def test_git_deploy_preserves_repo_dockerignore(tmp_path, monkeypatch):
    """A .dockerignore committed in the repo is preserved, never clobbered."""
    q = _queries()

    async def _run(repo_url, *, dest_dir, ref=None, subdir=None, **_kw) -> GitSourceInfo:
        ctx = Path(dest_dir)
        ctx.mkdir(parents=True, exist_ok=True)
        (ctx / "package.json").write_text(
            json.dumps({"name": "demo", "scripts": {"start": "node index.js"}})
        )
        (ctx / "index.js").write_text("console.log('hi')")
        (ctx / ".dockerignore").write_text("# repo file\nsecret.txt\n")
        return GitSourceInfo(commit_sha="a" * 40, resolved_ref=ref or "main", context_dir=ctx)

    clone = AsyncMock(side_effect=_run)
    resp = _post(_client(q, tmp_path), monkeypatch, clone)
    assert resp.status_code == 201, resp.text
    cfg = json.loads(q.reserve_service_for_token.call_args.args[0].config)
    ignore = Path(cfg["build_context_dir"]) / ".dockerignore"
    assert ignore.read_text() == "# repo file\nsecret.txt\n"


def _clone_with(extra: list[str]) -> AsyncMock:
    """A Node clone that also materializes each relative file path in *extra*."""
    base = _fake_clone()

    async def _run(repo_url, **kw) -> GitSourceInfo:
        info = await base.side_effect(repo_url, **kw)
        for rel in extra:
            (info.context_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            (info.context_dir / rel).write_text("x")
        return info

    return AsyncMock(side_effect=_run)


def _excluded_hint(texts: list[str]) -> str:
    return next(t for t in texts if "generated .dockerignore left" in t)


def test_git_buildpack_names_excluded_paths_but_ships_data(tmp_path, monkeypatch):
    """data/ is no longer excluded; what still is gets named in hints."""
    q = _queries()
    clone = _clone_with(["node_modules/p/i.js", "data/seed.json", "x.pyc"])
    resp = _post(_client(q, tmp_path), monkeypatch, clone)
    assert resp.status_code == 201, resp.text
    hint = _excluded_hint(resp.json()["hints"])
    assert "node_modules/" in hint and "x.pyc" in hint and "data" not in hint
    cfg = json.loads(q.reserve_service_for_token.call_args.args[0].config)
    assert "data" not in (Path(cfg["build_context_dir"]) / ".dockerignore").read_text()


def test_git_excluded_hint_capped_and_mirrored_in_dry_run(tmp_path, monkeypatch):
    """15 excluded dirs show 10 plus "(+5 more)", same text in the dry-run plan."""
    extra = [f"p{i:02d}/node_modules/x.js" for i in range(15)]
    resp = _post(_client(_queries(), tmp_path), monkeypatch, _clone_with(extra))
    hint = _excluded_hint(resp.json()["hints"])
    assert "p09/node_modules/" in hint and "p10/" not in hint and "(+5 more)" in hint
    client = _client(_queries(), tmp_path)
    monkeypatch.setattr(pipeline, "clone_source", _clone_with(extra))
    plan = client.post(
        "/deploy/git",
        json={"repo_url": REPO, "name": "demo"},
        params={"dry_run": "true"},
        headers=_auth(SUB_RAW),
    ).json()
    assert _excluded_hint(plan["warnings"]) == hint


# --- env null-delete + dry_run (P13 WP9) -------------------------------------


def test_git_redeploy_env_null_delete(tmp_path, monkeypatch):
    """A git redeploy body with a null env value deletes that key (P13 WP9)."""
    existing = _existing({"env": {"KEEP": "1", "DROP": "2"}})
    q = _queries(existing)
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone(), env={"DROP": None, "NEW": "3"})
    assert resp.status_code == 201, resp.text
    cfg = json.loads(q.update_service_config_guarded.call_args.args[1])
    # P14 WP-A1: the implicit /data wedge injects NERDIT_DATA_DIR via setdefault.
    assert cfg["env"] == {"KEEP": "1", "NEW": "3", "NERDIT_DATA_DIR": "/data"}


def test_git_dry_run_writes_nothing_and_cleans_clone(tmp_path, monkeypatch):
    """A git dry-run returns the plan (200), writes nothing, and removes the clone."""
    q = _queries()
    clone = _fake_clone()
    monkeypatch.setattr(pipeline, "clone_source", clone)
    resp = _client(q, tmp_path).post(
        "/deploy/git",
        params={"dry_run": "true"},
        json={"repo_url": REPO, "name": "demo"},
        headers=_auth(SUB_RAW),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["dry_run"] is True
    assert body["action"] == "create"
    assert body["buildpack"] == "node"
    q.reserve_service_for_token.assert_not_called()
    q.update_service_config_guarded.assert_not_called()
    clone.assert_awaited_once()
    # The clone ROOT (dest_dir under upload_dir) is removed on the dry-run path.
    upload_dir = Path(tmp_path) / "uploads"
    leftover = [p for p in upload_dir.iterdir()] if upload_dir.exists() else []
    assert leftover == []


async def test_git_dry_run_takes_the_ingress_slot_and_the_disk_floor(tmp_path, monkeypatch):
    """(F91) A dry-run clone is not free: it waits for a slot and needs free disk."""
    import asyncio

    import httpx

    from nerdit.daemon import uploads

    clone = _fake_clone()
    monkeypatch.setattr(pipeline, "clone_source", clone)
    app = _make_app(_queries(), tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:

        def dry_run():
            return client.post(
                "/deploy/git",
                params={"dry_run": "true"},
                json={"repo_url": REPO, "name": "demo"},
                headers=_auth(SUB_RAW),
            )

        # This loop's first caller sizes the semaphore: one slot, held here.
        async with uploads.ingress_slot(1):
            pending = asyncio.ensure_future(dry_run())
            await asyncio.sleep(0.2)
            assert not pending.done()
            clone.assert_not_awaited()
        assert (await asyncio.wait_for(pending, 5)).status_code == 200
        clone.assert_awaited_once()

        monkeypatch.setattr(uploads, "free_bytes_for", lambda _root: 0)
        resp = await dry_run()
    assert resp.status_code == 409, resp.text
    body = resp.json()
    assert body["code"] == "deploy.insufficient_disk"
    assert body["required_bytes"] == 10 * 1024 * 1024 + uploads.INGRESS_DISK_MARGIN_BYTES
    clone.assert_awaited_once()  # refused before the clone


def test_git_dry_run_audited_as_deploy_git_plan(tmp_path, monkeypatch):
    q = _queries()
    monkeypatch.setattr(pipeline, "clone_source", _fake_clone())
    resp = _client(q, tmp_path, with_audit=True).post(
        "/deploy/git",
        params={"dry_run": "true"},
        json={"repo_url": REPO, "name": "demo", "env": {"SECRET_ENV": "super-secret"}},
        headers=_auth(SUB_RAW),
    )
    assert resp.status_code == 200, resp.text
    kwargs = q.insert_audit_log.await_args.kwargs
    assert kwargs["action"] == "deploy.git_plan"
    assert "super-secret" not in json.dumps(kwargs)  # env value never audited
    q.reserve_service_for_token.assert_not_called()


def test_git_dry_run_token_ref_redacted_under_deploy_git_plan(tmp_path, monkeypatch):
    """The 1.10 redaction pin under the OVERRIDDEN action name: a dry-run with a
    token_ref audits as ``deploy.git_plan`` with the reference masked exactly as
    under ``deploy.git_create`` — neither the resolved raw token nor the
    reference string (which reveals the secret scope/key) ever lands."""
    q = _queries()  # fresh deploy → shared-scope ref (unscoped is 403 pre-clone)
    mgr = _secret_manager({"demo": {}, "_shared": {"GH_TOKEN": "raw-token-value"}})
    monkeypatch.setattr(pipeline, "clone_source", _fake_clone())
    resp = _client(q, tmp_path, with_audit=True, secret_manager=mgr).post(
        "/deploy/git",
        params={"dry_run": "true"},
        json={
            "repo_url": REPO,
            "name": "demo",
            "token_ref": "${secrets.shared.GH_TOKEN}",
            "env": {"SECRET_ENV": "super-secret"},
        },
        headers=_auth(SUB_RAW),
    )
    assert resp.status_code == 200, resp.text
    audit = [c.kwargs for c in q.insert_audit_log.await_args_list]
    dumped = json.dumps(audit)
    assert "raw-token-value" not in dumped  # the resolved value never
    assert "${secrets.shared.GH_TOKEN}" not in dumped  # nor the reference string
    assert "super-secret" not in dumped  # env values masked too
    plan = [c for c in audit if c.get("action") == "deploy.git_plan"]
    assert plan, "expected a deploy.git_plan audit row"
    assert json.loads(plan[0]["params_redacted"])["token_ref"] == "***"
    q.reserve_service_for_token.assert_not_called()
    q.update_service_config_guarded.assert_not_called()


# --- audit action mapping ----------------------------------------------------


def test_derive_action_deploy_git():
    action, target_type, target_id = derive_action("POST", "/deploy/git")
    assert action == "deploy.git_create"
    assert target_type == "service"
    assert target_id is None
    # /api mount collapses to the same action.
    assert derive_action("POST", "/api/deploy/git")[0] == "deploy.git_create"


# --- PR1: audit target attribution -------------------------------------------


def test_git_deploy_attributes_audit_target_to_service_name(tmp_path, monkeypatch):
    """derive_action leaves deploy.git_create's target null; the route stamps the
    validated body.name so the git event is attributable to the service."""
    q = _queries()
    resp = _post(_client(q, tmp_path, with_audit=True), monkeypatch, _fake_clone())
    assert resp.status_code == 201, resp.text
    create = [
        c.kwargs
        for c in q.insert_audit_log.await_args_list
        if c.kwargs.get("action") == "deploy.git_create"
    ]
    assert create, "expected a deploy.git_create audit row"
    assert create[0]["target_type"] == "service"
    assert create[0]["target_id"] == "demo"


def test_git_deploy_response_carries_summary_and_hints(tmp_path, monkeypatch):
    """(Agent-DX) The git ingress reaches the SHARED ``_finalize_deploy`` tail,
    so the DX channel arrives with no per-ingress code — and the route declares
    no ``response_model``, so the additive keys survive to the wire."""
    q = _queries()
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone())
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert set(body["summary"]) == {"app", "status", "version", "public_url"}
    assert body["summary"]["app"] == body["name"] == "demo"
    assert body["summary"]["status"] == body["status"]
    assert isinstance(body["hints"], list)


# --- P33 WP-R: token_ref = ${github.installation} (D-GH-3 / D-GH-9) ----------


def _link_manager(
    tokens: dict[str, str],
    *,
    link_state: str = "connected",
    pro_mirror: str = "never",
    expired: int = 0,
) -> MagicMock:
    """Model repository tokens and independent public-share eligibility.

    ``tokens`` are the live installations; ``expired`` adds held-but-lapsed ones.
    """
    mgr = MagicMock()
    mgr.github_token_for_repo = MagicMock(side_effect=lambda slug: tokens.get(slug))
    mgr.github_installations = MagicMock(return_value=tuple(tokens))
    mgr.github_mirror_held = MagicMock(return_value=(len(tokens) + expired, None))
    # The auth middleware also consults a wired manager for relay capabilities:
    # an explicit "no" keeps the test bearers resolving as ordinary tokens.
    mgr.validate_capability = MagicMock(return_value=False)
    mgr.status = MagicMock(return_value=SimpleNamespace(state=link_state))
    mgr.pro_mirror_state = MagicMock(return_value=pro_mirror)
    return mgr


def _gh_client(
    q,
    tmp_path,
    tokens: dict[str, str] | None,
    mgr=None,
    *,
    link_state: str = "connected",
    pro_mirror: str = "never",
    **kw,
) -> TestClient:
    app = _make_app(q, tmp_path, secret_manager=mgr, **kw)
    if tokens is not None:
        app.state.link_manager = _link_manager(tokens, link_state=link_state, pro_mirror=pro_mirror)
    return TestClient(app, raise_server_exceptions=False)


def _own_installation_row(repo_url: str = REPO):
    """Queries holding the submitter's own row, already deployed from `repo_url`
    with `${github.installation}`: the one repository a submitter may name."""
    return _queries(
        _existing(
            {
                "source": {
                    "type": "git",
                    "repo_url": repo_url,
                    "repo": canonical_repo(repo_url),
                    "token_ref": "${github.installation}",
                }
            }
        )
    )


def test_github_ref_resolves_by_repo_on_a_fresh_deploy(tmp_path, monkeypatch):
    """A fresh deploy may use the literal: no per-service scope is read, so the
    ``deploy.git_token_scope`` carve-out does not apply; the lookup is by the
    canonical owner/name of the request URL."""
    sentinel = "ghs-zqxjkw-ZQXJKW"
    q = _queries()
    mgr = _secret_manager({"demo": {}, "_shared": {}})
    clone = _fake_clone()
    client = _gh_client(q, tmp_path, {"owner/repo": sentinel}, mgr, with_audit=True)
    resp = _post(
        client,
        monkeypatch,
        clone,
        raw=LEGACY,
        repo_url="https://GitHub.com/Owner/Repo.git",
        token_ref="${github.installation}",
    )
    assert resp.status_code == 201, resp.text
    assert clone.await_args.kwargs["token"] == sentinel
    client.app.state.link_manager.github_token_for_repo.assert_called_once_with("owner/repo")
    mgr.load.assert_not_called()
    assert _shared_referenced(q) == []
    row_cfg = json.loads(q.reserve_service_for_token.call_args.args[0].config)
    assert row_cfg["source"]["token_ref"] == "${github.installation}"
    assert sentinel not in json.dumps(row_cfg)
    assert sentinel not in json.dumps([c.kwargs for c in q.insert_audit_log.await_args_list])
    assert sentinel not in resp.text


def test_github_ref_without_a_link_manager_is_422_with_the_hint(tmp_path, monkeypatch):
    """D-GH-9: the explicit user action is the one loud surface."""
    q = _queries()
    clone = _fake_clone()
    resp = _post(
        _gh_client(q, tmp_path, None),
        monkeypatch,
        clone,
        raw=LEGACY,
        token_ref="${github.installation}",
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "deploy.github_token_absent"
    assert body["detail"] == _ABSENT_DETAIL
    assert body["hint"] == (
        "this node is not linked to Nerdit Cloud or its link is offline, so no GitHub "
        "installation token has been pushed — run `nerdit link` and check "
        "`nerdit doctor`, then retry; or pass a `${secrets.*}` token_ref"
    )
    clone.assert_not_awaited()


@pytest.mark.parametrize("own_repo", [None, "https://github.com/owner/other"])
def test_a_submitter_cannot_point_the_installation_token_at_a_new_repo(
    tmp_path, monkeypatch, own_repo
):
    """The installation token may cover every repository of the account, so a
    submitter names only the one its own row already deploys: no lookup, no clone."""
    q = _own_installation_row(own_repo) if own_repo else _queries()
    clone = _fake_clone()
    client = _gh_client(q, tmp_path, {"owner/repo": "ghs-x"})
    resp = _post(client, monkeypatch, clone, token_ref="${github.installation}")
    assert resp.status_code == 403, resp.text
    assert resp.json()["code"] == "deploy.github_installation_repo"
    client.app.state.link_manager.github_token_for_repo.assert_not_called()
    clone.assert_not_awaited()


def test_a_submitter_redeploys_its_own_installation_repo(tmp_path, monkeypatch):
    clone = _fake_clone()
    client = _gh_client(_own_installation_row(), tmp_path, {"owner/repo": "ghs-x"})
    resp = _post(client, monkeypatch, clone, token_ref="${github.installation}")
    assert resp.status_code in (200, 201), resp.text
    assert clone.await_args.kwargs["token"] == "ghs-x"


_ABSENT_DETAIL = (
    "token_ref '${github.installation}' resolves to no installation token for this repository."
)

_SUBMITTER_HINT = (
    "this token cannot install the Nerdit GitHub App or write a shared secret — "
    "ask the node owner to install the app on this repository, or to run "
    "`nerdit secrets set --shared --prompt GITHUB_TOKEN`, then pass "
    "token_ref '${secrets.shared.GITHUB_TOKEN}'"
)


def test_a_submitter_is_told_to_ask_the_owner_for_the_github_token(tmp_path, monkeypatch):
    """Audit A22: a submitter can neither install the App nor write the shared
    scope, so the hint names who can. Status, code and detail are the admin's."""
    q = _own_installation_row()
    clone = _fake_clone()
    resp = _post(
        _gh_client(q, tmp_path, None), monkeypatch, clone, token_ref="${github.installation}"
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "deploy.github_token_absent"
    assert body["hint"].endswith("; " + _SUBMITTER_HINT)
    assert body["hint"].startswith("this node is not linked to Nerdit Cloud")
    clone.assert_not_awaited()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            SUB_RAW,
            "repository not found or private — verify the URL is correct and the repo "
            "is public; for a private repository this token cannot write a shared "
            "secret, so ask the node owner to run `nerdit secrets set --shared --prompt "
            "KEY`, then pass token_ref '${secrets.shared.KEY}'",
        ),
        (
            LEGACY,
            "repository not found or private — verify the URL is correct and the "
            "repo is public, or pass token_ref (a ${secrets.shared.KEY} reference) "
            "for a private repository.",
        ),
    ],
    ids=["submitter", "admin"],
)
def test_a_private_repo_clone_hint_matches_the_caller_role(tmp_path, monkeypatch, raw, expected):
    """Audit A22, second envelope: the unauthenticated clone of a private repo."""
    q = _queries()
    clone = AsyncMock(
        side_effect=GitSourceError(
            400,
            "deploy.git_clone_failed",
            "git clone failed: fatal: could not read Username for 'https://github.com'",
            hint=(
                "repository not found or private — verify the URL is correct and the "
                "repo is public, or pass token_ref (a ${secrets.shared.KEY} reference) "
                "for a private repository."
            ),
        )
    )
    resp = _post(_client(q, tmp_path), monkeypatch, clone, raw=raw)
    assert resp.status_code == 400
    body = resp.json()
    assert body["code"] == "deploy.git_clone_failed"
    assert body["hint"] == expected


def test_github_ref_for_a_repo_outside_every_installation_is_422(tmp_path, monkeypatch):
    q = _queries()
    clone = _fake_clone()
    resp = _post(
        _gh_client(q, tmp_path, {"someone/else": "ghs-x"}),
        monkeypatch,
        clone,
        raw=LEGACY,
        token_ref="${github.installation}",
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "deploy.github_token_absent"
    clone.assert_not_awaited()


def test_github_ref_is_never_offered_to_a_non_github_host(tmp_path, monkeypatch):
    q = _queries()
    clone = _fake_clone()
    client = _gh_client(q, tmp_path, {"owner/repo": "ghs-x"}, git_enabled=True)
    client.app.state.settings.git.allowed_hosts = ["github.com", "gitlab.com"]
    resp = _post(
        client,
        monkeypatch,
        clone,
        raw=LEGACY,
        repo_url="https://gitlab.com/owner/repo",
        token_ref="${github.installation}",
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "deploy.github_token_absent"
    client.app.state.link_manager.github_token_for_repo.assert_not_called()
    clone.assert_not_awaited()


@pytest.mark.parametrize("pro_mirror", ["fresh_false", "fresh_true", "stale", "never"])
@pytest.mark.parametrize("role", [LEGACY, SUB_RAW])
def test_github_absence_ignores_public_share_eligibility(tmp_path, monkeypatch, pro_mirror, role):
    """Missing repository authorization never sends a beta user to a paid plan."""
    clone = _fake_clone()
    q = _own_installation_row() if role == SUB_RAW else _queries()
    client = _gh_client(q, tmp_path, {}, pro_mirror=pro_mirror)
    resp = _post(client, monkeypatch, clone, raw=role, token_ref="${github.installation}")
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert body["code"] == "deploy.github_token_absent"
    assert "Nerdit GitHub App" in body["hint"]
    assert "plan" not in body["hint"]
    assert "upgrade" not in body["hint"]
    clone.assert_not_awaited()


@pytest.mark.parametrize(
    "case",
    [
        (None, {}, "https://github.com/owner/repo", ["not linked", "`nerdit link`"]),
        ({}, {"link_state": "backoff"}, "https://github.com/owner/repo", ["link is offline"]),
        (
            {"owner/repo": "ghs-x"},
            {},
            "https://github.com/owner",
            ["github.com owner/name repository URL"],
        ),
        (
            {"someone/else": "ghs-sentinel-live"},
            {},
            "https://github.com/owner/repo",
            [
                "none covers this repository",
                "add it to the Nerdit GitHub App installation's selected repositories",
                "pick it for this node in the console (Deploy from GitHub does both)",
            ],
        ),
        ({}, {"expired": 1}, "https://github.com/owner/repo", ["expired", "not re-pushed"]),
        (
            {},
            {},
            "https://github.com/owner/repo",
            ["no GitHub installation token has been pushed", "account is active"],
        ),
    ],
    ids=["no-manager", "offline", "not-owner-name", "not-covered", "expired", "never-pushed"],
)
@pytest.mark.parametrize("role", [LEGACY, SUB_RAW])
def test_github_absence_hint_names_the_cause(tmp_path, monkeypatch, case, role):
    """Point 5: the hint says why; status, code and detail stay GitWatch's pair."""
    tokens, kw, repo_url, expected = case
    clone = _fake_clone()
    q = _own_installation_row(repo_url) if role == SUB_RAW else _queries()
    client = _gh_client(q, tmp_path, None)
    if tokens is not None:
        client.app.state.link_manager = _link_manager(tokens, **kw)
    resp = _post(
        client, monkeypatch, clone, raw=role, repo_url=repo_url, token_ref="${github.installation}"
    )
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert body["code"] == "deploy.github_token_absent"
    assert body["detail"] == _ABSENT_DETAIL
    for part in expected:
        assert part in body["hint"], (part, body["hint"])
    if role == SUB_RAW:
        assert "ask the node owner" in body["hint"]
    # States only: no token value, repository slug or installation identity.
    for leak in ("ghs-", "owner/repo", "someone/else"):
        assert leak not in body["hint"]
    clone.assert_not_awaited()


@pytest.mark.parametrize("token_ref", ["${github.installation}", "${secrets.shared.GITHUB_TOKEN}"])
def test_a_refused_installation_token_says_the_app_lost_access(tmp_path, monkeypatch, token_ref):
    """An installation token GitHub refuses gets the App-access hint; a stored
    secret keeps the stock token hint."""
    stock = "authentication failed — check the token_ref value has repo read access"
    clone = AsyncMock(
        side_effect=GitSourceError(
            400,
            "deploy.git_clone_failed",
            "git clone failed: remote: Repository not found.",
            hint=stock,
        )
    )
    mgr = _secret_manager({"demo": {}, "_shared": {"GITHUB_TOKEN": "tok-value"}})
    client = _gh_client(_queries(), tmp_path, {"owner/repo": "ghs-x"}, mgr)
    resp = _post(client, monkeypatch, clone, raw=LEGACY, token_ref=token_ref)
    assert resp.status_code == 400, resp.text
    body = resp.json()
    assert body["code"] == "deploy.git_clone_failed"
    if token_ref == "${github.installation}":
        assert body["hint"].startswith("GitHub refused the installation token")
        assert "ghs-x" not in body["hint"]
    else:
        assert body["hint"] == stock


def test_github_ref_variants_are_not_the_literal(tmp_path, monkeypatch):
    """Only the exact literal is grammar: ``${github.other}`` is a bad ref."""
    q = _queries()
    clone = _fake_clone()
    for bad in ("${github.other}", "${GITHUB.installation}", "${github.installation} "):
        resp = _post(
            _gh_client(q, tmp_path, {"owner/repo": "ghs-x"}), monkeypatch, clone, token_ref=bad
        )
        assert resp.status_code == 422, bad
        assert resp.json()["code"] == "deploy.git_token_ref_invalid", bad
    clone.assert_not_awaited()


def test_secret_refs_are_untouched_by_a_wired_link_manager(tmp_path, monkeypatch):
    """The no-cloud path is byte-identical for ``${secrets.*}``: a wired link
    manager is never consulted and the secret-store resolution is the same."""
    q = _queries()
    mgr = _secret_manager({"demo": {}, "_shared": {"GITHUB_TOKEN": "tok-value"}})
    clone = _fake_clone()
    client = _gh_client(q, tmp_path, {"owner/repo": "ghs-must-not-be-used"}, mgr)
    resp = _post(client, monkeypatch, clone, token_ref="${secrets.shared.GITHUB_TOKEN}")
    assert resp.status_code == 201, resp.text
    assert clone.await_args.kwargs["token"] == "tok-value"
    client.app.state.link_manager.github_token_for_repo.assert_not_called()


# --- generated-file writes never follow a symlink (H1) ------------------------


def _fake_clone_with_link(link_name: str, target: Path) -> AsyncMock:
    """A clone materializing a Node context plus *link_name* -> *target*.

    A real ``git clone`` checks committed symlinks out verbatim, which is how a
    submitter gets an attacker-chosen destination under a name the daemon
    generates into.
    """

    async def _run(repo_url, *, dest_dir, ref=None, subdir=None, **_kw) -> GitSourceInfo:
        ctx = Path(dest_dir)
        ctx.mkdir(parents=True, exist_ok=True)
        (ctx / "package.json").write_text(
            json.dumps({"name": "demo", "scripts": {"start": "node index.js"}})
        )
        (ctx / "index.js").write_text("console.log('hi')")
        (ctx / link_name).symlink_to(target)
        return GitSourceInfo(commit_sha="a" * 40, resolved_ref=ref or "main", context_dir=ctx)

    return AsyncMock(side_effect=_run)


def test_git_dockerfile_with_a_cache_mount_is_422(tmp_path, monkeypatch):
    """F41: a git deploy reaches the same admission scan as a ZIP deploy."""

    async def _run(repo_url, *, dest_dir, ref=None, **_kw) -> GitSourceInfo:
        ctx = Path(dest_dir)
        ctx.mkdir(parents=True, exist_ok=True)
        (ctx / "Dockerfile").write_text(
            "FROM python:3.12\nRUN --mount=type=cache,target=/root/.cache/pip true\n"
        )
        return GitSourceInfo(commit_sha="a" * 40, resolved_ref=ref or "main", context_dir=ctx)

    q = _queries()
    resp = _post(_client(q, tmp_path), monkeypatch, AsyncMock(side_effect=_run))
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == "deploy.cache_mount_forbidden"
    q.reserve_service_for_token.assert_not_awaited()


def test_symlinked_generated_dockerfile_refused(tmp_path, monkeypatch):
    """A cloned ``Dockerfile.nerdit`` symlink never becomes an arbitrary write."""
    victim = tmp_path / "secrets.key"
    victim.write_bytes(b"master-key-sentinel")
    q = _queries()
    resp = _post(
        _client(q, tmp_path), monkeypatch, _fake_clone_with_link("Dockerfile.nerdit", victim)
    )
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert body["code"] == "deploy.unsafe_generated_file"
    assert "Dockerfile.nerdit" in body["message"]
    assert victim.read_bytes() == b"master-key-sentinel"
    q.reserve_service_for_token.assert_not_called()


def test_dangling_dockerignore_symlink_creates_nothing(tmp_path, monkeypatch):
    """A dangling ``.dockerignore`` symlink is a file-CREATION primitive: refuse
    it rather than read it as absent and write through it."""
    victim = tmp_path / "absent.key"
    q = _queries()
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone_with_link(".dockerignore", victim))
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == "deploy.unsafe_generated_file"
    assert not victim.exists()
    q.reserve_service_for_token.assert_not_called()


def test_dry_run_does_not_write_through_a_symlink(tmp_path, monkeypatch):
    """The ``?dry_run`` contract is zero writes — the generated files included."""
    victim = tmp_path / "secrets.key"
    victim.write_bytes(b"master-key-sentinel")
    q = _queries()
    monkeypatch.setattr(
        pipeline, "clone_source", _fake_clone_with_link("Dockerfile.nerdit", victim)
    )
    resp = _client(q, tmp_path).post(
        "/deploy/git",
        params={"dry_run": "true"},
        json={"repo_url": REPO, "name": "demo"},
        headers=_auth(SUB_RAW),
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["dry_run"] is True
    assert victim.read_bytes() == b"master-key-sentinel"


def test_dry_run_materializes_no_generated_files(tmp_path, monkeypatch):
    """The same contract without an attacker: the clone is removed carrying
    neither generated file, and the plan body is unchanged."""
    seen: dict[str, list[str]] = {}
    real_rmtree = pipeline.shutil.rmtree

    def _spy(path, **kwargs):
        seen.setdefault("entries", sorted(p.name for p in Path(path).rglob("*")))
        return real_rmtree(path, **kwargs)

    monkeypatch.setattr(pipeline.shutil, "rmtree", _spy)
    monkeypatch.setattr(pipeline, "clone_source", _fake_clone())
    resp = _client(_queries(), tmp_path).post(
        "/deploy/git",
        params={"dry_run": "true"},
        json={"repo_url": REPO, "name": "demo"},
        headers=_auth(SUB_RAW),
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["buildpack"] == "node"
    assert seen["entries"] == ["index.js", "package.json"]


def test_symlinked_project_toml_refused_and_leaks_nothing(tmp_path, monkeypatch):
    """The READ side of the same class: ``_read_project_toml`` used ``is_file()``
    + ``read_text()``, both of which follow a committed symlink, and then
    rendered the decode failure verbatim into a ``422 deploy.invalid_ai``
    message — one byte of the target plus its offset, handed to a submitter."""
    victim = tmp_path / "secrets.key"
    victim.write_bytes(bytes([0x00, 0x01, 0xB8, 0x7F]))  # not UTF-8
    q = _queries()
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone_with_link("nerdit.toml", victim))
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert body["code"] == "deploy.unsafe_source_file"
    assert "nerdit.toml" in body["message"]
    # No byte of the target, and no offset into it.
    assert "0xb8" not in resp.text.lower()
    assert "position" not in resp.text.lower()
    q.reserve_service_for_token.assert_not_called()


def test_generated_files_land_on_the_real_deploy(tmp_path, monkeypatch):
    """The non-regression half: a real deploy still writes both generated files."""
    q = _queries()
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone())
    assert resp.status_code == 201, resp.text
    cfg = json.loads(q.reserve_service_for_token.call_args.args[0].config)
    ctx = Path(cfg["build_context_dir"])
    assert (ctx / "Dockerfile.nerdit").is_file()
    assert "Dockerfile.nerdit" in (ctx / ".dockerignore").read_text()


# --- P39: a name claimed by setting its secrets first -------------------------


def _claim(token_id: str | None) -> SecretClaim:
    return SecretClaim(service_name="demo", token_id=token_id)


def test_fresh_git_deploy_by_the_claimant_consumes_the_claim(tmp_path, monkeypatch):
    q = _queries()
    q.get_secret_claim = AsyncMock(return_value=_claim("tok-sub"))
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone())
    assert resp.status_code == 201, resp.text
    assert q.reserve_service_for_token.call_args.args[0].submitted_by_token == "tok-sub"
    assert q.reserve_service_for_token.call_args.kwargs == {"admin": False}


def test_fresh_git_deploy_over_a_foreign_claim_409_before_clone(tmp_path, monkeypatch):
    q = _queries()
    q.get_secret_claim = AsyncMock(return_value=_claim("tok-other"))
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone)
    assert resp.status_code == 409, resp.text
    assert resp.json()["code"] == "service.name_claimed"
    assert "tok-other" not in resp.text
    clone.assert_not_awaited()
    q.reserve_service_for_token.assert_not_called()


def test_admin_git_deploys_over_a_foreign_claim(tmp_path, monkeypatch):
    q = _queries()
    q.get_secret_claim = AsyncMock(return_value=_claim("tok-other"))
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone(), raw=LEGACY)
    assert resp.status_code == 201, resp.text
    assert q.reserve_service_for_token.call_args.kwargs == {"admin": True}


def test_git_claim_raced_into_the_transaction_maps_to_409(tmp_path, monkeypatch):
    q = _queries()
    q.reserve_service_for_token = AsyncMock(side_effect=ServiceNameClaimed("demo"))
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone())
    assert resp.status_code == 409
    assert resp.json()["code"] == "service.name_claimed"


def test_r3_fresh_deploy_unscoped_token_ref_resolves_on_a_claimed_name(tmp_path, monkeypatch):
    """D-P39-4: the claim proves the per-service scope is the caller's, so a
    private repo's first deploy no longer needs the shared scope."""
    q = _queries()
    q.get_secret_claim = AsyncMock(return_value=_claim("tok-sub"))
    mgr = _secret_manager({"demo": {"GH": "svc-value"}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr), monkeypatch, clone, token_ref="${secrets.GH}"
    )
    assert resp.status_code == 201, resp.text
    assert clone.await_args.kwargs["token"] == "svc-value"
    assert "svc-value" not in resp.text


def test_r3_fresh_deploy_token_ref_on_a_foreign_claim_403_never_reads_the_scope(
    tmp_path, monkeypatch
):
    """A foreign claim is refused (409) before the ref could touch the file."""
    q = _queries()
    q.get_secret_claim = AsyncMock(return_value=_claim("tok-other"))
    mgr = _secret_manager({"demo": {"GH": "svc-value"}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr), monkeypatch, clone, token_ref="${secrets.GH}"
    )
    assert resp.status_code == 409
    mgr.load.assert_not_called()
    clone.assert_not_awaited()


def test_r3_fresh_deploy_unscoped_token_ref_hint_names_the_claim_path(tmp_path, monkeypatch):
    q = _queries()  # fresh, unclaimed
    mgr = _secret_manager({"demo": {"GH": "svc-value"}})
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr),
        monkeypatch,
        _fake_clone(),
        token_ref="${secrets.GH}",
    )
    assert resp.status_code == 403
    assert resp.json()["code"] == "deploy.git_token_scope"
    assert resp.json()["hint"] == (
        "Set it first with `nerdit secrets set demo GH=...` — that reserves the name "
        "for your token — or use `${secrets.shared.GH}`."
    )
    mgr.load.assert_not_called()


# --- P40c: the project scope under the service scope (the include_project gate) --

PRJ_ID = "prj_" + "a" * 16
PRJ_FILE = f"_project-{PRJ_ID}"


def _project(owner: str | None) -> Project:
    return Project(id=PRJ_ID, name="demo", submitted_by_token=owner)


async def _stamping_reserve(job, **kw):
    """Mirror what `Queries._stamp_project` (workloads.py) sets on the Job inside
    `reserve_service_for_token`. This pins the route's pass-through only; the real-DB
    stamping proof is tests/test_service_queries.py (create_job / reserve stamping)."""
    job.project_id = PRJ_ID
    job.project = job.service_name
    job.environment = "production"
    job.service = "web"
    return job


def test_fresh_git_deploy_carries_the_project_id(tmp_path, monkeypatch):
    """What reserve stamps on the Job reaches the 201 body (view pass-through)."""
    q = _queries()
    q.reserve_service_for_token = AsyncMock(side_effect=_stamping_reserve)
    resp = _post(_client(q, tmp_path), monkeypatch, _fake_clone())
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["project_id"] == PRJ_ID
    assert body["project"] == "demo"
    assert body["service"] == "web"


def test_fresh_deploy_token_ref_resolves_from_the_callers_project_scope(tmp_path, monkeypatch):
    """The owner's project file backs a fresh label; a leftover service file stays unread."""
    q = _queries()
    q.get_project_by_name = AsyncMock(return_value=_project("tok-sub"))
    mgr = _secret_manager({PRJ_FILE: {"GH": "prj-value"}, "demo": {"GH": "leftover"}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr), monkeypatch, clone, token_ref="${secrets.GH}"
    )
    assert resp.status_code == 201, resp.text
    assert clone.await_args.kwargs["token"] == "prj-value"
    assert [c.args[0] for c in mgr.load.call_args_list] == [PRJ_FILE]
    assert "prj-value" not in resp.text


def test_fresh_deploy_inside_a_foreign_project_is_409_before_any_scope_read(tmp_path, monkeypatch):
    q = _queries()
    q.get_project_by_name = AsyncMock(return_value=_project("tok-other"))
    mgr = _secret_manager({PRJ_FILE: {"GH": "a-secret"}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr), monkeypatch, clone, token_ref="${secrets.GH}"
    )
    assert resp.status_code == 409
    assert resp.json()["code"] == "project.owned"
    mgr.load.assert_not_called()
    clone.assert_not_awaited()


@pytest.mark.parametrize("owner", ["tok-other", None], ids=["foreign", "null-owner"])
def test_the_include_project_gate_holds_without_the_pre_ingress_fast_path(
    tmp_path, monkeypatch, owner
):
    """B on a fresh label inside A's project, `${secrets.GH}` in A's project file.

    `reject_foreign_claim` is "an optimization only" and answers first while
    label == project (phase 1); it is stubbed out here so the gate inside
    `_resolve_token_ref` is proven on its own -- the boundary P40d's composed
    labels will lean on. A NULL-owner project is admin-only.
    """
    monkeypatch.setattr(deploy_mod, "reject_foreign_claim", AsyncMock())
    q = _queries()
    q.get_project_by_name = AsyncMock(return_value=_project(owner))
    mgr = _secret_manager({PRJ_FILE: {"GH": "a-secret"}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr), monkeypatch, clone, token_ref="${secrets.GH}"
    )
    assert resp.status_code == 403, resp.text
    assert resp.json()["code"] == "deploy.git_token_scope"
    assert "a-secret" not in resp.text
    mgr.load.assert_not_called()
    clone.assert_not_awaited()


def test_a_shared_ref_inside_a_foreign_project_never_reads_the_project_override(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(deploy_mod, "reject_foreign_claim", AsyncMock())
    q = _queries()
    q.get_project_by_name = AsyncMock(return_value=_project("tok-other"))
    mgr = _secret_manager({PRJ_FILE: {"GH": "a-secret"}, "_shared": {"GH": "sh-value"}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr),
        monkeypatch,
        clone,
        token_ref="${secrets.shared.GH}",
    )
    assert resp.status_code == 201, resp.text
    assert clone.await_args.kwargs["token"] == "sh-value"
    assert [c.args[0] for c in mgr.load.call_args_list] == ["_shared"]


def test_admin_reads_a_null_owner_project_scope(tmp_path, monkeypatch):
    q = _queries()
    q.get_project_by_name = AsyncMock(return_value=_project(None))
    mgr = _secret_manager({PRJ_FILE: {"GH": "prj-value"}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr),
        monkeypatch,
        clone,
        raw=LEGACY,
        token_ref="${secrets.GH}",
    )
    assert resp.status_code == 201, resp.text
    assert clone.await_args.kwargs["token"] == "prj-value"


def test_owned_redeploy_merges_the_rows_project_under_the_service_scope(tmp_path, monkeypatch):
    """Row project by id (never by name); the service scope wins a shared key (D-P40-9)."""
    row = _existing().model_copy(update={"project_id": PRJ_ID})
    q = _queries(row)
    q.get_project = AsyncMock(return_value=_project("tok-sub"))
    mgr = _secret_manager({PRJ_FILE: {"GH": "prj", "ONLY_PRJ": "p"}, "demo": {"GH": "svc"}})
    clone = _fake_clone()
    client = _client(q, tmp_path, secret_manager=mgr)
    resp = _post(client, monkeypatch, clone, token_ref="${secrets.GH}")
    assert resp.status_code == 201, resp.text
    assert clone.await_args.kwargs["token"] == "svc"
    resp = _post(client, monkeypatch, clone, token_ref="${secrets.ONLY_PRJ}")
    assert resp.status_code == 201, resp.text
    assert clone.await_args.kwargs["token"] == "p"
    q.get_project.assert_awaited_with(PRJ_ID)
    q.get_project_by_name.assert_not_awaited()


def test_owned_redeploy_of_a_row_in_a_foreign_project_skips_the_project_scope(
    tmp_path, monkeypatch
):
    """Row ownership proves the service scope only; the project scope is judged on its own."""
    row = _existing().model_copy(update={"project_id": PRJ_ID})
    q = _queries(row)
    q.get_project = AsyncMock(return_value=_project("tok-other"))
    mgr = _secret_manager({PRJ_FILE: {"GH": "a-secret"}, "demo": {}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr), monkeypatch, clone, token_ref="${secrets.GH}"
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "deploy.git_token_unresolved"
    assert [c.args[0] for c in mgr.load.call_args_list] == ["demo"]
    clone.assert_not_awaited()


def test_vars_token_ref_is_stored_and_audited_as_the_secrets_form(tmp_path, monkeypatch):
    q = _queries(_existing())
    mgr = _secret_manager({"demo": {"GH": "svc-value"}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, with_audit=True, secret_manager=mgr),
        monkeypatch,
        clone,
        token_ref="${vars.GH}",
    )
    assert resp.status_code == 201, resp.text
    assert clone.await_args.kwargs["token"] == "svc-value"
    cfg = json.loads(q.update_service_config_guarded.call_args.args[1])
    assert cfg["source"]["token_ref"] == "${secrets.GH}"
    assert "${vars." not in json.dumps([c.kwargs for c in q.insert_audit_log.await_args_list])


def test_vars_shared_token_ref_resolves_the_shared_scope(tmp_path, monkeypatch):
    q = _queries()
    mgr = _secret_manager({"_shared": {"GH": "sh-value"}})
    clone = _fake_clone()
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr),
        monkeypatch,
        clone,
        token_ref="${vars.shared.GH}",
    )
    assert resp.status_code == 201, resp.text
    assert clone.await_args.kwargs["token"] == "sh-value"


# --- deploy_into_project_v1: `project` + `service` join an existing project ------


def _fake_clone_with_toml(toml: str) -> AsyncMock:
    """`_fake_clone` plus a root `nerdit.toml`, to prove the repo's own [deploy] is read."""
    inner = _fake_clone()

    async def _run(repo_url, **kw) -> GitSourceInfo:
        info = await inner(repo_url, **kw)
        (info.context_dir / "nerdit.toml").write_text(toml)
        return info

    return AsyncMock(side_effect=_run)


def _join(q: AsyncMock, tmp_path, monkeypatch, clone: AsyncMock | None = None, **body):
    """POST a join body (no `name` unless given) against a project row named `demo`."""
    payload = {"name": None, "project": "demo", "service": "api"}
    payload.update(body)
    return _post(_client(q, tmp_path), monkeypatch, clone or _fake_clone(), **payload)


def test_join_creates_the_seat_with_the_repos_own_deploy_table(tmp_path, monkeypatch):
    q = _queries()
    q.get_project_by_name = AsyncMock(return_value=_project("tok-sub"))
    clone = _fake_clone_with_toml("[deploy]\nport = 4321\n")
    resp = _join(q, tmp_path, monkeypatch, clone)
    assert resp.status_code == 201, resp.text
    job = q.reserve_service_for_token.call_args.args[0]
    assert (job.service_name, job.project_id, job.environment, job.service) == (
        "api--demo",
        PRJ_ID,
        "production",
        "api",
    )
    assert json.loads(job.config)["port"] == 4321  # the repo's [deploy] stands (no table)
    body = resp.json()
    assert body["name"] == "api--demo"
    assert (body["project_id"], body["project"], body["service"]) == (PRJ_ID, "demo", "api")


def test_join_accepts_name_equal_to_the_composed_label(tmp_path, monkeypatch):
    q = _queries()
    q.get_project_by_name = AsyncMock(return_value=_project("tok-sub"))
    resp = _join(q, tmp_path, monkeypatch, name="api--demo")
    assert resp.status_code == 201, resp.text


def test_join_name_mismatch_is_422(tmp_path, monkeypatch):
    q = _queries()
    q.get_project_by_name = AsyncMock(return_value=_project("tok-sub"))
    clone = _fake_clone()
    resp = _join(q, tmp_path, monkeypatch, clone, name="demo")
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == "deploy.name_conflicts_with_project"
    clone.assert_not_awaited()


def test_join_onto_a_held_label_is_409_name_taken(tmp_path, monkeypatch):
    """`web` of a project whose `(production, web)` row exists: the label is taken."""
    q = _queries(_existing())  # the row `demo` IS (demo, production, web)
    q.get_project_by_name = AsyncMock(return_value=_project("tok-sub"))
    clone = _fake_clone()
    resp = _join(q, tmp_path, monkeypatch, clone, service="web")
    assert resp.status_code == 409, resp.text
    assert resp.json()["code"] == "service.name_taken"
    assert "nerdit services redeploy demo" in resp.json()["hint"]
    clone.assert_not_awaited()


def test_join_whose_seat_appears_during_the_clone_is_409_not_a_redeploy(tmp_path, monkeypatch):
    """Two joins under distinct idempotency keys: the loser must not overwrite the winner."""
    q = _queries()
    q.get_project_by_name = AsyncMock(return_value=_project("tok-sub"))
    winner = _existing().model_copy(
        update={
            "service_name": "api--demo",
            "name": "api--demo",
            "project_id": PRJ_ID,
            "environment": "production",
            "service": "api",
        }
    )
    q.get_service_by_name = AsyncMock(side_effect=[None, winner, winner])
    resp = _join(q, tmp_path, monkeypatch)
    assert resp.status_code == 409, resp.text
    assert resp.json()["code"] == "service.name_taken"
    q.update_service_config_guarded.assert_not_awaited()  # no redeploy of the winner


def test_join_unknown_project_is_404(tmp_path, monkeypatch):
    q = _queries()
    clone = _fake_clone()
    resp = _join(q, tmp_path, monkeypatch, clone)
    assert resp.status_code == 404, resp.text
    assert resp.json()["code"] == "project.not_found"
    clone.assert_not_awaited()


def test_join_absent_project_id_is_404_project_not_found(tmp_path, monkeypatch):
    """An absent `prj_` id carries the same machine code as an absent name."""
    q = _queries()
    q.get_project = AsyncMock(return_value=None)
    clone = _fake_clone()
    resp = _join(q, tmp_path, monkeypatch, clone, project="prj_" + "b" * 16)
    assert resp.status_code == 404, resp.text
    assert resp.json()["code"] == "project.not_found"
    clone.assert_not_awaited()


def test_join_foreign_project_is_409_owned(tmp_path, monkeypatch):
    q = _queries()
    q.get_project_by_name = AsyncMock(return_value=_project("tok-other"))
    clone = _fake_clone()
    resp = _join(q, tmp_path, monkeypatch, clone)
    assert resp.status_code == 409, resp.text
    assert resp.json()["code"] == "project.owned"
    clone.assert_not_awaited()


@pytest.mark.parametrize(
    "body",
    [
        {"name": None, "project": "demo"},
        {"name": "demo", "service": "api"},
        {"name": None},
    ],
    ids=["project-without-service", "service-without-project", "nothing"],
)
def test_half_a_seat_or_no_target_is_422(tmp_path, monkeypatch, body):
    q = _queries()
    clone = _fake_clone()
    resp = _post(_client(q, tmp_path), monkeypatch, clone, **body)
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == "validation_error"
    clone.assert_not_awaited()


def test_join_service_grammar_is_the_projects(tmp_path, monkeypatch):
    q = _queries()
    q.get_project_by_name = AsyncMock(return_value=_project("tok-sub"))
    resp = _join(q, tmp_path, monkeypatch, service="a--b")
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == "project.invalid_service"


def test_join_by_prj_id_is_judged_by_the_projects_owner(tmp_path, monkeypatch):
    """The `prj_` form resolves the row first; ownership is judged on it, not skipped."""
    q = _queries()
    q.get_project = AsyncMock(return_value=_project("tok-other"))
    clone = _fake_clone()
    resp = _join(q, tmp_path, monkeypatch, clone, project=PRJ_ID)
    assert resp.status_code == 409, resp.text
    assert resp.json()["code"] == "project.owned"
    q.get_project.assert_awaited_once_with(PRJ_ID)
    clone.assert_not_awaited()


# --- app env secret references (Hexagone point 1) ----------------------------


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(
    ("value", "needle"),
    [("Bearer ${secrets.shared.K}", "whole value"), ("${github.installation}", "token_ref")],
)
def test_env_malformed_ref_is_deploy_invalid(tmp_path, monkeypatch, dry_run, value, needle):
    q = _queries()
    monkeypatch.setattr(pipeline, "clone_source", _fake_clone())
    resp = _client(q, tmp_path).post(
        "/deploy/git",
        params={"dry_run": str(dry_run).lower()},
        json={"repo_url": REPO, "name": "demo", "env": {"AUTH": value}},
        headers=_auth(SUB_RAW),
    )
    assert resp.status_code == 422, resp.text
    err = resp.json()
    assert err["code"] == "deploy.invalid"
    assert "env AUTH" in err["message"] and needle in err["message"]
    q.reserve_service_for_token.assert_not_called()


@pytest.mark.parametrize("dry_run", [False, True])
def test_env_unset_shared_ref_is_unresolved(tmp_path, monkeypatch, dry_run):
    q = _queries()
    mgr = _secret_manager({"_shared": {}})
    monkeypatch.setattr(pipeline, "clone_source", _fake_clone())
    resp = _client(q, tmp_path, secret_manager=mgr).post(
        "/deploy/git",
        params={"dry_run": str(dry_run).lower()},
        json={
            "repo_url": REPO,
            "name": "demo",
            "env": {"OPENAI_API_KEY": "${secrets.shared.OPENAI_API_KEY}"},
        },
        headers=_auth(SUB_RAW),
    )
    assert resp.status_code == 422, resp.text
    err = resp.json()
    assert err["code"] == "deploy.env_ref_unresolved"
    assert "OPENAI_API_KEY" in err["message"]
    assert "nerdit secrets set --shared OPENAI_API_KEY" in err["hint"]
    q.reserve_service_for_token.assert_not_called()


def test_env_fresh_deploy_never_probes_unowned_service_scope(tmp_path, monkeypatch):
    """A leftover service-scope file of a reused name is no key-existence oracle."""
    q = _queries()
    mgr = _secret_manager({"demo": {"K": "leftover"}})
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr),
        monkeypatch,
        _fake_clone(),
        env={"A": "${secrets.K}"},
    )
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == "deploy.env_ref_unresolved"
    assert "nerdit secrets set demo K=" in resp.json()["hint"]
    assert "demo" not in [c.args[0] for c in mgr.list_keys.call_args_list]


def test_env_shared_ref_deploys_with_reference_stored(tmp_path, monkeypatch):
    q = _queries()
    mgr = _secret_manager({"_shared": {"OPENAI_API_KEY": "sk-value"}})
    resp = _post(
        _client(q, tmp_path, with_audit=True, secret_manager=mgr),
        monkeypatch,
        _fake_clone(),
        env={"OPENAI_API_KEY": "${vars.shared.OPENAI_API_KEY}"},
    )
    assert resp.status_code == 201, resp.text
    cfg = json.loads(q.reserve_service_for_token.call_args.args[0].config)
    assert cfg["env"]["OPENAI_API_KEY"] == "${vars.shared.OPENAI_API_KEY}"
    assert "sk-value" not in resp.text
    calls = _shared_referenced(q)
    assert json.loads(calls[0]["params_redacted"])["keys"] == ["OPENAI_API_KEY"]


@pytest.mark.parametrize("dry_run", [False, True])
def test_env_daemon_reserved_shared_ref_is_refused(tmp_path, monkeypatch, dry_run):
    """F48: an env ref to a gateway provider key is refused before the plan and the row."""
    q = _queries()
    q.list_ai_routes = AsyncMock(
        return_value=[SimpleNamespace(api_key_ref="${secrets.shared.OPENAI_API_KEY}")]
    )
    mgr = _secret_manager({"_shared": {"OPENAI_API_KEY": "sk-value"}})
    monkeypatch.setattr(pipeline, "clone_source", _fake_clone())
    resp = _client(q, tmp_path, with_audit=True, secret_manager=mgr).post(
        "/deploy/git",
        params={"dry_run": str(dry_run).lower()},
        json={
            "repo_url": REPO,
            "name": "demo",
            "env": {"OPENAI_API_KEY": "${vars.shared.OPENAI_API_KEY}"},
        },
        headers=_auth(SUB_RAW),
    )
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == "secret.reserved_for_daemon"
    assert "sk-value" not in resp.text
    q.reserve_service_for_token.assert_not_called()
    assert _shared_referenced(q) == []


@pytest.mark.parametrize("dry_run", [False, True])
def test_env_carried_forward_unset_ref_is_unresolved(tmp_path, monkeypatch, dry_run):
    """A redeploy that keeps the old env still checks its references exist."""
    q = _queries(_existing({"env": {"OLD": "${secrets.GONE}", "ODD": "a ${secrets.X} b"}}))
    monkeypatch.setattr(pipeline, "clone_source", _fake_clone())
    resp = _client(q, tmp_path, secret_manager=_secret_manager({"demo": {}})).post(
        "/deploy/git",
        params={"dry_run": str(dry_run).lower()},
        json={"repo_url": REPO, "name": "demo", "env": {"NEW": "x"}},
        headers=_auth(SUB_RAW),
    )
    assert resp.status_code == 422, resp.text
    assert resp.json()["code"] == "deploy.env_ref_unresolved"
    assert "env OLD" in resp.json()["message"]
    assert "nerdit secrets set demo GONE=" in resp.json()["hint"]


def test_env_carried_forward_ref_dropped_by_null_deploys(tmp_path, monkeypatch):
    q = _queries(_existing({"env": {"OLD": "${secrets.GONE}"}}))
    resp = _post(
        _client(q, tmp_path, secret_manager=_secret_manager({"demo": {}})),
        monkeypatch,
        _fake_clone(),
        env={"OLD": None},
    )
    assert resp.status_code in (200, 201), resp.text


def test_env_ref_shadowed_by_scoped_variable_is_not_required(tmp_path, monkeypatch):
    """A scoped variable named like the env key wins at launch: its ref never resolves."""
    q = _queries(_existing({"env": {}}))
    mgr = _secret_manager({"demo": {"API_TOKEN": "scoped"}, "_shared": {}})
    resp = _post(
        _client(q, tmp_path, secret_manager=mgr),
        monkeypatch,
        _fake_clone(),
        env={"API_TOKEN": "${secrets.shared.MISSING}"},
    )
    assert resp.status_code in (200, 201), resp.text

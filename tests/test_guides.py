"""Agent guides: the shipped files, the drift guard (D-GUI-5), the routes and the MCP pair."""

from __future__ import annotations

import json
import re
import tomllib
from importlib.resources import files
from pathlib import Path

import pytest

from nerdit.config.project import (
    DeployConfig,
    LimitsConfig,
    ProjectConfig,
    parse_ai_bindings,
    parse_db_bindings,
    parse_hooks,
    parse_project_declaration,
    parse_schedules,
)
from nerdit.daemon.remediation import RemediationCode
from nerdit.daemon.routes.guides import router as guides_router
from nerdit.mcp.guides import TOPICS, load_guides
from tests.test_apply_route import A_RAW, RO_RAW, SCOPED_RAW, _auth
from tests.test_apply_route import env as env  # noqa: F401

GOLDEN = json.loads((Path(__file__).parent / "data" / "mcp_tools_golden.json").read_text())
_TOML_BLOCK = re.compile(r"```toml\n(.*?)```", re.S)
_BACKTICKED = re.compile(r"`([a-z][a-z0-9_]*)(\(?)")
# A bare backticked word with one of these prefixes reads as a tool name.
_TOOL_VERBS = (
    "list_", "get_", "set_", "add_", "remove_", "deploy", "run_", "create_", "wait_",
    "diagnose_", "share_", "unshare_", "write_", "apply_", "resolve_", "restart_", "serve",
    "read_", "dump_", "service_", "stop_", "delete_", "redeploy_", "project_",
)  # fmt: skip
_NOT_TOOLS = {code.value for code in RemediationCode} | {"service_name"}


def _texts() -> dict[str, str]:
    return {topic: guide.markdown for topic, guide in load_guides().items()}


def test_every_topic_ships_and_reads_through_importlib_resources():
    root = files("nerdit.mcp.guides")
    shipped = sorted(p.name for p in root.iterdir() if p.name.endswith(".md"))
    assert shipped == sorted(f"{t}.md" for t in TOPICS)
    assert list(load_guides()) == list(TOPICS)
    assert load_guides() is load_guides()  # read once


@pytest.mark.parametrize("topic", TOPICS)
def test_guide_shape_and_size(topic):
    guide = load_guides()[topic]
    lines = guide.markdown.splitlines()
    assert lines[0].startswith("# ") and guide.title == lines[0][2:]
    assert lines[1] == "" and lines[2] and lines[3] == ""  # the one-line summary paragraph
    assert guide.summary.endswith(".") and guide.summary.count(". ") == 0
    assert len(guide.markdown.encode()) <= 6 * 1024  # D-GUI-6
    assert guide.markdown.isascii(), "keep the guides plain ASCII"


def _validate_toml(data: dict) -> None:
    """Validate each section of one block with the parser the daemon runs on it."""
    if {"project", "services"} & set(data):
        parse_project_declaration(data)
        return
    allowed = {"deploy", "ai", "db", "hooks", "schedules", "limits"}
    assert set(data) <= allowed, f"invented sections: {set(data) - allowed}"
    if "deploy" in data:
        unknown = set(data["deploy"]) - set(DeployConfig.model_fields)
        assert not unknown, f"unknown [deploy] keys: {unknown}"
        DeployConfig(**data["deploy"])
    if "ai" in data:
        ProjectConfig(ai=parse_ai_bindings(data["ai"]))
    if "db" in data:
        ProjectConfig(db=parse_db_bindings(data["db"]))
    if "hooks" in data:
        parse_hooks(data["hooks"])
    if "schedules" in data:
        parse_schedules(data["schedules"])
    if "limits" in data:
        LimitsConfig(**data["limits"])


def test_every_toml_block_parses_with_the_real_parsers():
    blocks = [(t, b) for t, text in _texts().items() for b in _TOML_BLOCK.findall(text)]
    assert len(blocks) >= 10
    for topic, block in blocks:
        try:
            _validate_toml(tomllib.loads(block))
        except Exception as exc:
            pytest.fail(f"{topic}: a toml block does not validate: {exc}\n{block}")


def test_the_drift_guard_catches_an_invented_key():
    with pytest.raises(AssertionError):
        _validate_toml({"agent": {"loop": True}})
    with pytest.raises(AssertionError):
        _validate_toml({"deploy": {"name": "x", "replicas": 2}})
    with pytest.raises(ValueError):
        _validate_toml({"ai": {"default": {"provider": "gateway", "model": "x", "api_key": "k"}}})


def test_every_cited_tool_exists_in_the_golden():
    cited: dict[str, set[str]] = {}
    for topic, text in _texts().items():
        for name, call in _BACKTICKED.findall(text):
            if call or (name.startswith(_TOOL_VERBS) and name not in _NOT_TOOLS):
                cited.setdefault(name, set()).add(topic)
    assert {"get_guide", "deploy_app", "add_schedule", "set_ai_route"} <= set(cited)
    missing = {name: sorted(topics) for name, topics in cited.items() if name not in GOLDEN}
    assert not missing, f"guides cite tools the daemon does not have: {missing}"


def test_ai_job_carries_the_pattern():
    text = load_guides()["ai-job"].markdown
    for needle in (
        "NERDIT_SCHEDULE_TOKEN",
        "compare_digest",
        "status_code=202",
        "budget_exceeded",
        "run_id TEXT PRIMARY KEY",
        "scheduled-ai-job",
        "terms allow",
    ):
        assert needle in text


# --- REST --------------------------------------------------------------------


@pytest.fixture
async def rig(env):  # noqa: F811
    env.app.include_router(guides_router)
    return env


async def test_any_role_lists_and_reads_the_guides_without_an_audit_row(rig):
    for raw in (A_RAW, RO_RAW, SCOPED_RAW):
        listed = await rig.client.get("/guides", headers=_auth(raw))
        assert listed.status_code == 200, listed.text
        body = listed.json()
        assert [g["topic"] for g in body["guides"]] == list(TOPICS)
        assert body["daemon_version"] and all(g["title"] and g["summary"] for g in body["guides"])
        one = await rig.client.get("/guides/ai-job", headers=_auth(raw))
        assert one.status_code == 200
        assert one.json()["markdown"] == load_guides()["ai-job"].markdown
        assert set(one.json()) == {"topic", "title", "daemon_version", "markdown"}
    assert (await rig.client.get("/guides")).status_code == 401
    cursor = await rig.db.conn.execute("SELECT COUNT(*) FROM audit_log")
    assert (await cursor.fetchone())[0] == 0


@pytest.mark.parametrize("topic", ["nope", "..index", "INDEX", "index.md", "%2e%2e"])
async def test_unknown_topic_is_404_with_the_topic_list(rig, topic):
    resp = await rig.client.get(f"/guides/{topic}", headers=_auth(RO_RAW))
    assert resp.status_code == 404
    error = resp.json()
    assert error["code"] == "guide.not_found"
    assert all(t in error["hint"] for t in TOPICS)
    assert topic not in error["message"]


async def test_a_path_shaped_topic_never_reaches_a_guide(rig):
    for path in ("/guides/..%2Findex", "/guides/a/../index.md", "/guides/%2Fetc%2Fpasswd"):
        resp = await rig.client.get(path, headers=_auth(RO_RAW))
        assert resp.status_code == 404 and "markdown" not in resp.json()


# --- MCP ---------------------------------------------------------------------


def test_instructions_are_set_and_short():
    from nerdit.mcp import server

    built = server.build_server()
    assert built.instructions == server.INSTRUCTIONS
    assert len(server.INSTRUCTIONS) <= 800  # D-GUI-6
    assert "get_guide('index')" in server.INSTRUCTIONS
    assert "secret value" in server.INSTRUCTIONS


async def test_mcp_guide_tools_call_the_rest_routes():
    import httpx

    from nerdit.cli.client import NerditClient
    from nerdit.mcp.tools.system import _get_guide_impl, _list_guides_impl

    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.raw_path.decode())
        return httpx.Response(200, json={"ok": True})

    client = NerditClient("localhost", 9321, token="t", transport=httpx.MockTransport(handler))
    assert await _list_guides_impl(client) == {"ok": True}
    assert await _get_guide_impl(client, topic="ai-job") == {"ok": True}
    # A topic is not a service name: a path-shaped one stays one encoded segment.
    await _get_guide_impl(client, topic="../a/b")
    assert seen == ["/api/guides", "/api/guides/ai-job", "/api/guides/..%2Fa%2Fb"]


# --- CLI ---------------------------------------------------------------------


async def test_cli_lists_and_prints_a_guide_verbatim(monkeypatch, capsys):
    import httpx

    from nerdit.cli.client import NerditClient
    from nerdit.cli.commands.guides import _list_async, _show_async

    markdown = "# T\n\nRead it [bold]now[/bold].\n"
    bodies = {
        "/api/guides": {"guides": [{"topic": "index", "title": "T", "summary": "[x] s."}]},
        "/api/guides/index": {"topic": "index", "markdown": markdown},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=bodies[request.url.raw_path.decode()])

    client = NerditClient("localhost", 9321, token="t", transport=httpx.MockTransport(handler))
    monkeypatch.setattr("nerdit.cli.client.get_configured_client", lambda: client)
    await _list_async()
    assert "index" in capsys.readouterr().out
    await _show_async("index")
    assert capsys.readouterr().out == markdown

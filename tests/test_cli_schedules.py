"""`nerdit schedules`: wire shape of the five client calls and the CLI output."""

from __future__ import annotations

import json

import httpx
import pytest

from nerdit.cli.client import NerditClient
from nerdit.cli.commands.schedules import (
    _add_async,
    _list_async,
    _rm_async,
    _run_async,
    _runs_async,
)

ROW = {
    "name": "daily",
    "cron": "0 7 * * 1-5",
    "path": "/[bold]run",
    "timezone": "UTC",
    "timeout_s": 300,
    "next_run_at": "2026-11-11T07:00:00Z",
    "last_run": {"outcome": "ok", "trigger": "cron"},
}


def _wire(monkeypatch, body: dict) -> list[httpx.Request]:  # noqa: ANN001
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=body)

    client = NerditClient("localhost", 9321, token="t", transport=httpx.MockTransport(record))
    monkeypatch.setattr("nerdit.cli.client.get_configured_client", lambda: client)
    return seen


async def test_list_renders_rows_with_server_text_escaped(monkeypatch, capsys):
    seen = _wire(monkeypatch, {"service_name": "demo", "schedules": [ROW]})
    await _list_async("demo")
    assert (seen[0].method, seen[0].url.raw_path) == ("GET", b"/api/services/demo/schedules")
    out = capsys.readouterr().out
    assert "daily" in out and "/[bold]run" in out and "ok (cron)" in out


async def test_add_posts_only_the_given_fields_with_an_idempotency_key(monkeypatch, capsys):
    seen = _wire(monkeypatch, {"schedule": ROW, "created": True})
    await _add_async("demo", "daily", "0 7 * * 1-5", "/run", None, None)
    await _add_async("demo", "daily", "0 7 * * 1-5", "/run", "Europe/Paris", 60)
    (first, second) = seen
    assert first.method == "POST" and first.url.raw_path == b"/api/services/demo/schedules"
    assert json.loads(first.content) == {"name": "daily", "cron": "0 7 * * 1-5", "path": "/run"}
    assert json.loads(second.content)["timezone"] == "Europe/Paris"
    assert json.loads(second.content)["timeout_s"] == 60
    keys = {r.headers.get("idempotency-key") for r in seen}
    assert None not in keys and len(keys) == 2
    out = capsys.readouterr().out
    assert "Added schedule" in out and "2026-11-11T07:00:00Z" in out


async def test_rm_and_run_send_idempotency_keys(monkeypatch, capsys):
    seen = _wire(monkeypatch, {"removed": True, "run_id": "run-1", "outcome": "running"})
    await _rm_async("demo", "daily")
    await _run_async("demo", "daily")
    assert [(r.method, r.url.raw_path) for r in seen] == [
        ("DELETE", b"/api/services/demo/schedules/daily"),
        ("POST", b"/api/services/demo/schedules/daily/run"),
    ]
    assert all(r.headers.get("idempotency-key") for r in seen)
    out = capsys.readouterr().out
    assert "Removed schedule" in out and "run-1: running" in out


async def test_runs_passes_the_limit(monkeypatch, capsys):
    run = {
        "run_id": "r",
        "trigger": "manual",
        "started_at": "t",
        "outcome": "ok",
        "status_code": 200,
    }
    seen = _wire(monkeypatch, {"runs": [run]})
    await _runs_async("demo", "daily", 5)
    assert seen[0].url.raw_path == b"/api/services/demo/schedules/daily/runs?limit=5"
    assert "manual" in capsys.readouterr().out


@pytest.mark.parametrize("schedule", ["..", "a/b"])
async def test_schedule_name_cannot_escape_its_path_segment(monkeypatch, schedule):
    seen = _wire(monkeypatch, {"removed": False})
    await _rm_async("demo", schedule)
    path = seen[0].url.raw_path.decode()
    assert path.startswith("/api/services/demo/schedules/") and path.count("/") == 5

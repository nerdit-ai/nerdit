"""Browser hardening headers on daemon responses, and no Swagger UI (lot 18)."""

from __future__ import annotations

import importlib.resources
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.responses import Response

from nerdit.config.settings import DaemonSettings, NerditSettings, PostHogSettings
from nerdit.daemon.appfactory import SecurityHeadersMiddleware, build_app, dashboard_csp

HTML = {"accept": "text/html"}
EU = "https://eu.i.posthog.com"


@asynccontextmanager
async def _no_lifespan(_app):
    yield


async def _no_gpus() -> list:
    return []


@pytest.fixture
def dist(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Stub the built dashboard bundle that `files("nerdit.daemon")` resolves."""
    bundle = tmp_path / "web" / "dist"
    (bundle / "assets").mkdir(parents=True)
    (bundle / "index.html").write_text("<!doctype html><title>nerdit</title>")
    (bundle / "assets" / "app.js").write_text("console.log('nerdit');")
    real_files = importlib.resources.files
    monkeypatch.setattr(
        importlib.resources,
        "files",
        lambda pkg: tmp_path if pkg == "nerdit.daemon" else real_files(pkg),
    )
    return bundle


def _client(settings: NerditSettings) -> AsyncClient:
    app = build_app(settings, _no_lifespan)
    app.state.queries = SimpleNamespace(list_gpus=_no_gpus)
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1")


def _assert_dashboard_headers(headers) -> None:
    assert "frame-ancestors 'none'" in headers["content-security-policy"]
    assert headers["x-frame-options"] == "DENY"
    assert headers["x-content-type-options"] == "nosniff"
    # Not `no-referrer`: Firefox would then send `Origin: null` on the
    # dashboard's own writes, which the token-less Origin gate refuses.
    assert headers["referrer-policy"] == "same-origin"


async def test_dashboard_api_and_error_responses_carry_headers(dist: Path) -> None:
    settings = NerditSettings(daemon=DaemonSettings(auth_token="lot18-test-token"))
    async with _client(settings) as client:
        shell = await client.get("/", headers=HTML)
        asset = await client.get("/assets/app.js")
        assert shell.status_code == asset.status_code == 200
        _assert_dashboard_headers(shell.headers)
        _assert_dashboard_headers(asset.headers)

        missing = await client.get(
            "/nope.txt", headers={"authorization": "Bearer lot18-test-token"}
        )
        assert missing.status_code == 404
        _assert_dashboard_headers(missing.headers)

        # API responses (and auth denials) get nosniff/referrer policy, never a CSP.
        for response in (
            await client.get("/api/health"),
            await client.get("/api/services"),
        ):
            assert response.status_code in (200, 401)
            assert response.headers["x-content-type-options"] == "nosniff"
            assert response.headers["referrer-policy"] == "same-origin"
            assert "content-security-policy" not in response.headers
            assert "x-frame-options" not in response.headers


async def test_served_csp_carries_the_posthog_origin_when_analytics_are_on(dist: Path) -> None:
    posthog = PostHogSettings(enabled=True, project_key="phc_x", host=EU)
    async with _client(NerditSettings(posthog=posthog)) as client:
        shell = await client.get("/", headers=HTML)
    assert f"connect-src 'self' {EU};" in shell.headers["content-security-policy"]


def test_csp_off_policy_is_pinned_and_documented() -> None:
    policy = (
        "default-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self' data: blob:; "
        "style-src 'self' 'unsafe-inline'; font-src 'self' data:; frame-ancestors 'none'; "
        "base-uri 'self'; form-action 'self'; object-src 'none'"
    )
    assert dashboard_csp(NerditSettings()) == policy
    doc = Path(__file__).resolve().parent.parent / "docs" / "guide" / "dashboard.md"
    assert policy in " ".join(doc.read_text().split())


def test_csp_allows_posthog_origin_only_while_analytics_are_active() -> None:
    on = dashboard_csp(
        NerditSettings(posthog=PostHogSettings(enabled=True, project_key="phc_x", host=EU))
    )
    assert f"connect-src 'self' {EU};" in on
    assert "script-src 'self';" in on

    for posthog in (
        PostHogSettings(enabled=False, project_key="phc_x", host=EU),
        PostHogSettings(enabled=True, project_key=None, host=EU),
        PostHogSettings(enabled=True, project_key="", host=EU),
        # Operator config is never spliced into the header.
        PostHogSettings(enabled=True, project_key="phc_x", host="https://x; script-src *"),
        PostHogSettings(enabled=True, project_key="phc_x", host="javascript:alert(1)"),
        # Hosts the CSP cannot allow: `/cluster/info` must not hand them out.
        PostHogSettings(enabled=True, project_key="phc_x", host="https://user@ph.example"),
        PostHogSettings(enabled=True, project_key="phc_x", host="https://[::1]:8000"),
        PostHogSettings(enabled=True, project_key="phc_x", host="https://[::1"),
    ):
        assert posthog.active_host() is None, posthog.host
        csp = dashboard_csp(NerditSettings(posthog=posthog))
        assert "posthog" not in csp and "*" not in csp and "javascript" not in csp
        assert "connect-src 'self';" in csp

    # A path on a self-hosted host is reduced to its origin.
    hosted = PostHogSettings(enabled=True, project_key="phc_x", host="https://ph.example:8443/x")
    assert "connect-src 'self' https://ph.example:8443;" in dashboard_csp(
        NerditSettings(posthog=hosted)
    )


async def test_route_set_headers_are_kept() -> None:
    async def own_policy(scope, receive, send) -> None:
        await Response("ok", headers={"Referrer-Policy": "same-origin"})(scope, receive, send)

    app = SecurityHeadersMiddleware(own_policy, csp="default-src 'none'")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        response = await client.get("/")
    assert response.headers["referrer-policy"] == "same-origin"
    assert response.headers["content-security-policy"] == "default-src 'none'"


async def test_swagger_ui_and_redoc_are_gone(dist: Path) -> None:
    # Token-less daemon: every loopback caller is admin, so only routing decides.
    async with _client(NerditSettings()) as client:
        for path in ("/api/docs", "/redoc", "/docs/oauth2-redirect"):
            assert (await client.get(path)).status_code == 404, path

    settings = NerditSettings(daemon=DaemonSettings(auth_token="lot18-test-token"))
    async with _client(settings) as client:
        assert (await client.get("/api/docs")).status_code == 401
        schema = await client.get("/api/openapi.json")
        assert schema.status_code == 200
        assert schema.json()["openapi"]

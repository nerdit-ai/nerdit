"""Unit tests for ``nerdit.cli.client.NerditClient`` using ``httpx.MockTransport``."""

from __future__ import annotations

import contextlib
import json
import ssl

import certifi
import httpx
import pytest

from nerdit.cli.client import InsecureTransportError, NerditClient, get_configured_client


def _make_client(handler, *, token: str | None = None) -> NerditClient:
    return NerditClient(
        host="localhost",
        port=9321,
        token=token,
        transport=httpx.MockTransport(handler),
    )


# ---- base URL construction ----


@pytest.mark.parametrize(
    "host, expected",
    [
        ("127.0.0.1", "http://127.0.0.1:9321"),
        ("localhost", "http://localhost:9321"),
        ("nerdit.example", "http://nerdit.example:9321"),
        ("::1", "http://[::1]:9321"),
        ("[::1]", "http://[::1]:9321"),
        ("fd00::5", "http://[fd00::5]:9321"),
    ],
)
def test_base_url_brackets_ipv6_literals(host, expected):
    # An unbracketed `http://::1:9321` makes httpx raise InvalidURL, which is
    # NOT an HTTPError and so escapes every caller's error mapping.
    client = NerditClient(host=host, port=9321)
    assert client._base_url == expected
    assert httpx.URL(client._base_url).port == 9321


@pytest.mark.parametrize(
    "host, expected",
    [
        ("192.168.1.5", "https://192.168.1.5:8443"),
        ("nerdit.example", "https://nerdit.example:8443"),
        ("fd00::5", "https://[fd00::5]:8443"),
    ],
)
def test_https_base_url_keeps_ipv6_brackets(host, expected):
    assert NerditClient(host=host, port=8443, token="t", scheme="https")._base_url == expected


def test_token_over_plain_http_off_loopback_is_refused():
    """F8/F99: the bearer never crosses the network in clear without an opt-in."""
    with pytest.raises(InsecureTransportError) as exc:
        NerditClient(host="my-box.example.com", token="topsecret")
    assert "my-box.example.com" in str(exc.value)
    assert "nerdit connect my-box.example.com --insecure-http" in str(exc.value)
    assert "topsecret" not in str(exc.value)


@pytest.mark.parametrize("scheme", ["HTTP", "ftp", ""])
def test_any_scheme_but_https_is_refused_off_loopback(scheme):
    with pytest.raises(InsecureTransportError):
        NerditClient(host="my-box.example.com", token="t", scheme=scheme)


def test_refusal_suggests_a_bracketed_ipv6_url():
    with pytest.raises(InsecureTransportError) as exc:
        NerditClient(host="fd00::5", token="t")
    assert "nerdit connect https://[fd00::5]:<https_port> " in str(exc.value)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"insecure_http": True}, "http://my-box.example.com:9321"),
        ({"scheme": "https"}, "https://my-box.example.com:9321"),
        ({"token": None}, "http://my-box.example.com:9321"),  # nothing to leak
    ],
)
def test_explicit_opt_in_https_or_no_token_is_allowed(kwargs, expected):
    client = NerditClient(host="my-box.example.com", **{"token": "t", **kwargs})
    assert client._base_url == expected


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]", "127.0.0.2"])
def test_loopback_http_with_a_token_is_allowed(host):
    assert NerditClient(host=host, token="t")._headers == {"Authorization": "Bearer t"}


def test_ca_file_pins_https_verification(monkeypatch):
    seen: list[dict] = []
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: seen.append(kwargs))
    NerditClient(host="h.example", token="t", scheme="https", ca_file=certifi.where())._client()
    NerditClient(host="h.example", token="t", scheme="https")._client()
    assert isinstance(seen[0]["verify"], ssl.SSLContext)
    assert seen[0]["verify"].cert_store_stats()["x509_ca"] > 0
    assert "verify" not in seen[1]  # httpx's default bundle


def test_only_a_remote_daemon_is_reached_through_an_environment_proxy(monkeypatch):
    """F95: the admin token to a loopback daemon never goes to an environment proxy."""
    monkeypatch.setenv("ALL_PROXY", "http://proxy.invalid:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    for host in ("127.0.0.1", "localhost", "[::1]"):
        assert NerditClient(host=host)._client()._mounts == {}
    assert NerditClient(host="nerdit.example")._client()._mounts  # a corporate proxy may be needed
    assert NerditClient(host="nerdit.example", trust_env=False)._client()._mounts == {}


# ---- simple GET / POST happy paths ----


@pytest.mark.asyncio
async def test_health_returns_parsed_json():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        return httpx.Response(200, json={"status": "ok", "version": "0.2.0"})

    client = _make_client(handler)
    result = await client.health()
    assert result == {"status": "ok", "version": "0.2.0"}
    assert captured == {"method": "GET", "path": "/api/health"}


@pytest.mark.asyncio
async def test_health_raises_on_401():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "Missing token"})

    client = _make_client(handler)
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await client.health()
    assert exc_info.value.response.status_code == 401


@pytest.mark.asyncio
async def test_health_raises_on_500():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"detail": "boom"})

    client = _make_client(handler)
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await client.health()
    assert exc_info.value.response.status_code == 500


@pytest.mark.asyncio
async def test_token_sent_as_bearer_header():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"status": "ok"})

    client = _make_client(handler, token="abc123")
    await client.health()
    assert seen["auth"] == "Bearer abc123"


@pytest.mark.asyncio
async def test_list_gpus():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/gpus"
        return httpx.Response(200, json=[{"id": "GPU-0"}, {"id": "GPU-1"}])

    client = _make_client(handler)
    gpus = await client.list_gpus()
    assert [g["id"] for g in gpus] == ["GPU-0", "GPU-1"]


# ---- service logs (P6) ----


@pytest.mark.asyncio
async def test_get_service_logs_hits_api_path_with_params():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["query"] = dict(request.url.params)
        return httpx.Response(200, json=[{"id": 7, "message": "up"}])

    client = _make_client(handler)
    logs = await client.get_service_logs("my-app", since_id=5, tail=100)
    assert logs == [{"id": 7, "message": "up"}]
    assert captured["method"] == "GET"
    assert captured["path"] == "/api/services/my-app/logs"
    assert captured["query"] == {"since_id": "5", "tail": "100"}


@pytest.mark.asyncio
async def test_get_service_logs_omits_tail_when_none():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["query"] = dict(request.url.params)
        return httpx.Response(200, json=[])

    client = _make_client(handler)
    await client.get_service_logs("svc-1")
    assert seen["query"] == {"since_id": "0"}


# ---- audit log (P6) ----


@pytest.mark.asyncio
async def test_get_audit_default_params():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["query"] = dict(request.url.params)
        return httpx.Response(200, json={"items": [], "next_cursor": None})

    client = _make_client(handler)
    page = await client.get_audit()
    assert page == {"items": [], "next_cursor": None}
    assert captured["method"] == "GET"
    assert captured["path"] == "/api/audit"
    assert captured["query"] == {"limit": "50"}


@pytest.mark.asyncio
async def test_get_audit_forwards_filters_and_cursor():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["query"] = dict(request.url.params)
        return httpx.Response(200, json={"items": [], "next_cursor": None})

    client = _make_client(handler)
    await client.get_audit(
        action="deploy.create",
        result="ok",
        target="my-app",
        target_type="service",
        cursor="c123",
        limit=10,
    )
    assert seen["query"] == {
        "limit": "10",
        "action": "deploy.create",
        "result": "ok",
        "target": "my-app",
        "target_type": "service",
        "cursor": "c123",
    }


@pytest.mark.asyncio
async def test_get_audit_raises_on_403():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"code": "auth.forbidden", "message": "admin only"})

    client = _make_client(handler)
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await client.get_audit()
    assert exc_info.value.response.status_code == 403


# ---- secrets idempotency plumbing (P6) ----


@pytest.mark.asyncio
async def test_set_secrets_sends_idempotency_key_header():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["idem"] = request.headers.get("idempotency-key")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"service": "my-app", "keys": ["API_KEY"]})

    client = _make_client(handler)
    await client.set_secrets("my-app", {"API_KEY": "s3cret"}, idempotency_key="idem-1")
    assert captured["method"] == "POST"
    assert captured["path"] == "/api/secrets/my-app"
    assert captured["idem"] == "idem-1"
    assert captured["body"] == {"values": {"API_KEY": "s3cret"}}


@pytest.mark.asyncio
async def test_set_secrets_omits_header_when_no_key():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["idem"] = request.headers.get("idempotency-key")
        return httpx.Response(200, json={"service": "my-app", "keys": []})

    client = _make_client(handler)
    await client.set_secrets("my-app", {"A": "b"})
    assert seen["idem"] is None


@pytest.mark.asyncio
async def test_delete_secret_sends_idempotency_key_header():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["idem"] = request.headers.get("idempotency-key")
        return httpx.Response(200, json={"deleted": ["API_KEY"]})

    client = _make_client(handler)
    await client.delete_secret("my-app", "API_KEY", idempotency_key="idem-2")
    assert captured["method"] == "DELETE"
    assert captured["path"] == "/api/secrets/my-app/API_KEY"
    assert captured["idem"] == "idem-2"


@pytest.mark.asyncio
async def test_delete_secrets_sends_idempotency_key_header():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["idem"] = request.headers.get("idempotency-key")
        return httpx.Response(200, json={"deleted": ["A", "B"]})

    client = _make_client(handler)
    await client.delete_secrets("my-app", idempotency_key="idem-3")
    assert captured["method"] == "DELETE"
    assert captured["path"] == "/api/secrets/my-app"
    assert captured["idem"] == "idem-3"


# ---- service delete: heavier since P14b (F9) ----


@pytest.mark.asyncio
async def test_remove_service_uses_long_httpx_timeout():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["query"] = dict(request.url.params)
        captured["idem"] = request.headers.get("idempotency-key")
        # httpx surfaces the per-request timeout as a {connect,read,write,pool}
        # dict on the request extensions — the same probe used in
        # tests/test_cli_deploy.py for the deploy legs.
        captured["httpx_timeout"] = request.extensions.get("timeout")
        return httpx.Response(200, json={"id": "svc1", "name": "my-app", "deleted": True})

    client = _make_client(handler)
    out = await client.remove_service(
        "my-app",
        purge="secrets,data,images",
        force=True,
        idempotency_key="idem-del",
    )
    assert out["deleted"] is True
    assert captured["method"] == "DELETE"
    assert captured["path"] == "/api/services/my-app"
    assert captured["query"] == {"purge": "secrets,data,images", "force": "true"}
    assert captured["idem"] == "idem-del"
    # The DELETE route runs teardown + purge (data-dir rmtree, a removal per
    # image tag, two full docker image listings) synchronously inside the
    # request: the pre-P14b 15 s budget aborted the CLI mid-delete while the
    # server went on to succeed.
    assert captured["httpx_timeout"]["read"] == 120.0


@pytest.mark.asyncio
async def test_remove_service_defaults_omit_force():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["query"] = dict(request.url.params)
        captured["idem"] = request.headers.get("idempotency-key")
        return httpx.Response(200, json={"id": "svc1", "name": "my-app", "deleted": True})

    client = _make_client(handler)
    await client.remove_service("my-app")
    assert captured["query"] == {"purge": "secrets"}
    assert captured["idem"] is None


# ---- restart_daemon (P23 WP3) ----


@pytest.mark.asyncio
async def test_restart_daemon_sends_body_and_idempotency_key():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["idem"] = request.headers.get("idempotency-key")
        captured["body"] = json.loads(request.content) if request.content else None
        return httpx.Response(
            202,
            json={
                "restarting": True,
                "in_flight_builds": 1,
                "in_flight_runs": 0,
                "drain_timeout_s": 30,
            },
        )

    client = _make_client(handler)
    out = await client.restart_daemon(drain_timeout_s=30, idempotency_key="idem-restart")
    assert out["restarting"] is True
    assert captured["method"] == "POST"
    assert captured["path"] == "/api/daemon/restart"
    assert captured["idem"] == "idem-restart"
    assert captured["body"] == {"drain_timeout_s": 30}


@pytest.mark.asyncio
async def test_restart_daemon_omits_body_and_header_when_unset():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["idem"] = request.headers.get("idempotency-key")
        captured["content"] = request.content
        return httpx.Response(202, json={"restarting": True})

    client = _make_client(handler)
    await client.restart_daemon()
    # No body at all: the server's own 60 s drain default stays the server's,
    # never a client-side copy of it. No key ⇒ no header (the daemon's own
    # 400 idempotency_key_required envelope must be able to reach a caller).
    assert captured["content"] == b""
    assert captured["idem"] is None


# ---- get_configured_client + config.toml loading ----


def test_get_configured_client_falls_back_to_localhost(tmp_path, monkeypatch):
    # No config.toml → localhost + no token
    monkeypatch.setenv("HOME", str(tmp_path))
    # Ensure load_settings inside the helper picks up the env
    client = get_configured_client()
    assert client._base_url == "http://127.0.0.1:9321"
    assert client._headers == {}


def test_get_configured_client_reads_remote_section(tmp_path, monkeypatch):
    cfg_dir = tmp_path / ".nerdit"
    cfg_dir.mkdir()
    (cfg_dir / "config.toml").write_text(
        "[client]\n"
        'scheme = "https"\n'
        'remote_host = "my-box.example.com"\n'
        "remote_port = 4242\n"
        'auth_token = "topsecret"\n'
        f'ca_file = "{certifi.where()}"\n'
    )
    monkeypatch.setenv("HOME", str(tmp_path))

    client = get_configured_client()
    assert client._base_url == "https://my-box.example.com:4242"
    assert client._headers == {"Authorization": "Bearer topsecret"}
    assert client._ca_file == certifi.where()


def test_get_configured_client_refuses_a_plain_http_remote(tmp_path, monkeypatch):
    cfg_dir = tmp_path / ".nerdit"
    cfg_dir.mkdir()
    remote = '[client]\nremote_host = "my-box.example.com"\nauth_token = "topsecret"\n'
    (cfg_dir / "config.toml").write_text(remote)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(InsecureTransportError):
        get_configured_client()

    (cfg_dir / "config.toml").write_text(remote + "insecure_http = true\n")
    assert get_configured_client()._base_url == "http://my-box.example.com:9321"


def test_cli_main_renders_the_refusal_as_one_line(tmp_path, monkeypatch, capsys):
    from nerdit.cli import app as app_mod

    cfg_dir = tmp_path / ".nerdit"
    cfg_dir.mkdir()
    (cfg_dir / "config.toml").write_text(
        '[client]\nremote_host = "my-box.example.com"\nauth_token = "topsecret"\n'
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["nerdit", "services", "list"])
    with pytest.raises(SystemExit) as exc:
        app_mod.main()
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "Refusing to send the auth token over plain HTTP to my-box.example.com" in out
    assert "Traceback" not in out and "topsecret" not in out


def test_get_configured_client_uses_daemon_token_when_no_remote(tmp_path, monkeypatch):
    cfg_dir = tmp_path / ".nerdit"
    cfg_dir.mkdir()
    (cfg_dir / "config.toml").write_text('[daemon]\nauth_token = "localtoken"\n')
    monkeypatch.setenv("HOME", str(tmp_path))

    client = get_configured_client()
    assert client._base_url == "http://127.0.0.1:9321"
    assert client._headers == {"Authorization": "Bearer localtoken"}


def test_get_configured_client_uses_daemon_port_locally(tmp_path, monkeypatch):
    # Regression (P23 WP0): the local fallback used to hardcode DEFAULT_PORT,
    # so a CLI on a non-default-port install silently dialled 9321.
    cfg_dir = tmp_path / ".nerdit"
    cfg_dir.mkdir()
    (cfg_dir / "config.toml").write_text('[daemon]\nport = 9333\nauth_token = "t"\n')
    monkeypatch.setenv("HOME", str(tmp_path))

    client = get_configured_client()
    assert client._base_url.endswith(":9333")
    assert client._base_url == "http://127.0.0.1:9333"
    assert client._headers == {"Authorization": "Bearer t"}


def test_get_configured_client_remote_section_beats_daemon_port(tmp_path, monkeypatch):
    # A configured [client] remote still wins over [daemon].port.
    cfg_dir = tmp_path / ".nerdit"
    cfg_dir.mkdir()
    (cfg_dir / "config.toml").write_text(
        '[daemon]\nport = 9333\nauth_token = "localtoken"\n'
        '[client]\nremote_host = "my-box.example.com"\nremote_port = 4242\n'
        'auth_token = "remotetoken"\ninsecure_http = true\n'
    )
    monkeypatch.setenv("HOME", str(tmp_path))

    client = get_configured_client()
    assert client._base_url == "http://my-box.example.com:4242"
    assert client._headers == {"Authorization": "Bearer remotetoken"}


# ---- P25 self-service token surface (D-P25-4) ----


@pytest.mark.asyncio
async def test_get_self_token_hits_the_self_path():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        return httpx.Response(200, json={"id": "tok-1", "rotatable": True})

    client = _make_client(handler)
    assert await client.get_self_token() == {"id": "tok-1", "rotatable": True}
    assert captured["method"] == "GET"
    assert captured["path"] == "/api/tokens/self"


@pytest.mark.asyncio
async def test_rotate_self_token_sends_extend_and_no_idempotency_key():
    """No key by design: a replay withholds the plaintext (D-P25-4 trade 2)."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["idem"] = request.headers.get("idempotency-key")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"id": "tok-1", "token": "nrd_new"})

    client = _make_client(handler)
    await client.rotate_self_token(extend=True, expires_in_s=3600)
    assert captured["method"] == "POST"
    assert captured["path"] == "/api/tokens/self/rotate"
    assert captured["idem"] is None
    assert captured["body"] == {"extend": True, "expires_in_s": 3600}


@pytest.mark.asyncio
async def test_rotate_self_token_omits_expires_in_s_when_unset():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"id": "tok-1", "token": "nrd_new"})

    client = _make_client(handler)
    await client.rotate_self_token()
    assert seen["body"] == {"extend": False}


# ---- workspace URL encoding (P29 D11) ----
#
# The four workspace methods interpolate two caller-free-form segments. Before
# the fix they went in raw, so '#' started a fragment (wrong path + 404), '?'
# truncated into a query, a literal '%2f' decoded server-side into a slash, and
# a name containing '/' re-routed the URL entirely. Encoded, every one of them
# reaches the daemon and earns its structured 422/404.


@pytest.mark.asyncio
async def test_read_workspace_file_percent_encodes_the_path():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["raw_path"] = request.url.raw_path.decode()
        seen["decoded"] = request.url.path
        return httpx.Response(200, text="print('hi')")

    client = _make_client(handler)
    await client.read_workspace_file("app", "a#b?c%2fd.py")
    assert seen["raw_path"] == "/api/workspaces/app/files/a%23b%3Fc%252fd.py"
    # Round-trips: the daemon decodes back to exactly the requested path.
    assert seen["decoded"] == "/api/workspaces/app/files/a#b?c%2fd.py"


@pytest.mark.asyncio
async def test_read_workspace_file_keeps_real_slashes():
    """Slashes are real structure for the route's ``{path:path}`` capture."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["raw_path"] = request.url.raw_path.decode()
        return httpx.Response(200, text="x")

    client = _make_client(handler)
    await client.read_workspace_file("app", "src/lib/main.py")
    assert seen["raw_path"] == "/api/workspaces/app/files/src/lib/main.py"


@pytest.mark.asyncio
async def test_workspace_name_is_one_encoded_segment():
    """A hostile name stays ONE path segment so the daemon can refuse it."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        raw = request.url.raw_path.decode()
        seen.setdefault("paths", []).append(raw)
        if "/files/" in raw:
            return httpx.Response(200, text="x")
        return httpx.Response(200, json={})

    client = _make_client(handler)
    await client.get_workspace("a/b")
    await client.read_workspace_file("a/b", "main.py")
    await client.write_workspace_files("a/b", {"main.py": "x"})
    await client.deploy_workspace("a/b")

    assert seen["paths"] == [
        "/api/workspaces/a%2Fb",
        "/api/workspaces/a%2Fb/files/main.py",
        "/api/workspaces/a%2Fb/files",
        "/api/workspaces/a%2Fb/deploy",
    ]


# ---- dot segments survive to the daemon (P29 review round-2, Codex 3803596898)
#
# ``quote`` leaves '.' literal and httpx applies RFC 3986 remove_dot_segments
# when it builds the request target — ON THE WIRE. So ``foo/../main.py`` used to
# be sent as ``…/files/main.py``: ``read_app_file`` returned a DIFFERENT valid
# file instead of the promised structured 422, and a '.'/'..' workspace NAME
# rerouted the URL the same way. Pure-dot segments now ride as ``%2E``, which
# httpx leaves alone and Starlette decodes without ever collapsing.


@pytest.mark.asyncio
async def test_read_workspace_file_preserves_dot_segments():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["raw_path"] = request.url.raw_path.decode()
        return httpx.Response(422, json={"code": "workspace.invalid_path", "message": "no"})

    client = _make_client(handler)
    with contextlib.suppress(httpx.HTTPStatusError):
        await client.read_workspace_file("app", "foo/../main.py")
    assert seen["raw_path"] == "/api/workspaces/app/files/foo/%2E%2E/main.py"


@pytest.mark.asyncio
async def test_dot_workspace_names_stay_one_segment():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.setdefault("paths", []).append(request.url.raw_path.decode())
        return httpx.Response(200, json={})

    client = _make_client(handler)
    await client.get_workspace("..")
    await client.get_workspace(".")

    assert seen["paths"] == ["/api/workspaces/%2E%2E", "/api/workspaces/%2E"]


@pytest.mark.asyncio
async def test_dotted_but_not_pure_dot_segments_are_unchanged():
    """Only pure-dot segments are re-encoded — remove_dot_segments touches
    nothing else, so every other path stays byte-identical to before."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["raw_path"] = request.url.raw_path.decode()
        return httpx.Response(200, text="x")

    client = _make_client(handler)
    await client.read_workspace_file("app", "src/.hidden/a.b.c/...py")
    assert seen["raw_path"] == "/api/workspaces/app/files/src/.hidden/a.b.c/...py"


@pytest.mark.asyncio
async def test_wait_for_service_preserves_query_and_long_poll_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/services/demo/wait"
        assert dict(request.url.params) == {"timeout": "75", "version": "0"}
        assert request.extensions["timeout"]["read"] == 105
        return httpx.Response(200, json={"outcome": "ready"})

    result = await _make_client(handler).wait_for_service("demo", version=0, timeout=75)
    assert result == {"outcome": "ready"}


@pytest.mark.asyncio
async def test_wait_for_service_floors_only_the_transport_deadline():
    """A `--timeout -100` must still reach the daemon and hit its clamp.

    The transport deadline is `max(1, timeout) + 30`: unfloored it would be
    negative, and httpx fails a negative timeout before any I/O — so
    `nerdit services wait --timeout -100` answered `connection_error` against a
    healthy daemon instead of the documented [1, 300] clamp. The request value
    stays unfloored on purpose: the daemon owns the clamp and answers with the
    value it actually used.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        assert dict(request.url.params) == {"timeout": "-100"}
        assert request.extensions["timeout"]["read"] == 31
        return httpx.Response(200, json={"outcome": "converged", "timeout": 1})

    result = await _make_client(handler).wait_for_service("demo", timeout=-100)
    assert result["outcome"] == "converged"


@pytest.mark.asyncio
async def test_idempotency_key_rides_request_json_beside_if_match():
    """The key is merged into the headers; no key sends no header."""
    seen: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers)
        return httpx.Response(200, json={})

    client = _make_client(handler)
    await client.stop_service("web", idempotency_key="k")
    await client.stop_service("web")
    await client.apply_config({}, idempotency_key="k2", if_match='"r1"')
    assert seen[0]["Idempotency-Key"] == "k"
    assert "Idempotency-Key" not in seen[1]
    assert seen[2]["Idempotency-Key"] == "k2"
    assert seen[2]["If-Match"] == '"r1"'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ident", "raw_path"),
    [
        ("..", b"/api/services/%2E%2E"),
        ("a?b#c", b"/api/services/a%3Fb%23c"),
        ("asso/api", b"/api/services/api--asso"),
        ("web", b"/api/services/web"),
    ],
)
async def test_service_name_is_one_encoded_segment(ident, raw_path):
    """A malformed name reaches the services route, never another one."""
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.raw_path)
        return httpx.Response(200, json={})

    await _make_client(handler).get_service(ident)
    assert seen == [raw_path]


@pytest.mark.asyncio
async def test_service_name_with_slash_never_leaves_the_client():
    """`../tokens` is a malformed qualified name: refused before any request."""
    from nerdit.cli.client import QualifiedNameError

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    with pytest.raises(QualifiedNameError):
        await _make_client(handler).get_service("../tokens")


@pytest.mark.asyncio
async def test_raw_path_params_are_encoded():
    """Non-service path params (secret key, token id) are one segment each."""
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.raw_path)
        return httpx.Response(200, json={})

    client = _make_client(handler)
    await client.delete_secret("web", "..")
    await client.revoke_token("../audit")
    assert seen == [b"/api/secrets/web/%2E%2E", b"/api/tokens/..%2Faudit"]


# ---- upload_limit (best-effort pre-check against the daemon's cap) ----


@pytest.mark.asyncio
async def test_upload_limit_reads_the_daemon_cap():
    from nerdit.cli.client import upload_limit

    client = _make_client(
        lambda request: httpx.Response(200, json={"deploy": {"max_upload_bytes": 10}})
    )
    assert await upload_limit(client) == 10


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, json={}),
        httpx.Response(200, json={"deploy": {}}),
        httpx.Response(200, json={"deploy": {"max_upload_bytes": True}}),
    ],
)
async def test_upload_limit_falls_back_to_the_local_default(response):
    from nerdit.cli.client import upload_limit
    from nerdit.config.defaults import DEFAULT_MAX_UPLOAD_BYTES

    assert await upload_limit(_make_client(lambda request: response)) == DEFAULT_MAX_UPLOAD_BYTES


@pytest.mark.asyncio
async def test_upload_limit_falls_back_when_the_daemon_is_unreachable():
    from nerdit.cli.client import upload_limit
    from nerdit.config.defaults import DEFAULT_MAX_UPLOAD_BYTES

    def handler(request):
        raise httpx.ConnectError("down", request=request)

    assert await upload_limit(_make_client(handler)) == DEFAULT_MAX_UPLOAD_BYTES


def test_every_client_request_stays_under_api():
    """Through the HTTPS dashboard apex a path-mode app named like a bare root
    route (`/health`, `/gpus`) matches before the daemon catch-all, so a bearer
    sent there would reach the app. Every URL the client builds lives under
    `/api/`."""
    import re
    from pathlib import Path

    import nerdit.cli.client as mod

    source = Path(mod.__file__).read_text()
    stray = [m.group(0) for m in re.finditer(r"\{self\._base_url\}/(?!api/)[^\"]*", source)]
    assert stray == []

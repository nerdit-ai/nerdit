"""Tests for `nerdit.utils.net`: the local dial host and the loopback proxy bypass."""

from __future__ import annotations

import logging
import os
import socket
import urllib.request

import httpx
import pytest

from nerdit.cli import app as cli_app
from nerdit.utils.net import dial_host, loopback_no_proxy


@pytest.fixture
def no_proxy_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Start from an environment that names no proxy (this sandbox exports some)."""
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    return monkeypatch


@pytest.mark.parametrize(
    ("bind", "expected"),
    [
        ("0.0.0.0", "127.0.0.1"),
        ("::", "127.0.0.1"),
        ("::0", "127.0.0.1"),
        ("[::]", "127.0.0.1"),
        ("", "127.0.0.1"),
        ("127.0.0.1", "127.0.0.1"),
        ("192.168.1.5", "192.168.1.5"),
        ("::1", "[::1]"),
        ("[::1]", "[::1]"),
        ("fe80::1", "[fe80::1]"),
    ],
)
def test_dial_host_keeps_literals_and_maps_wildcards(bind: str, expected: str) -> None:
    assert dial_host(bind) == expected


def test_dial_host_pins_the_first_bindable_address_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A first answer this host cannot bind is another LAN host: uvicorn skips it."""
    calls: list[str] = []

    def fake_getaddrinfo(host, port, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        calls.append(host)
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", 0)),  # TEST-NET-1
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    with caplog.at_level(logging.WARNING, logger="nerdit.utils.net"):
        assert dial_host("nerdit-bind.test") == "127.0.0.1"
        assert dial_host("nerdit-bind.test") == "127.0.0.1"
    assert calls == ["nerdit-bind.test"]
    assert caplog.records == []  # pinned the bound address, not the fallback


def test_dial_host_falls_back_to_loopback_with_one_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*args, **kwargs):  # noqa: ANN002, ANN003
        raise socket.gaierror(socket.EAI_NONAME, "unknown")

    monkeypatch.setattr(socket, "getaddrinfo", fail)
    with caplog.at_level(logging.WARNING, logger="nerdit.utils.net"):
        assert dial_host("nerdit-bind.test") == "127.0.0.1"
        assert dial_host("nerdit-bind.test") == "127.0.0.1"
    assert [r.getMessage() for r in caplog.records] == [
        "[daemon].host 'nerdit-bind.test' resolves to no local address; "
        "local clients dial 127.0.0.1"
    ]


def test_loopback_no_proxy_leaves_a_proxy_free_environment_alone(no_proxy_env) -> None:
    loopback_no_proxy("172.17.0.1")
    assert "NO_PROXY" not in os.environ
    assert "no_proxy" not in os.environ


def test_loopback_no_proxy_writes_both_spellings(no_proxy_env) -> None:
    no_proxy_env.setenv("ALL_PROXY", "http://proxy.invalid:3128")
    loopback_no_proxy(None, "172.17.0.1", "[fd00::7]", "")
    expected = "127.0.0.1,localhost,::1,172.17.0.1,fd00::7"
    assert os.environ["NO_PROXY"] == os.environ["no_proxy"] == expected
    # The bare IPv6 entry parses, and a default client now dials loopback direct.
    client = httpx.AsyncClient()
    assert client._transport_for_url(httpx.URL("http://127.0.0.1:9321")) is client._transport
    assert client._transport_for_url(httpx.URL("http://remote.example")) is not client._transport


def test_loopback_no_proxy_keeps_operator_entries_and_is_idempotent(no_proxy_env) -> None:
    no_proxy_env.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    no_proxy_env.setenv("NO_PROXY", "corp.example, 127.0.0.1")
    no_proxy_env.setenv("no_proxy", "other.example,corp.example")
    loopback_no_proxy("172.17.0.1")
    first = os.environ["no_proxy"]
    assert first == "127.0.0.1,localhost,::1,172.17.0.1,corp.example,other.example"
    loopback_no_proxy("172.17.0.1")
    assert os.environ["NO_PROXY"] == os.environ["no_proxy"] == first


def test_loopback_no_proxy_keeps_a_bypass_everything_star(no_proxy_env) -> None:
    """urllib and curl (git clones) honour `*` only as the whole value."""
    no_proxy_env.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    no_proxy_env.setenv("NO_PROXY", "*")
    loopback_no_proxy("172.17.0.1")
    assert os.environ["NO_PROXY"] == "*"
    assert "no_proxy" not in os.environ
    assert urllib.request.proxy_bypass_environment("example.com")


def test_cli_entry_exempts_loopback_before_any_command(no_proxy_env) -> None:
    """`check-deps` and `DaemonLifecycle.wait_for_ready` build env-trusting clients."""
    no_proxy_env.setenv("ALL_PROXY", "http://proxy.invalid:3128")
    no_proxy_env.setattr(cli_app, "app", lambda: None)
    cli_app.main()
    assert "127.0.0.1" in os.environ["NO_PROXY"].split(",")
    assert "127.0.0.1" in os.environ["no_proxy"].split(",")

"""Tests for the daemon's boot refusal of a token-less, network-exposed setup."""

from __future__ import annotations

import logging

import pytest

from nerdit.config.settings import DaemonSettings, NerditSettings, ProxySettings
from nerdit.daemon.server import _check_unauthenticated_exposure


def _settings(proxy: dict | None = None, **daemon) -> NerditSettings:
    return NerditSettings(
        daemon=DaemonSettings(**daemon),
        proxy=ProxySettings(**(proxy or {})),
    )


_APEX = {"enabled": True, "mode": "path", "dashboard_apex": True}


@pytest.mark.parametrize(
    "settings, needle",
    [
        (_settings(host="0.0.0.0"), "[daemon].host = '0.0.0.0'"),
        (_settings(host="::"), "[daemon].host = '::'"),
        # The apex forwards /api/* from Caddy's LAN listener even to a loopback daemon.
        (_settings(_APEX, host="127.0.0.1"), "[proxy].dashboard_apex"),
    ],
    ids=["non-loopback-host", "ipv6-wildcard", "apex-on-loopback"],
)
def test_refuses_to_boot_when_exposed_without_token(settings, needle):
    with pytest.raises(RuntimeError, match="Refusing to start") as excinfo:
        _check_unauthenticated_exposure(settings)
    message = str(excinfo.value)
    assert needle in message
    for fix in ("nerdit init --auth-token-only", "127.0.0.1", "allow_unauthenticated_exposure"):
        assert fix in message


@pytest.mark.parametrize(
    "settings",
    [
        _settings(host="0.0.0.0", allow_unauthenticated_exposure=True),
        _settings(_APEX, host="127.0.0.1", allow_unauthenticated_exposure=True),
    ],
    ids=["non-loopback-host", "apex-on-loopback"],
)
def test_escape_hatch_boots_with_a_warning(settings, caplog):
    with caplog.at_level(logging.WARNING, logger="nerdit.daemon.server"):
        _check_unauthenticated_exposure(settings)
    assert [rec.levelno for rec in caplog.records] == [logging.WARNING]
    message = caplog.records[0].getMessage()
    assert "auth_token" in message
    # The operator already set the hatch; the warning must not tell them to.
    assert "allow_unauthenticated_exposure" not in message


@pytest.mark.parametrize(
    "settings",
    [
        _settings(host="0.0.0.0", auth_token="secret"),
        _settings(_APEX, host="127.0.0.1", auth_token="secret"),
        _settings(host="127.0.0.1"),
        _settings(host="localhost"),
        # Other spellings of loopback reach nothing off this machine either.
        _settings(host="127.0.0.2"),
        _settings(host="[::1]"),
        _settings(host="LOCALHOST"),
        _settings({**_APEX, "dashboard_apex": False}, host="127.0.0.1"),
        _settings({**_APEX, "enabled": False}, host="127.0.0.1"),
        # Subdomain mode leaves the apex routeless (the flag is a no-op).
        _settings({**_APEX, "mode": "subdomain", "base_domain": "apps.lan"}, host="127.0.0.1"),
    ],
    ids=[
        "token-off-loopback",
        "token-apex",
        "loopback",
        "localhost-name",
        "loopback-127/8",
        "bracketed-ipv6",
        "uppercase-name",
        "apex-off",
        "proxy-disabled",
        "subdomain-mode",
    ],
)
def test_boots_silently_when_not_exposed_or_token_set(settings, caplog):
    with caplog.at_level(logging.WARNING, logger="nerdit.daemon.server"):
        _check_unauthenticated_exposure(settings)
    assert caplog.records == []

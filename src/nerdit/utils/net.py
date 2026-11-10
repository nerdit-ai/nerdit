"""Local dial addresses and the loopback proxy bypass shared by the daemon and CLI.

`[daemon].host` is a bind address. Local clients dial `dial_host()` instead,
and never through an environment proxy: httpx has no built-in loopback bypass.
"""

from __future__ import annotations

import functools
import ipaddress
import logging
import os
import socket
import urllib.request

logger = logging.getLogger(__name__)

_LOOPBACK = ("127.0.0.1", "localhost", "::1")


@functools.cache
def dial_host(bind_host: str) -> str:
    """Return the address a local client dials for a `[daemon].host` bind.

    A wildcard maps to `127.0.0.1` and an IP literal is kept. A name is resolved
    once per process (cached, so every dial site shares the pin), and no later
    dial resolves it again where a LAN peer could spoof the answer. The pin is
    the first address a test bind accepts: uvicorn's `create_server` skips an
    address it cannot bind and listens on the rest, so the first answer may be
    another host (a stale `/etc/hosts` entry, a moved DHCP lease). A name with
    no bindable address falls back to `127.0.0.1` with one warning.

    Returns:
        The host for a URL or a Caddy dial, IPv6 bracketed.
    """
    host = bind_host.strip().strip("[]")
    if not host:
        return "127.0.0.1"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except (OSError, UnicodeError):
            infos = []
        for family, _, _, _, sockaddr in infos:
            try:
                with socket.socket(family, socket.SOCK_STREAM) as probe:
                    probe.bind((sockaddr[0], 0))
            except OSError:
                continue
            ip = ipaddress.ip_address(sockaddr[0])
            break
        else:
            logger.warning(
                "[daemon].host %r resolves to no local address; local clients dial 127.0.0.1",
                host,
            )
            return "127.0.0.1"
    if ip.is_unspecified:
        return "127.0.0.1"
    return f"[{ip}]" if ip.version == 6 else str(ip)


def loopback_no_proxy(*extra: str | None) -> None:
    """Exempt loopback and `extra` hosts from environment proxies, process-wide.

    httpx reads proxies once per client, through urllib, which prefers the
    lowercase `no_proxy`; both spellings get one merged list that keeps the
    operator's entries. IPv6 entries are written bare, since a bracketed one
    makes every httpx client constructor raise. Nothing is written when the
    environment names no proxy: on macOS any `*_proxy` variable also disables
    the system proxy settings that remote calls may rely on. A `*` entry
    already bypasses everything and is left alone: urllib and curl honour `*`
    only as the whole value. Call before any httpx client is built; idempotent.
    """
    if not {"http", "https", "all"} & urllib.request.getproxies_environment().keys():
        return
    existing = [
        e.strip() for n in ("NO_PROXY", "no_proxy") for e in os.environ.get(n, "").split(",")
    ]
    if "*" in existing:
        return
    entries = [*_LOOPBACK, *(host.strip().strip("[]") for host in extra if host), *existing]
    merged = ",".join(dict.fromkeys(e for e in entries if e))
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = merged

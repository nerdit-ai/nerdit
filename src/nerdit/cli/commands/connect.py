"""nerdit connect — Connect CLI to a remote nerditd daemon."""

from __future__ import annotations

import asyncio
import ipaddress
import sys
from pathlib import Path
from urllib.parse import urlsplit

import typer

from nerdit.cli.display import _plain, console, render_client_error
from nerdit.config.defaults import DEFAULT_PORT
from nerdit.config.settings import is_loopback_name
from nerdit.utils.fs import atomic_write


def connect(
    host: str = typer.Argument(
        ...,
        help="Daemon IP or hostname (plain http), or https://host[:port] / http://host[:port].",
    ),
    port: int | None = typer.Option(
        None,
        "--port",
        "-p",
        help=f"Daemon port; a port in the URL wins. Default: 443 (https), {DEFAULT_PORT} (http).",
    ),
    token: str | None = typer.Option(
        None,
        "--token",
        "-t",
        help=(
            "Authentication token. Avoid: argv is visible in the process list and "
            "shell history; omit it to read the token from a hidden prompt or stdin."
        ),
    ),
    ca_file: Path | None = typer.Option(
        None,
        "--ca-file",
        help="PEM of the daemon's internal CA (from 'nerdit trust --output') to verify https.",
        exists=True,
        dir_okay=False,
        resolve_path=True,
    ),
    insecure_http: bool = typer.Option(
        False,
        "--insecure-http",
        help="Allow the token over plain http to a non-loopback host (trusted network only).",
    ),
) -> None:
    """Connect the CLI to a remote daemon.

    Prefer https through the daemon proxy's dashboard apex (`dashboard_apex = true`):
    `nerdit connect https://<host>:<https_port> --ca-file <ca.crt>`. Plain http
    to a non-loopback host is refused unless `--insecure-http` is given.
    """
    scheme = "http"
    if "://" in host:
        url = urlsplit(host)
        try:
            scheme, host, port = url.scheme, url.hostname or "", url.port or port
        except ValueError:  # a non-numeric or out-of-range port
            host = ""
    elif ":" in host:  # only an IPv6 literal: `box.lan:8443` would dial "[box.lan:8443]"
        try:
            ipaddress.ip_address(host.strip("[]"))
        except ValueError:
            host = ""
    if scheme not in ("http", "https") or not host:
        raise typer.BadParameter(
            "expected a host, an IPv6 address or http(s)://host[:port]", param_hint="HOST"
        )
    port = port or (443 if scheme == "https" else DEFAULT_PORT)
    if token is None:
        token = _read_token()
    if not token:
        console.print("[red]No authentication token entered.[/red]")
        raise typer.Exit(1)
    asyncio.run(
        _connect_async(
            host,
            port,
            token,
            scheme=scheme,
            ca_file=str(ca_file) if ca_file else None,
            insecure_http=insecure_http,
        )
    )


def _read_token() -> str:
    """Read the token from a hidden terminal prompt, or one line of piped stdin."""
    if sys.stdin is not None and sys.stdin.isatty():
        return str(typer.prompt("Authentication token", hide_input=True)).strip()
    line = sys.stdin.readline() if sys.stdin is not None else ""
    return line.strip()


async def _connect_async(
    host: str,
    port: int,
    token: str,
    *,
    scheme: str = "http",
    ca_file: str | None = None,
    insecure_http: bool = False,
) -> None:
    from nerdit.cli.client import InsecureTransportError, NerditClient, _http_base_url

    # Validate before saving: a refused clear-text target writes nothing.
    try:
        client = NerditClient(
            host=host,
            port=port,
            token=token,
            scheme=scheme,
            ca_file=ca_file,
            insecure_http=insecure_http,
        )
    except InsecureTransportError as exc:
        console.print(f"[red]Error:[/red] {_plain(exc)}")
        raise typer.Exit(1) from None

    config_path = Path("~/.nerdit/config.toml").expanduser()

    # Read existing config or start fresh
    if config_path.exists():
        import tomllib

        with open(config_path, "rb") as f:
            data = tomllib.load(f)
    else:
        data = {}

    # Replaced whole, so a reconnect drops a stale ca_file or insecure_http.
    data["client"] = {
        "scheme": scheme,
        "remote_host": host,
        "remote_port": port,
        "auth_token": token,
        "insecure_http": insecure_http,
    }
    if ca_file:
        data["client"]["ca_file"] = ca_file

    # Write back
    import tomli_w

    config_path.parent.mkdir(parents=True, exist_ok=True)
    # 0600 and atomic: the file carries the auth token.
    atomic_write(config_path, tomli_w.dumps(data).encode("utf-8"))

    console.print("[green]Client configuration saved[/green]")
    console.print(f"  Server: {_plain(_http_base_url(host, port, scheme))}")
    if scheme == "http" and not is_loopback_name(host):
        console.print(
            "[yellow]This connection uses plain HTTP: the token crosses the network "
            "unencrypted. Use it only on a trusted network or through an SSH tunnel/VPN."
            "[/yellow]"
        )

    # Test connection
    try:
        health = await client.health()
        console.print(
            f"[green]Connection successful[/green] — version {health['version']}, "
            f"{health['gpu_count']} GPU(s)"
        )
    except Exception as exc:
        render_client_error(exc)
        raise typer.Exit(1)

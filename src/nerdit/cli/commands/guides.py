"""Read the daemon's agent guides: how to build on this machine, for its version."""

from __future__ import annotations

import asyncio

import typer
from rich.table import Table

from nerdit.cli.display import call_or_exit, console
from nerdit.cli.display import plain as _plain

guides_app = typer.Typer(
    name="guides",
    help="Short guides for coding agents: nerdit.toml blocks, call order, failures.",
    no_args_is_help=True,
)


@guides_app.command("list")
def guides_list() -> None:
    """List the guides this daemon ships; start with `nerdit guides show index`."""
    asyncio.run(_list_async())


async def _list_async() -> None:
    from nerdit.cli.client import get_configured_client

    result = await call_or_exit(get_configured_client().list_guides())
    table = Table(show_header=True, header_style="bold", title="guides")
    for column in ("topic", "title", "read it when"):
        table.add_column(column)
    for row in (result if isinstance(result, dict) else {}).get("guides") or []:
        row = row if isinstance(row, dict) else {}
        table.add_row(
            _plain(row.get("topic")), _plain(row.get("title")), _plain(row.get("summary"))
        )
    console.print(table)


@guides_app.command("show")
def guides_show(
    topic: str = typer.Argument(..., help="Guide topic, e.g. index or ai-job."),
) -> None:
    """Print one guide's Markdown, as is (pipe it to a file or a pager)."""
    asyncio.run(_show_async(topic))


async def _show_async(topic: str) -> None:
    from nerdit.cli.client import get_configured_client

    result = await call_or_exit(get_configured_client().get_guide(topic))
    typer.echo((result if isinstance(result, dict) else {}).get("markdown") or "", nl=False)

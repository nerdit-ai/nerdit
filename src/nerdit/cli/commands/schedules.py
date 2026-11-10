"""Manage an app's schedules: timed HTTP calls from the daemon to the running app.

The daemon validates every field. The call carries `X-Nerdit-Schedule-Token`;
the app checks it against its `NERDIT_SCHEDULE_TOKEN` env var.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import typer
from rich.table import Table

from nerdit.cli.display import call_or_exit, console
from nerdit.cli.display import plain as _plain

schedules_app = typer.Typer(
    name="schedules",
    help="Timed HTTP calls from this machine to a deployed app (cron, 5 fields).",
    no_args_is_help=True,
)

_APP = typer.Argument(..., help="Name of the deployed app.")


def _rows(result: object, key: str) -> list[dict]:
    rows = (result if isinstance(result, dict) else {}).get(key) or []
    return [row if isinstance(row, dict) else {} for row in rows]


@schedules_app.command("list")
def schedules_list(app: str = _APP) -> None:
    """List an app's schedules with their next and last run."""
    asyncio.run(_list_async(app))


async def _list_async(app: str) -> None:
    from nerdit.cli.client import get_configured_client

    rows = _rows(await call_or_exit(get_configured_client().list_schedules(app)), "schedules")
    if not rows:
        console.print(f"[dim]{_plain(app)} has no schedules.[/dim]")
        return
    table = Table(show_header=True, header_style="bold", title=f"schedules — {app}")
    for column in ("name", "cron", "timezone", "path", "next_run_at", "last_run"):
        table.add_column(column)
    for row in rows:
        last = row.get("last_run")
        last = last if isinstance(last, dict) else {}
        table.add_row(
            _plain(row.get("name")),
            _plain(row.get("cron")),
            _plain(row.get("timezone")),
            _plain(row.get("path")),
            _plain(row.get("next_run_at") or "-"),
            _plain(f"{last.get('outcome')} ({last.get('trigger')})" if last else "-"),
        )
    console.print(table)


@schedules_app.command("add")
def schedules_add(  # noqa: PLR0913 - one option per request field
    app: str = _APP,
    name: str = typer.Argument(..., help="Schedule name, e.g. daily (lowercase, digits, '-')."),
    cron: str = typer.Option(..., "--cron", help="Five fields, e.g. '0 7 * * 1-5'."),
    path: str = typer.Option(..., "--path", help="App path to POST to, e.g. /_agent/run."),
    timezone: str | None = typer.Option(None, "--timezone", help="IANA name (default UTC)."),
    timeout_s: int | None = typer.Option(None, "--timeout", help="Seconds, 5-900 (default 300)."),
) -> None:
    """Add or update a schedule (at most every 5 minutes, 10 per app)."""
    asyncio.run(_add_async(app, name, cron, path, timezone, timeout_s))


async def _add_async(  # noqa: PLR0913
    app: str, name: str, cron: str, path: str, timezone: str | None, timeout_s: int | None
) -> None:
    from nerdit.cli.client import get_configured_client

    result = await call_or_exit(
        get_configured_client().add_schedule(
            app,
            name,
            cron=cron,
            path=path,
            timezone=timezone,
            timeout_s=timeout_s,
            idempotency_key=uuid4().hex,
        )
    )
    result = result if isinstance(result, dict) else {}
    schedule = result.get("schedule")
    schedule = schedule if isinstance(schedule, dict) else {}
    verb = "Added" if result.get("created") else "Updated"
    console.print(
        f"[green]{verb} schedule [bold]{_plain(name)}[/bold] on [bold]{_plain(app)}[/bold].[/green]"
    )
    console.print(f"Next run: {_plain(schedule.get('next_run_at') or '-')}")


@schedules_app.command("rm")
def schedules_rm(app: str = _APP, name: str = typer.Argument(..., help="The schedule.")) -> None:
    """Remove a schedule and its run history."""
    asyncio.run(_rm_async(app, name))


async def _rm_async(app: str, name: str) -> None:
    from nerdit.cli.client import get_configured_client

    client = get_configured_client()
    result = await call_or_exit(client.remove_schedule(app, name, idempotency_key=uuid4().hex))
    if (result if isinstance(result, dict) else {}).get("removed"):
        console.print(f"[green]Removed schedule [bold]{_plain(name)}[/bold].[/green]")
    else:
        console.print(f"[dim]{_plain(app)} has no schedule named {_plain(name)}.[/dim]")


@schedules_app.command("run")
def schedules_run(app: str = _APP, name: str = typer.Argument(..., help="The schedule.")) -> None:
    """Call the schedule's path now; read the outcome with `nerdit schedules runs`."""
    asyncio.run(_run_async(app, name))


async def _run_async(app: str, name: str) -> None:
    from nerdit.cli.client import get_configured_client

    client = get_configured_client()
    result = await call_or_exit(client.run_schedule(app, name, idempotency_key=uuid4().hex))
    result = result if isinstance(result, dict) else {}
    console.print(f"Run {_plain(result.get('run_id'))}: {_plain(result.get('outcome'))}")


@schedules_app.command("runs")
def schedules_runs(
    app: str = _APP,
    name: str = typer.Argument(..., help="The schedule."),
    limit: int = typer.Option(20, "--limit", min=1, max=50, help="Runs to show, newest first."),
) -> None:
    """List a schedule's recent runs, newest first."""
    asyncio.run(_runs_async(app, name, limit))


async def _runs_async(app: str, name: str, limit: int) -> None:
    from nerdit.cli.client import get_configured_client

    rows = _rows(
        await call_or_exit(get_configured_client().list_schedule_runs(app, name, limit=limit)),
        "runs",
    )
    if not rows:
        console.print(f"[dim]Schedule {_plain(name)} has no runs yet.[/dim]")
        return
    table = Table(show_header=True, header_style="bold", title=f"runs — {app}/{name}")
    for column in ("run_id", "trigger", "started_at", "outcome", "status"):
        table.add_column(column)
    for row in rows:
        table.add_row(
            _plain(row.get("run_id")),
            _plain(row.get("trigger")),
            _plain(row.get("started_at")),
            _plain(row.get("outcome")),
            _plain(row.get("status_code") if row.get("status_code") is not None else "-"),
        )
    console.print(table)

"""Read and write the `schedules` and `schedule_runs` rows (app schedules).

The table is the truth. A write stamps `last_fired_minute` with the current
local minute, so a new or changed schedule starts at its next occurrence and is
never caught up for the past. Revoked rows are kept; their runs are deleted.
Writes verify the authorized job id under the write lock (the hooks posture).
"""

from __future__ import annotations

import contextlib
import secrets
import sqlite3
from datetime import UTC, datetime
from typing import Any, Literal

from nerdit.core.schedules import MAX_SCHEDULES_PER_SERVICE, minute_key, parse_timezone
from nerdit.db.rows import FireableSchedule, Schedule, ScheduleRun

from ._base import QueriesBase, _serialized
from .hooks import _job_matches

AddScheduleOutcome = Literal["inserted", "updated", "exists", "no_service", "limit_reached"]

#: Runs kept per schedule; older ones are deleted when a run is inserted.
RUNS_KEPT = 50

_COLUMNS = (
    "schedule_id, service_name, name, cron, path, timezone, timeout_s, last_fired_minute, "
    "created_at"
)
_FIELDS = ("cron", "path", "timezone", "timeout_s")
_RUN_COLUMNS = "run_id, trigger, started_at, finished_at, outcome, status_code"


class ScheduleLimitReached(Exception):  # noqa: N818 — domain error mapped to a 409 envelope
    """Declared schedules would pass `MAX_SCHEDULES_PER_SERVICE` live rows."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _floor(timezone: str) -> str:
    return minute_key(datetime.now(UTC), parse_timezone(timezone))


class ScheduleQueries(QueriesBase):
    """Live schedules of a service, their runs, and the firing loop's reads."""

    async def list_schedules(self, service_name: str, job_id: str | None = None) -> list[Schedule]:
        """A service's live schedules by name; with `job_id`, only while that job is the service."""
        if job_id is not None and not await _job_matches(self._db.conn, job_id, service_name):
            return []
        cursor = await self._db.conn.execute(
            f"SELECT {_COLUMNS} FROM schedules WHERE service_name = ? AND revoked_at IS NULL "
            "ORDER BY name",
            (service_name,),
        )
        return [_row(Schedule, r) for r in await cursor.fetchall()]

    async def list_all_live_schedules(self) -> list[Schedule]:
        """Every live schedule of an existing service row (the machine-wide next run)."""
        cursor = await self._db.conn.execute(
            f"SELECT {_COLUMNS} FROM schedules s WHERE revoked_at IS NULL AND EXISTS "
            "(SELECT 1 FROM jobs j WHERE j.service_name = s.service_name AND j.kind = 'service')"
        )
        return [_row(Schedule, r) for r in await cursor.fetchall()]

    async def get_live_schedule(self, service_name: str, name: str) -> Schedule | None:
        """The live schedule `name` of a service, else None."""
        cursor = await self._db.conn.execute(
            f"SELECT {_COLUMNS} FROM schedules WHERE service_name = ? AND name = ? "
            "AND revoked_at IS NULL",
            (service_name, name),
        )
        row = await cursor.fetchone()
        return None if row is None else _row(Schedule, row)

    async def list_fireable_schedules(self) -> list[FireableSchedule]:
        """Live schedules of `running` services (degraded, restarting and stopped are skipped)."""
        cursor = await self._db.conn.execute(
            "SELECT s.schedule_id, s.service_name, s.name, s.cron, s.path, s.timezone, "
            "s.timeout_s, s.last_fired_minute, s.created_at, j.id AS job_id, j.container_id, "
            "COALESCE(e.active_host_port, e.host_port) AS host_port FROM schedules s "
            "JOIN jobs j ON j.service_name = s.service_name AND j.kind = 'service' "
            "AND j.status = 'running' "
            "JOIN service_endpoints e ON e.service_name = s.service_name "
            "WHERE s.revoked_at IS NULL"
        )
        return [_row(FireableSchedule, r) for r in await cursor.fetchall()]

    async def last_schedule_runs(self, schedule_ids: list[str]) -> dict[str, ScheduleRun]:
        """The newest run of each schedule that has one."""
        found: dict[str, ScheduleRun] = {}
        for schedule_id in schedule_ids:
            runs = await self.list_schedule_runs(schedule_id, 1)
            if runs:
                found[schedule_id] = runs[0]
        return found

    async def list_schedule_runs(self, schedule_id: str, limit: int) -> list[ScheduleRun]:
        """A schedule's runs, newest first."""
        cursor = await self._db.conn.execute(
            f"SELECT {_RUN_COLUMNS} FROM schedule_runs WHERE schedule_id = ? "
            "ORDER BY started_at DESC, rowid DESC LIMIT ?",
            (schedule_id, limit),
        )
        return [_row(ScheduleRun, r) for r in await cursor.fetchall()]

    @_serialized
    async def add_schedule(
        self, service_name: str, *, job_id: str, name: str, spec: dict[str, Any]
    ) -> tuple[AddScheduleOutcome, Schedule | None]:
        """Upsert by name; an identical live row is `exists`, a changed one `updated`.

        A new name past `MAX_SCHEDULES_PER_SERVICE` live rows is `limit_reached`.
        """
        conn = self._db.conn
        await conn.execute("BEGIN IMMEDIATE")
        try:
            if not await _job_matches(conn, job_id, service_name):
                await conn.execute("ROLLBACK")
                return "no_service", None
            existing = await _live(conn, service_name, name)
            if existing is not None:
                if all(getattr(existing, f) == spec[f] for f in _FIELDS):
                    await conn.execute("ROLLBACK")
                    return "exists", existing
                await _update(conn, existing.schedule_id, spec)
                outcome: AddScheduleOutcome = "updated"
            elif await _live_count(conn, service_name) >= MAX_SCHEDULES_PER_SERVICE:
                await conn.execute("ROLLBACK")
                return "limit_reached", None
            else:
                await _insert(conn, service_name, name, spec)
                outcome = "inserted"
            row = await _live(conn, service_name, name)
            await conn.commit()
            return outcome, row
        except BaseException:
            with contextlib.suppress(Exception):
                await conn.execute("ROLLBACK")
            raise

    @_serialized
    async def remove_schedule(self, service_name: str, name: str, job_id: str) -> bool:
        """Revoke a live schedule and delete its runs; False when none was live."""
        conn = self._db.conn
        if not await _job_matches(conn, job_id, service_name):
            return False
        existing = await _live(conn, service_name, name)
        if existing is None:
            return False
        await conn.execute(
            "UPDATE schedules SET revoked_at = ? WHERE schedule_id = ?",
            (_now(), existing.schedule_id),
        )
        await conn.execute(
            "DELETE FROM schedule_runs WHERE schedule_id = ?", (existing.schedule_id,)
        )
        await conn.commit()
        return True

    @_serialized
    async def apply_declared_schedules(
        self, service_name: str, job_id: str, specs: dict[str, dict[str, Any]]
    ) -> None:
        """Upsert nerdit.toml declarations; ids survive field changes, undeclared rows stay.

        Raises:
            ScheduleLimitReached: The new names would pass the cap; nothing is written.
        """
        if not specs:
            return
        conn = self._db.conn
        await conn.execute("BEGIN IMMEDIATE")
        try:
            if not await _job_matches(conn, job_id, service_name):
                await conn.execute("ROLLBACK")
                return
            cursor = await conn.execute(
                "SELECT name FROM schedules WHERE service_name = ? AND revoked_at IS NULL",
                (service_name,),
            )
            live = {row[0] for row in await cursor.fetchall()}
            if len(live | specs.keys()) > MAX_SCHEDULES_PER_SERVICE:
                await conn.execute("ROLLBACK")
                raise ScheduleLimitReached(service_name)
            for name, spec in specs.items():
                existing = await _live(conn, service_name, name)
                if existing is None:
                    await _insert(conn, service_name, name, spec)
                elif any(getattr(existing, f) != spec[f] for f in _FIELDS):
                    await _update(conn, existing.schedule_id, spec)
            await conn.commit()
        except BaseException:
            with contextlib.suppress(Exception):
                await conn.execute("ROLLBACK")
            raise

    @_serialized
    async def begin_schedule_run(
        self, schedule_id: str, service_name: str, trigger: str, *, minute: str | None
    ) -> tuple[str, str] | None:
        """Record a run: `(run_id, 'running' | 'skipped_overlap')`, or None when not taken.

        With `minute` (a timed run) the row's `last_fired_minute` advances by
        compare-and-set, so two ticks never fire one minute. A previous run
        still `running` makes this one `skipped_overlap` (nothing is called).
        """
        conn = self._db.conn
        await conn.execute("BEGIN IMMEDIATE")
        try:
            if minute is not None:
                cursor = await conn.execute(
                    "UPDATE schedules SET last_fired_minute = ? WHERE schedule_id = ? "
                    "AND revoked_at IS NULL "
                    "AND (last_fired_minute IS NULL OR last_fired_minute < ?)",
                    (minute, schedule_id, minute),
                )
                taken = (cursor.rowcount or 0) > 0
            else:
                cursor = await conn.execute(
                    "SELECT 1 FROM schedules WHERE schedule_id = ? AND revoked_at IS NULL",
                    (schedule_id,),
                )
                taken = await cursor.fetchone() is not None
            if not taken:
                await conn.execute("ROLLBACK")
                return None
            cursor = await conn.execute(
                "SELECT 1 FROM schedule_runs WHERE schedule_id = ? AND outcome = 'running'",
                (schedule_id,),
            )
            overlap = await cursor.fetchone() is not None
            outcome = "skipped_overlap" if overlap else "running"
            run_id = "run_" + secrets.token_hex(8)
            now = _now()
            await conn.execute(
                "INSERT INTO schedule_runs (run_id, schedule_id, service_name, trigger, "
                "started_at, finished_at, outcome) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    schedule_id,
                    service_name,
                    trigger,
                    now,
                    now if overlap else None,
                    outcome,
                ),
            )
            await conn.execute(
                "DELETE FROM schedule_runs WHERE schedule_id = ? AND run_id NOT IN "
                "(SELECT run_id FROM schedule_runs WHERE schedule_id = ? "
                "ORDER BY started_at DESC, rowid DESC LIMIT ?)",
                (schedule_id, schedule_id, RUNS_KEPT),
            )
            await conn.commit()
            return run_id, outcome
        except BaseException:
            with contextlib.suppress(Exception):
                await conn.execute("ROLLBACK")
            raise

    @_serialized
    async def finish_schedule_run(self, run_id: str, outcome: str, status_code: int | None) -> None:
        """Settle a `running` run with its outcome."""
        await self._db.conn.execute(
            "UPDATE schedule_runs SET outcome = ?, status_code = ?, finished_at = ? "
            "WHERE run_id = ? AND outcome = 'running'",
            (outcome, status_code, _now(), run_id),
        )
        await self._db.conn.commit()

    @_serialized
    async def fail_stale_schedule_runs(self) -> int:
        """Settle runs a previous process left `running` as `failed` (outcome unknown)."""
        cursor = await self._db.conn.execute(
            "UPDATE schedule_runs SET outcome = 'failed', finished_at = ? "
            "WHERE outcome = 'running'",
            (_now(),),
        )
        await self._db.conn.commit()
        return cursor.rowcount or 0


async def _live(conn: Any, service_name: str, name: str) -> Schedule | None:
    cursor = await conn.execute(
        f"SELECT {_COLUMNS} FROM schedules WHERE service_name = ? AND name = ? "
        "AND revoked_at IS NULL",
        (service_name, name),
    )
    row = await cursor.fetchone()
    return None if row is None else _row(Schedule, row)


async def _live_count(conn: Any, service_name: str) -> int:
    cursor = await conn.execute(
        "SELECT COUNT(*) FROM schedules WHERE service_name = ? AND revoked_at IS NULL",
        (service_name,),
    )
    row = await cursor.fetchone()
    return int(row[0]) if row is not None else 0


async def _insert(conn: Any, service_name: str, name: str, spec: dict[str, Any]) -> None:
    await conn.execute(
        "INSERT INTO schedules (schedule_id, service_name, name, cron, path, timezone, "
        "timeout_s, last_fired_minute) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "sch_" + secrets.token_hex(8),
            service_name,
            name,
            *(spec[f] for f in _FIELDS),
            _floor(spec["timezone"]),
        ),
    )


async def _update(conn: Any, schedule_id: str, spec: dict[str, Any]) -> None:
    await conn.execute(
        "UPDATE schedules SET cron = ?, path = ?, timezone = ?, timeout_s = ?, "
        "last_fired_minute = ? WHERE schedule_id = ?",
        (*(spec[f] for f in _FIELDS), _floor(spec["timezone"]), schedule_id),
    )


def _row(model: Any, row: sqlite3.Row) -> Any:
    return model(**{key: row[key] for key in model.model_fields})

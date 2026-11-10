"""AI gateway rows: aliases, hashed per-service virtual keys, daily usage, monthly limits.

No secret value is ever stored here: a route holds a `${secrets[.shared].KEY}`
reference and a key row holds the SHA-256 of the virtual key.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta

from nerdit.db.rows import AiGatewayKey, AiGatewayRoute, AiGatewayUsage

from ._base import QueriesBase, _serialized


def _now() -> str:
    return datetime.now(UTC).isoformat()


SQLITE_MAX_INT = 2**63 - 1


def _sat(col: str) -> str:
    """SQL for `col + excluded.col` saturating at SQLite's max integer."""
    return (
        f"CASE WHEN {col} > {SQLITE_MAX_INT} - excluded.{col} THEN {SQLITE_MAX_INT} "
        f"ELSE {col} + excluded.{col} END"
    )


def utc_month() -> str:
    """The current UTC month, `'YYYY-MM'` (the monthly limit's period)."""
    return datetime.now(UTC).strftime("%Y-%m")


def next_month(month: str) -> str:
    """The `'YYYY-MM'` after `month`."""
    year, mon = (int(part) for part in month.split("-"))
    return f"{year + mon // 12:04d}-{mon % 12 + 1:02d}"


def ai_route_writable(owner: str | None, token_id: str | None, *, admin: bool) -> bool:
    """Whether `token_id` may replace or delete an alias `owner` holds.

    Admin always; anyone when `owner` is NULL (an alias from before ownership,
    which the writer then claims); otherwise the owner only.
    """
    return admin or owner is None or owner == token_id


class AiGatewayQueries(QueriesBase):
    """Read / write the `ai_gateway_routes`, `_keys`, `_usage` and `_budgets` rows."""

    async def list_ai_routes(self) -> list[AiGatewayRoute]:
        """Every alias, sorted by name."""
        cursor = await self._db.conn.execute("SELECT * FROM ai_gateway_routes ORDER BY alias")
        return [self._row_to_ai_route(row) for row in await cursor.fetchall()]

    async def get_ai_route(self, alias: str) -> AiGatewayRoute | None:
        """The alias's route, or `None`."""
        cursor = await self._db.conn.execute(
            "SELECT * FROM ai_gateway_routes WHERE alias = ?", (alias,)
        )
        row = await cursor.fetchone()
        return self._row_to_ai_route(row) if row is not None else None

    @_serialized
    async def upsert_ai_route(  # noqa: PLR0913 - one keyword per written column, plus admin
        self,
        alias: str,
        *,
        provider: str,
        model: str,
        base_url: str | None = None,
        api_key_ref: str | None = None,
        owner_token_id: str | None = None,
        admin: bool = False,
    ) -> bool | None:
        """Create or replace an alias (keeps `created_at`) as `owner_token_id`.

        A new row is owned by `owner_token_id`; a replace keeps the stored owner
        (an admin never takes it over) and only claims a NULL one. Judged by
        `ai_route_writable` under the write lock, so no claim slips between the
        check and the write. The caller validates every field; the `provider`
        CHECK is the backstop.

        Returns:
            `True` created, `False` replaced, `None` refused (another token's alias).
        """
        now = _now()
        cursor = await self._db.conn.execute(
            "SELECT owner_token_id FROM ai_gateway_routes WHERE alias = ?", (alias,)
        )
        row = await cursor.fetchone()
        if row is not None and not ai_route_writable(row[0], owner_token_id, admin=admin):
            return None
        await self._db.conn.execute(
            "INSERT INTO ai_gateway_routes (alias, provider, base_url, model, api_key_ref, "
            "services, owner_token_id, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?) "
            "ON CONFLICT(alias) DO UPDATE SET provider = excluded.provider, "
            "base_url = excluded.base_url, model = excluded.model, "
            "api_key_ref = excluded.api_key_ref, updated_at = excluded.updated_at, "
            "owner_token_id = COALESCE(ai_gateway_routes.owner_token_id, excluded.owner_token_id)",
            (alias, provider, base_url, model, api_key_ref, owner_token_id, now, now),
        )
        await self._db.conn.commit()
        return row is None

    @_serialized
    async def delete_ai_route(
        self, alias: str, *, token_id: str | None = None, admin: bool = False
    ) -> bool | None:
        """Drop the alias as `token_id`, judged like `upsert_ai_route`.

        Returns:
            `True` dropped, `False` absent, `None` refused (another token's alias).
        """
        cursor = await self._db.conn.execute(
            "SELECT owner_token_id FROM ai_gateway_routes WHERE alias = ?", (alias,)
        )
        row = await cursor.fetchone()
        if row is None:
            return False
        if not ai_route_writable(row[0], token_id, admin=admin):
            return None
        await self._db.conn.execute("DELETE FROM ai_gateway_routes WHERE alias = ?", (alias,))
        await self._db.conn.commit()
        return True

    @_serialized
    async def insert_ai_gateway_key(
        self, service_name: str, key_hash: str, *, revoke_others: bool, models: str | None = None
    ) -> None:
        """Record a freshly minted key's hash; optionally revoke the service's other keys.

        `models` is the JSON snapshot of the served refs its container declares.
        One transaction under the write lock, so a relaunch never leaves two
        generations of the main container's key valid.
        """
        now = _now()
        if revoke_others:
            await self._db.conn.execute(
                "UPDATE ai_gateway_keys SET revoked_at = ? "
                "WHERE service_name = ? AND revoked_at IS NULL",
                (now, service_name),
            )
        await self._db.conn.execute(
            "INSERT INTO ai_gateway_keys (key_hash, service_name, created_at, models) "
            "VALUES (?, ?, ?, ?)",
            (key_hash, service_name, now, models),
        )
        await self._db.conn.commit()

    async def ai_gateway_key_service(
        self, key_hash: str
    ) -> tuple[str, str, str | None, int | None] | None:
        """`(stored_hash, service_name, models, tokens_month)` of the ACTIVE key, or `None`.

        `tokens_month` is the service's own monthly limit, joined here so that a
        service without one costs the gateway no extra read.
        """
        cursor = await self._db.conn.execute(
            "SELECT k.key_hash, k.service_name, k.models, b.tokens_month FROM ai_gateway_keys k "
            "LEFT JOIN ai_gateway_budgets b ON b.service_name = k.service_name "
            "WHERE k.key_hash = ? AND k.revoked_at IS NULL",
            (key_hash,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return row["key_hash"], row["service_name"], row["models"], row["tokens_month"]

    async def list_ai_gateway_keys(self, *, include_revoked: bool = False) -> list[AiGatewayKey]:
        """Key metadata (never the key nor its hash), by service then age."""
        sql = "SELECT service_name, created_at, revoked_at FROM ai_gateway_keys"
        if not include_revoked:
            sql += " WHERE revoked_at IS NULL"
        cursor = await self._db.conn.execute(sql + " ORDER BY service_name, created_at")
        return [AiGatewayKey(**dict(row)) for row in await cursor.fetchall()]

    @_serialized
    async def revoke_ai_gateway_keys(self, service_name: str) -> int:
        """Revoke every active key of the service; the count revoked."""
        cursor = await self._db.conn.execute(
            "UPDATE ai_gateway_keys SET revoked_at = ? "
            "WHERE service_name = ? AND revoked_at IS NULL",
            (_now(), service_name),
        )
        await self._db.conn.commit()
        return cursor.rowcount or 0

    @_serialized
    async def record_ai_usage(
        self,
        service_name: str,
        alias: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        upstream_error: bool = False,
    ) -> None:
        """Count one forwarded request against today's (UTC) row."""
        await self._db.conn.execute(
            "INSERT INTO ai_gateway_usage (day, service_name, alias, requests, prompt_tokens, "
            "completion_tokens, upstream_errors) VALUES (?, ?, ?, 1, ?, ?, ?) "
            "ON CONFLICT(day, service_name, alias) DO UPDATE SET "
            "requests = requests + 1, "
            # Saturating adds: an integer overflow would turn the column REAL
            # and the row unreadable. `excluded.*` is already clamped to MAX.
            f"prompt_tokens = {_sat('prompt_tokens')}, "
            f"completion_tokens = {_sat('completion_tokens')}, "
            "upstream_errors = upstream_errors + excluded.upstream_errors",
            (
                datetime.now(UTC).date().isoformat(),
                service_name,
                alias,
                prompt_tokens,
                completion_tokens,
                int(upstream_error),
            ),
        )
        await self._db.conn.commit()

    async def list_ai_usage(
        self, *, service_name: str | None = None, days: int = 7
    ) -> list[AiGatewayUsage]:
        """Usage rows of the last `days` UTC days (today included), newest first."""
        since = (datetime.now(UTC).date() - timedelta(days=max(days, 1) - 1)).isoformat()
        sql = "SELECT * FROM ai_gateway_usage WHERE day >= ?"
        params: tuple[object, ...] = (since,)
        if service_name is not None:
            sql += " AND service_name = ?"
            params += (service_name,)
        sql += " ORDER BY day DESC, service_name, alias"
        cursor = await self._db.conn.execute(sql, params)
        return [AiGatewayUsage(**dict(row)) for row in await cursor.fetchall()]

    async def ai_tokens_in_month(
        self, month: str, service_name: str | None = None
    ) -> dict[str, int]:
        """Prompt + completion tokens per service over UTC month `month` ('YYYY-MM').

        A range read on the primary key's leading `day`; TOTAL, not SUM, so
        saturated counters never raise an integer overflow.
        """
        sql = (
            "SELECT service_name, TOTAL(prompt_tokens) + TOTAL(completion_tokens) AS used "
            "FROM ai_gateway_usage WHERE day >= ? AND day < ?"
        )
        params: tuple[object, ...] = (f"{month}-01", f"{next_month(month)}-01")
        if service_name is not None:
            sql += " AND service_name = ?"
            params += (service_name,)
        cursor = await self._db.conn.execute(sql + " GROUP BY service_name", params)
        return {
            row["service_name"]: min(int(row["used"]), SQLITE_MAX_INT)
            for row in await cursor.fetchall()
        }

    async def list_ai_budgets(self) -> dict[str, int]:
        """Every service's own monthly limit, `{service: tokens_month}`."""
        cursor = await self._db.conn.execute(
            "SELECT service_name, tokens_month FROM ai_gateway_budgets"
        )
        return {row[0]: row[1] for row in await cursor.fetchall()}

    @_serialized
    async def set_ai_budget(
        self, service_name: str, tokens_month: int, *, may_raise: bool, default: int = 0
    ) -> tuple[bool, int | None]:
        """Set the service's monthly limit; `(allowed, previous own limit)`.

        Without `may_raise` the value must be at or below the limit in force:
        the service's own, else a non-zero machine `default`, else none (any
        value lowers "unlimited"). Judged under the write lock so a concurrent
        raise cannot slip between the check and the write. An equal value
        writes nothing.
        """
        cursor = await self._db.conn.execute(
            "SELECT tokens_month FROM ai_gateway_budgets WHERE service_name = ?", (service_name,)
        )
        row = await cursor.fetchone()
        previous = row[0] if row is not None else None
        in_force = previous if previous is not None else (default or None)
        if not may_raise and in_force is not None and tokens_month > in_force:
            return False, previous
        if tokens_month != previous:
            await self._db.conn.execute(
                "INSERT INTO ai_gateway_budgets (service_name, tokens_month, updated_at) "
                "VALUES (?, ?, ?) ON CONFLICT(service_name) DO UPDATE SET "
                "tokens_month = excluded.tokens_month, updated_at = excluded.updated_at",
                (service_name, tokens_month, _now()),
            )
            await self._db.conn.commit()
        return True, previous

    @_serialized
    async def remove_ai_budget(self, service_name: str) -> int | None:
        """Drop the service's own limit; the previous value, or `None` when it had none."""
        cursor = await self._db.conn.execute(
            "SELECT tokens_month FROM ai_gateway_budgets WHERE service_name = ?", (service_name,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        await self._db.conn.execute(
            "DELETE FROM ai_gateway_budgets WHERE service_name = ?", (service_name,)
        )
        await self._db.conn.commit()
        return int(row[0])

    @_serialized
    async def mark_ai_budget(self, service_name: str, column: str, month: str) -> bool:
        """Stamp `warned_month` or `blocked_month`; whether this is its first stamp of `month`."""
        if column not in ("warned_month", "blocked_month"):
            raise ValueError(column)
        cursor = await self._db.conn.execute(
            f"UPDATE ai_gateway_budgets SET {column} = ? "  # noqa: S608 - column is allow-listed
            f"WHERE service_name = ? AND ({column} IS NULL OR {column} != ?)",
            (month, service_name, month),
        )
        await self._db.conn.commit()
        return (cursor.rowcount or 0) > 0

    @staticmethod
    def _row_to_ai_route(row: sqlite3.Row) -> AiGatewayRoute:
        data = dict(row)
        data["services"] = json.loads(data["services"]) if data["services"] else None
        return AiGatewayRoute(**data)

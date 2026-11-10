"""Tests for ``Database`` init/schema seams added in P14c (WP1).

Covers the ``PRAGMA user_version`` stamp (in-memory, pre-existing file DB,
idempotent re-run) and the ``Database.path`` accessor.
"""

from __future__ import annotations

import asyncio
import os

import pytest

from nerdit.db.database import Database


async def _user_version(db: Database) -> int:
    cursor = await db.conn.execute("PRAGMA user_version")
    row = await cursor.fetchone()
    return row[0]


@pytest.mark.asyncio
async def test_user_version_stamped_in_memory():
    database = Database(":memory:")
    await database.connect()
    await database.init_schema()
    try:
        assert await _user_version(database) == 1
    finally:
        await database.close()


@pytest.mark.asyncio
async def test_user_version_stamped_on_file_db(tmp_path):
    db_path = str(tmp_path / "nerdit.db")
    database = Database(db_path)
    await database.connect()
    await database.init_schema()
    try:
        assert await _user_version(database) == 1
    finally:
        await database.close()


@pytest.mark.asyncio
async def test_user_version_stamp_idempotent_on_reopen(tmp_path):
    db_path = str(tmp_path / "nerdit.db")

    first = Database(db_path)
    await first.connect()
    await first.init_schema()
    assert await _user_version(first) == 1
    await first.close()

    # Re-run init_schema against the pre-existing file DB: the stamp is an
    # absolute set, so it stays 1 (idempotent).
    second = Database(db_path)
    await second.connect()
    await second.init_schema()
    try:
        assert await _user_version(second) == 1
    finally:
        await second.close()


@pytest.mark.asyncio
async def test_path_property_returns_db_path(tmp_path):
    db_path = str(tmp_path / "nerdit.db")
    database = Database(db_path)
    assert database.path == db_path

    memory = Database(":memory:")
    assert memory.path == ":memory:"


@pytest.mark.asyncio
async def test_init_schema_does_not_create_file_uploads(tmp_path):
    database = Database(str(tmp_path / "nerdit.db"))
    await database.connect()
    await database.init_schema()
    try:
        cursor = await database.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='file_uploads'"
        )
        assert await cursor.fetchone() is None
    finally:
        await database.close()


def _mode(path) -> int:
    return path.stat().st_mode & 0o777


@pytest.mark.asyncio
async def test_file_db_is_0600_in_a_0700_parent_and_an_existing_one_is_tightened(
    tmp_path, umask_022
):
    """F76: SQLite would create the file (and its WAL) with the process umask."""
    fresh = tmp_path / "data" / "nerdit.db"
    database = Database(str(fresh))
    await database.connect()
    await database.init_schema()
    await database.close()
    assert _mode(fresh) == 0o600
    assert _mode(fresh.parent) == 0o700

    fresh.chmod(0o644)
    reopened = Database(str(fresh))
    await reopened.connect()
    try:
        assert _mode(fresh) == 0o600
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_symlinked_db_file_is_refused(tmp_path):
    """`O_NOFOLLOW`: neither SQLite nor the fchmod may write through a link."""
    target = tmp_path / "elsewhere.db"
    target.write_bytes(b"")
    target.chmod(0o644)
    link = tmp_path / "nerdit.db"
    link.symlink_to(target)
    with pytest.raises(OSError):
        await Database(str(link)).connect()
    assert _mode(target) == 0o644


@pytest.mark.asyncio
async def test_fifo_db_file_is_refused_without_blocking(tmp_path):
    """A writer-less FIFO at the db path must fail fast, not hang `connect()`."""
    fifo = tmp_path / "nerdit.db"
    os.mkfifo(fifo)
    with pytest.raises(OSError, match="not a regular file"):
        await asyncio.wait_for(Database(str(fifo)).connect(), timeout=5)


@pytest.mark.asyncio
async def test_memory_db_makes_no_filesystem_call(monkeypatch):
    def _no_fs(*_a, **_k):
        raise AssertionError("':memory:' must not touch the filesystem")

    monkeypatch.setattr(os, "open", _no_fs)
    monkeypatch.setattr("pathlib.Path.mkdir", _no_fs)
    database = Database(":memory:")
    await database.connect()
    await database.close()

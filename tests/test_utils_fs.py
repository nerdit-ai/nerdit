"""`utils.fs`: the atomic 0600 writer and the private-dir boot helper."""

from __future__ import annotations

import asyncio
import os
import stat

import pytest

from nerdit.utils.fs import atomic_write, private_dir


def _mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_atomic_write_replaces_at_0600_without_residue(tmp_path):
    target = tmp_path / "f.toml"
    target.write_bytes(b"old")
    target.chmod(0o644)
    atomic_write(target, b"new")
    assert target.read_bytes() == b"new"
    assert _mode(target) == 0o600
    assert not list(tmp_path.glob("*.tmp-*"))


def test_failed_replace_keeps_old_content_and_no_tmp(tmp_path, monkeypatch):
    target = tmp_path / "f.toml"
    target.write_bytes(b"old")

    def _boom(*_a, **_k):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError):
        atomic_write(target, b"new")
    assert target.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.tmp-*"))


def test_connect_writes_client_config_0600(tmp_path, monkeypatch):
    """S4: `nerdit connect` stores the auth token in a 0600 file."""
    from nerdit.cli.client import NerditClient
    from nerdit.cli.commands import connect

    monkeypatch.setenv("HOME", str(tmp_path))

    async def _health(self):
        return {"version": "t", "gpu_count": 0}

    monkeypatch.setattr(NerditClient, "health", _health)
    asyncio.run(connect._connect_async("h", 9321, "tok", scheme="https"))
    assert _mode(tmp_path / ".nerdit" / "config.toml") == 0o600


def test_private_dir_creates_0700_and_tightens_a_loose_one(tmp_path, umask_022):
    fresh = tmp_path / "a" / "data"
    assert private_dir(fresh, "data_dir") is None
    assert _mode(fresh) == 0o700
    loose = tmp_path / "loose"
    loose.mkdir()
    loose.chmod(0o755)
    assert private_dir(loose, "[daemon].upload_dir") == 0o755  # the caller logs it
    assert _mode(loose) == 0o700


def test_private_dir_follows_a_symlinked_dir(tmp_path):
    real = tmp_path / "bigdisk"
    real.mkdir()
    real.chmod(0o755)
    link = tmp_path / "link"
    link.symlink_to(real)
    assert private_dir(link, "data_dir") == 0o755
    assert _mode(real) == 0o700
    assert link.is_symlink()


def test_private_dir_refuses_a_foreign_owned_or_sticky_dir(tmp_path, monkeypatch):
    sticky = tmp_path / "shared"
    sticky.mkdir()
    sticky.chmod(0o1777)
    with pytest.raises(RuntimeError, match="sticky"):
        private_dir(sticky, "[daemon].upload_dir")
    assert _mode(sticky) == 0o1777  # never stripped
    monkeypatch.setattr(os, "geteuid", lambda: os.stat(tmp_path).st_uid + 1)
    with pytest.raises(RuntimeError, match="data_dir .* is owned by uid .*refusing to boot"):
        private_dir(tmp_path, "data_dir")

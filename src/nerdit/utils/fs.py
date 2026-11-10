"""Durable file writes: directory fsync, the atomic 0600 writer and private dirs."""

from __future__ import annotations

import os
import stat
from pathlib import Path


def fsync_dir(path: Path) -> None:
    """fsync a directory so a rename or create inside it survives power loss.

    Raises:
        OSError: When the directory cannot be opened or fsynced.
    """
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, payload: bytes, *, sync_dir: bool = True) -> None:
    """Write *payload* to *path* atomically and durably at `0o600`.

    Stages a sibling `<name>.tmp-<pid>` (O_EXCL, `0o600`, so there is never a
    world-readable window; `os.replace` adopts the tmp inode's mode), fsyncs
    it, then renames it over *path*: a crash leaves the old content intact.
    The tmp name is per-process, so callers serialize writers to one path.

    `sync_dir=False` skips only the parent-directory fsync, for a batch writer
    that fsyncs each touched directory once at the end.
    """
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if sync_dir:
        fsync_dir(path.parent)


def private_dir(path: Path, label: str) -> int | None:
    """Create *path* `0o700`, or tighten it to `0o700`, refusing one this user does not own.

    Symlinks are followed, so a `~/.nerdit -> /bigdisk/nerdit` layout keeps
    working. Only *path* changes: the private root blocks traversal to children
    that keep older modes. A process umask is not used instead: build contexts
    under `upload_dir` carry their modes into images, and 0600 files break any
    non-root image.

    Args:
        path: The directory.
        label: The config key named in the refusal.

    Returns:
        The mode it replaced, or `None` when *path* was already private. The
        caller logs it, once its log handlers exist.

    Raises:
        RuntimeError: *path* is owned by another uid, or is a shared sticky
            directory such as `/tmp` whose other bits must not be stripped.
    """
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = os.stat(path)
    if st.st_uid != os.geteuid():
        raise RuntimeError(
            f"{label} {path} is owned by uid {st.st_uid}, not {os.geteuid()}; refusing to "
            f"boot. Point {label} at a directory this user owns."
        )
    if st.st_mode & 0o077:
        if st.st_mode & stat.S_ISVTX:
            raise RuntimeError(
                f"{label} {path} is a shared sticky directory; refusing to boot. "
                f"Point {label} at a dedicated subdirectory."
            )
        os.chmod(path, 0o700)
        return stat.S_IMODE(st.st_mode)
    return None

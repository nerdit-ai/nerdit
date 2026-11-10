"""Extract ZIP uploads with size, zip-bomb and traversal guards.

Extraction failures remove partial trees. Callers supply the destination ID
and clean up returned directories if their later processing fails. ZIP
extraction and git clones share one concurrency slot and free-disk floor.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import unicodedata
import weakref
import zipfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import IO

from fastapi import UploadFile

from nerdit.config.defaults import INGRESS_DISK_MARGIN_BYTES
from nerdit.config.project import PROJECT_CONFIG_NAME
from nerdit.daemon.errors import NerditError
from nerdit.utils.disk import free_bytes_for

# ponytail: fixed ZIP caps (F31); make them config when someone asks.
_ZIP_EXPANSION_FACTOR = 4
MAX_ZIP_MEMBERS = 50_000

# One semaphore per event loop: the daemon runs one, and a semaphore bound to a
# loop cannot serve another (each test client brings its own).
_slots: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


@contextlib.asynccontextmanager
async def ingress_slot(limit: int) -> AsyncIterator[None]:
    """Hold one daemon-wide ZIP-extraction/git-clone slot (F31/F91).

    Args:
        limit: `[daemon].max_concurrent_ingress`; the first caller sizes the
            semaphore and it is never resized (restart-required).
    """
    slot = _slots.setdefault(asyncio.get_running_loop(), asyncio.Semaphore(limit))
    async with slot:
        yield


def require_free_disk(root: Path, need: int) -> None:
    """Refuse an ingress that would leave less than the margin free on *root*'s disk.

    Raises:
        NerditError: 409 `deploy.insufficient_disk`, sizes only (never the path).
    """
    required = need + INGRESS_DISK_MARGIN_BYTES
    free = free_bytes_for(root)
    if free < required:
        raise NerditError(
            409,
            "deploy.insufficient_disk",
            "There is not enough free disk to unpack this deploy.",
            hint="Free space on the [daemon].upload_dir filesystem (`nerdit disk` shows "
            "usage, `nerdit gc` reclaims orphan images) and retry.",
            detail={"required_bytes": required, "free_bytes": free},
            # Top-level too: the MCP error mapper drops `detail`.
            required_bytes=required,
            free_bytes=free,
        )


def _check_members(zf: zipfile.ZipFile) -> None:
    """Cap the member count and keep preflight and extraction from seeing different files."""
    infos = zf.infolist()
    if len(infos) > MAX_ZIP_MEMBERS:
        raise NerditError(
            413,
            "payload_too_large",
            f"Archive has {len(infos)} members; the limit is {MAX_ZIP_MEMBERS}.",
        )
    paths: set[Path] = set()
    for info in infos:
        path = Path(info.filename)  # Like extractall, collapse '.' and repeated separators.
        # Root and subdir declarations must survive macOS case/Unicode aliases;
        # unrelated source files retain their case-sensitive identities.
        if path.name.casefold() == PROJECT_CONFIG_NAME:
            path = Path(unicodedata.normalize("NFD", path.as_posix()).casefold())
        if path in paths:
            raise NerditError(
                400, "deploy.invalid_zip", "The ZIP archive contains duplicate member paths."
            )
        paths.add(path)


def _validate_and_extract(tmp: IO[bytes], upload_dir: Path, max_bytes: int) -> None:
    """Validate and extract a spooled ZIP in a worker thread.

    ZIP checks, size sums, resolved traversal checks and extraction all block on the
    filesystem. Raise structured errors; the caller owns cleanup.
    """
    # The exact cap; `BodyLimitMiddleware` only bounds the declared body.
    tmp.seek(0, os.SEEK_END)
    size = tmp.tell()
    if size > max_bytes:
        raise NerditError(
            413,
            "payload_too_large",
            f"Archive too large ({size} bytes); the limit is {max_bytes} bytes.",
        )
    tmp.seek(0)
    if not zipfile.is_zipfile(tmp):
        raise NerditError(
            400,
            "deploy.invalid_zip",
            "The uploaded file is not a valid ZIP archive.",
        )

    tmp.seek(0)
    try:
        with zipfile.ZipFile(tmp, "r") as zf:
            _check_members(zf)
            # Zip bomb protection: check total uncompressed size.
            max_uncompressed = max_bytes * _ZIP_EXPANSION_FACTOR
            total_size = sum(info.file_size for info in zf.infolist())
            if total_size > max_uncompressed:
                raise NerditError(
                    413,
                    "payload_too_large",
                    f"Archive expands to {total_size} bytes uncompressed; "
                    f"the limit is {max_uncompressed} bytes.",
                )

            # Path traversal protection: reject absolute paths or ..
            root = upload_dir.resolve()
            for member in zf.infolist():
                member_path = Path(member.filename)
                unsafe = NerditError(
                    400,
                    "deploy.unsafe_path",
                    f"The ZIP archive contains an unsafe path: '{member.filename}'.",
                )
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise unsafe
                # Ensure extraction stays within upload_dir.
                if not (upload_dir / member.filename).resolve().is_relative_to(root):
                    raise unsafe

            require_free_disk(upload_dir, total_size)
            zf.extractall(upload_dir)
    except zipfile.BadZipFile:
        raise NerditError(400, "deploy.invalid_zip", "The ZIP archive is corrupted.")


async def extract_upload(
    archive: UploadFile,
    *,
    max_bytes: int,
    upload_root: Path,
    dest_id: str,
    max_concurrent: int,
) -> Path:
    """Extract the spooled *archive* into `upload_root / dest_id`.

    Enforces the `max_bytes` cap, validates the ZIP, guards against zip bombs
    (4x the compressed cap, `MAX_ZIP_MEMBERS`) and path traversal, refuses when
    the expanded size would eat into the free-disk margin, and returns the
    extraction directory. On any extraction failure the partial directory is
    `rmtree`'d before the error propagates, so a failed upload never leaks a
    tree. Validation errors are raised as `NerditError` with domain codes
    (`deploy.invalid_zip` / `deploy.unsafe_path` for the 400s,
    `payload_too_large` for the size caps, `deploy.insufficient_disk` 409).

    Every blocking step runs in a worker thread (`_validate_and_extract`),
    under one of `max_concurrent` daemon-wide ingress slots.
    """
    upload_dir = upload_root / dest_id
    async with ingress_slot(max_concurrent):
        # Boot makes the root private; one removed at runtime is recreated so.
        upload_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        upload_dir.mkdir(exist_ok=True)
        try:
            # A NerditError raised in the worker propagates unchanged.
            await asyncio.to_thread(_validate_and_extract, archive.file, upload_dir, max_bytes)
        except BaseException:
            await asyncio.to_thread(shutil.rmtree, upload_dir, ignore_errors=True)
            raise
    return upload_dir


#: Cap on one archive member read into memory by `read_upload_member`.
_MEMBER_MAX_BYTES = 1 * 1024 * 1024


def _read_member(tmp: IO[bytes], member: str) -> bytes | None:
    tmp.seek(0)
    if not zipfile.is_zipfile(tmp):
        raise NerditError(
            400, "deploy.invalid_zip", "The uploaded file is not a valid ZIP archive."
        )
    tmp.seek(0)
    try:
        with zipfile.ZipFile(tmp, "r") as zf:
            _check_members(zf)
            try:
                info = zf.getinfo(member)
            except KeyError:
                return None
            if info.file_size > _MEMBER_MAX_BYTES:
                raise NerditError(
                    413,
                    "payload_too_large",
                    f"'{member}' is larger than {_MEMBER_MAX_BYTES} bytes.",
                )
            return zf.read(info)
    except zipfile.BadZipFile:
        raise NerditError(400, "deploy.invalid_zip", "The ZIP archive is corrupted.") from None


async def read_upload_member(archive: UploadFile, member: str, *, max_bytes: int) -> bytes | None:
    """Read one root member out of an uploaded ZIP without extracting anything.

    `apply_project` reads the declaration this way so every refusal lands
    before the first build context exists (D-P40-12). The multipart parser has
    already spooled the upload, so this only seeks; the archive is rewound for
    the `extract_upload` calls that follow.

    Args:
        archive: The spooled multipart upload.
        member: The member's path inside the archive, e.g. `nerdit.toml`.
        max_bytes: The upload cap `extract_upload` enforces; refused here too
            so an oversized archive costs no extraction.

    Returns:
        The member's bytes (at most 1 MiB), or `None` when the archive has none.

    Raises:
        NerditError: 400 `deploy.invalid_zip`, 413 `payload_too_large`.
    """
    if archive.size is not None and archive.size > max_bytes:
        raise NerditError(
            413,
            "payload_too_large",
            f"Archive too large ({archive.size} bytes); the limit is {max_bytes} bytes.",
        )
    try:
        return await asyncio.to_thread(_read_member, archive.file, member)
    finally:
        await archive.seek(0)

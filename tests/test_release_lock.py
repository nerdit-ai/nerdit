"""Pin the hash-locked release set to its inputs and to release.yml.

The release bundle is frozen from ``packaging/requirements-release.txt`` only:
``pip install --require-hashes`` refuses any file whose hash the lock does not
list, and the project itself is installed with ``--no-deps``. That second
install checks nothing against ``pyproject.toml``, so a floor raised there
without regenerating the lock (``sh packaging/lock.sh``) is caught here, by the
specifier check, not at release time. uv's lock does not record which extras
it was compiled with, so a requirement gaining an extra (``uvicorn[standard]``
pulls uvloop, httptools, ...) is caught by the ``LOCKED_EXTRAS`` tripwire.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "packaging/requirements-release.txt"
# The requirement extras the lock was compiled with; change only after a relock.
LOCKED_EXTRAS = {"typer": {"all"}, "uvicorn": {"standard"}}


def _pins() -> dict[str, tuple[str, str]]:
    """Map each locked name to its version and its whole logical line."""
    pins = {}
    for line in re.sub(r"\\\n\s*", " ", LOCK.read_text()).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = re.match(r"([A-Za-z0-9._-]+)==(\S+)", line)
        assert match, f"unpinned lock line: {line}"
        name = canonicalize_name(match[1])
        # A --universal resolver fork can pin one name twice under disjoint
        # markers; this map would keep only the last line, so refuse it.
        assert name not in pins, f"{name} is pinned twice in the lock"
        pins[name] = (match[2], line)
    return pins


def _inputs() -> list[str]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    build = (ROOT / "packaging/requirements-build.in").read_text().splitlines()
    return [
        *project["dependencies"],
        *project["optional-dependencies"]["mcp"],
        *(line for line in build if line.strip() and not line.startswith("#")),
    ]


def test_every_input_is_locked_inside_its_specifier() -> None:
    pins = _pins()
    for spec in _inputs():
        requirement = Requirement(spec)
        name = canonicalize_name(requirement.name)
        assert name in pins, f"{name} is missing from the lock; run sh packaging/lock.sh"
        version = pins[name][0]
        assert requirement.specifier.contains(version, prereleases=True), (
            f"lock pins {name}=={version} outside {spec!r}; run sh packaging/lock.sh"
        )


def test_requirement_extras_match_the_lock() -> None:
    extras = {canonicalize_name(r.name): r.extras for r in map(Requirement, _inputs()) if r.extras}
    assert extras == LOCKED_EXTRAS, (
        "a requirement's extras changed: run sh packaging/lock.sh, then update LOCKED_EXTRAS"
    )


def test_pyinstaller_is_locked() -> None:
    assert "pyinstaller" in _pins(), "the release build runs pyinstaller from the lock"


def test_every_lock_pin_carries_a_hash() -> None:
    for name, (_, line) in _pins().items():
        assert "--hash=sha256:" in line, f"{name} has no hash in the lock"


def test_release_build_installs_only_the_lock() -> None:
    workflow = ROOT / ".github/workflows/release.yml"
    if not workflow.exists() and not (ROOT / "packaging/RELEASING.md").exists():
        pytest.skip("private release workflow is not mirrored to the public tree")
    text = workflow.read_text()
    assert (
        "pip install --require-hashes --only-binary=:all: -r packaging/requirements-release.txt"
        in text
    )
    assert "pip install --no-deps '.[mcp]'" in text
    assert "pip install '.[mcp]'" not in text
    assert "pyinstaller==" not in text

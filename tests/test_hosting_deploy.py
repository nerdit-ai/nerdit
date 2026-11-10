"""Pin the get.nerdit.ai publisher to the lockfile-installed wrangler."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLOUDFLARE = ROOT / "packaging/hosting/cloudflare"


def _cloudflare() -> Path:
    # The public tree has neither file; the private tree must carry both.
    if not CLOUDFLARE.exists() and not (ROOT / "packaging/RELEASING.md").exists():
        pytest.skip("packaging/hosting is not mirrored to the public tree")
    return CLOUDFLARE


def test_deploy_runs_the_lockfile_wrangler() -> None:
    script = (_cloudflare() / "deploy.sh").read_text()
    assert "npx" not in script
    assert 'npm ci --ignore-scripts --prefix "$HERE"' in script
    assert '"$HERE/node_modules/.bin/wrangler" pages deploy' in script


def test_wrangler_is_pinned_exactly_with_integrity() -> None:
    root = _cloudflare()
    version = json.loads((root / "package.json").read_text())["devDependencies"]["wrangler"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", version), version
    packages = json.loads((root / "package-lock.json").read_text())["packages"]
    assert packages[""]["devDependencies"]["wrangler"] == version
    assert packages["node_modules/wrangler"]["version"] == version
    assert all(
        entry.get("integrity", "").startswith("sha512-") for key, entry in packages.items() if key
    )

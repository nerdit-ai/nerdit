#!/bin/sh
# Regenerate packaging/requirements-release.txt, the hash-pinned set the release
# build installs with --require-hashes. Existing pins are kept unless an input
# forces a change; pass --upgrade (or --upgrade-package NAME) to refresh them.
# uv is pinned so the resolver and the lock format only move deliberately.
set -eu
UV_VERSION=0.13.6
cd "$(dirname -- "$0")/.."
VENV=$(mktemp -d)
trap 'rm -rf "$VENV"' EXIT INT TERM
python3 -m venv "$VENV"
"$VENV/bin/pip" install --quiet "uv==$UV_VERSION"
"$VENV/bin/uv" pip compile pyproject.toml packaging/requirements-build.in \
    --extra mcp --generate-hashes --universal --python-version 3.12 \
    -o packaging/requirements-release.txt "$@"

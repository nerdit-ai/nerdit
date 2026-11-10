"""Mask secret config leaves consistently in views, diffs, audits and replay storage.

SECRET_LEAF_KEYS identifies secrets by leaf name at any depth, covering current
and future nested AI/database bindings without hard-coded section paths.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

# Userinfo through the last `@` before the path, as urlsplit reads it —
# including raw whitespace and an `@` inside the password. Regex, not a parse,
# so it is safe on a URL that failed to parse at all.
_URL_USERINFO_RE = re.compile(r"//[^/]*@")

# Leaf key names whose value is a secret and must always be masked. ``password``
# (P15) is a ``${secrets.X}`` ref by grammar — inherently safe — but is masked
# defensively so a hand-forged blob never leaks a literal through a view/diff.
SECRET_LEAF_KEYS: frozenset[str] = frozenset({"auth_token", "api_key", "password"})

# Replacement token written in place of a real secret value.
REDACTED = "***"

# A hostname that cannot hide a path: urlsplit does not split on `\`, so
# `https://h\services\SECRET` reads as one "host".
_PLAIN_HOST_RE = re.compile(r"[a-z0-9._:-]+")

# Keys a non-admin view omits, mirroring what /capabilities hides from them:
# local paths (`[proxy].caddy_binary` included), the Caddy admin address and
# the relay endpoint (`relay_host`). `file` is `[license].file`.
_ADMIN_ONLY_KEYS = frozenset({"admin_addr", "caddy_binary", "customer_id", "file", "relay_url"})
_ADMIN_ONLY_SUFFIXES = ("_file", "_dir", "_path")


def is_secret_key(key: str) -> bool:
    """Return whether a leaf config key holds a secret value."""
    return key.lower() in SECRET_LEAF_KEYS


def _is_url_key(key: str) -> bool:
    key = key.lower()
    return key in {"url", "base_url"} or key.endswith("_url")


def _is_admin_only(key: str, value: Any) -> bool:
    # Strings and unset values only: `container_log_max_file` is a count, not a path.
    key = key.lower()
    return (key in _ADMIN_ONLY_KEYS or key.endswith(_ADMIN_ONLY_SUFFIXES)) and (
        value is None or isinstance(value, str)
    )


def redact_value(key: str, value: Any, *, admin: bool = True) -> Any:
    """Mask secret leaves and credentials embedded in URL values, recursively.

    `None` (an unset secret) is left as `None` so a redacted view does not
    falsely imply a secret exists. Containers are copied, never mutated.

    Args:
        admin: False reduces URLs to `scheme://host[:port]` (a webhook's
            credential is its path) and omits admin-only keys from nested dicts.
    """
    if value is not None and is_secret_key(key):
        return REDACTED
    if isinstance(value, dict):
        return redact_section(value, admin=admin)
    if isinstance(value, list):
        return [redact_value(key, item, admin=admin) for item in value]
    if _is_url_key(key):
        return redact_url_userinfo(value) if admin else _url_origin(value)
    return value


def redact_url_userinfo(value: Any) -> Any:
    """Strip `user:password@` from a URL so it is safe to record.

    Leaf-name masking cannot see a credential embedded IN a value, and a URL
    is the one config value that routinely carries one. Non-strings pass
    through untouched so callers can map it over a spec dict.
    """
    if not isinstance(value, str):
        return value
    return _URL_USERINFO_RE.sub("//", value)


def _url_origin(value: Any) -> Any:
    """Reduce a URL to `scheme://host[:port]`, or REDACTED when it does not parse as one.

    Fails closed: a value the validators' parser cannot split cleanly may carry
    its credential anywhere. Non-strings and empty strings pass through.
    """
    if not isinstance(value, str) or not value:
        return value
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        return REDACTED
    host = parts.hostname or ""
    if not parts.scheme or not _PLAIN_HOST_RE.fullmatch(host):
        return REDACTED
    host = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{host}" + (f":{port}" if port is not None else "")


def redact_section(values: dict[str, Any], *, admin: bool = True) -> dict[str, Any]:
    """Return a copy of a config section with secrets masked at every depth.

    Args:
        admin: False is the non-admin view: admin-only keys (paths, admin
            addresses) are omitted, not nulled, and URLs keep only their origin.
    """
    return {
        key: redact_value(key, value, admin=admin)
        for key, value in values.items()
        if admin or not _is_admin_only(key, value)
    }

"""Per-service virtual keys: `nk_<32 hex>`, stored as SHA-256, compared in constant time."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets

from nerdit.db.queries import Queries

_KEY_RE = re.compile(r"^nk_[0-9a-f]{32}$")


def hash_key(key: str) -> str:
    """The stored form of a virtual key."""
    return hashlib.sha256(key.encode()).hexdigest()


async def mint_key(
    queries: Queries,
    service_name: str,
    *,
    revoke_others: bool,
    models: dict[str, str] | None = None,
) -> str:
    """Mint a virtual key for the service and return the plaintext (container env only).

    `revoke_others` is set by a main-container launch: the relaunch revokes the
    service's previous keys. A one-off run, a release or a cutover green mints
    alongside, so the serving container keeps working. `models` snapshots the
    served refs (`{ref: binding name}`) the key's container declares, so a
    config change never cuts a running container off until its key is replaced.
    """
    key = f"nk_{secrets.token_hex(16)}"
    await queries.insert_ai_gateway_key(
        service_name,
        hash_key(key),
        revoke_others=revoke_others,
        models=None if models is None else json.dumps(models),
    )
    return key


async def key_grant(
    queries: Queries, key: str
) -> tuple[str, dict[str, str] | None, int | None] | None:
    """`(service, declared models, own monthly token limit)` of an ACTIVE virtual key, or `None`.

    The models are the snapshot taken at mint; `None` for a key from before the
    snapshot existed (the caller then reads the service's current config). The
    limit is `None` when the service has none of its own.
    """
    if not _KEY_RE.fullmatch(key):
        return None
    digest = hash_key(key)
    found = await queries.ai_gateway_key_service(digest)
    if found is None or not hmac.compare_digest(found[0], digest):
        return None
    _, service, models, tokens_month = found
    return service, None if models is None else json.loads(models), tokens_month


async def service_for_key(queries: Queries, key: str) -> str | None:
    """The service an ACTIVE virtual key belongs to, or `None`."""
    grant = await key_grant(queries, key)
    return None if grant is None else grant[0]

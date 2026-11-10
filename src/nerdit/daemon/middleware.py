"""Resolve request principals before audit, idempotency and routing.

Auth runs outside ExceptionMiddleware and records its own denied mutations.
Resolve the live link capability first as a link:<node_id> submitter, preserving
tunnel provenance even in local bypass mode. Otherwise token=None yields LOCAL
(loopback Host names only, else 421; cross-site writes 403), the legacy global
token yields LEGACY_ADMIN, and public paths stay public.
"""

from __future__ import annotations

import logging
import math
import secrets
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from urllib.parse import urlsplit

from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from nerdit.config.settings import is_loopback_name
from nerdit.core.project_identity import PROJECT_DELEGATION_HEADER, PROJECT_MCP_PATH
from nerdit.daemon.audit import actor_of, derive_action, is_mcp_path, record_denial
from nerdit.daemon.auth import (
    LEGACY_ADMIN,
    LINK_TOKEN_PREFIX,
    LOCAL,
    Principal,
    hash_token,
)
from nerdit.daemon.errors import NerditError, _envelope, request_id_of
from nerdit.daemon.project_delegation import delegation_denial, narrow_project_request
from nerdit.db.models import ApiToken, TokenRole

logger = logging.getLogger(__name__)

# Paths that do not require authentication
_PUBLIC_PATHS = {
    "/health",
    "/api/health",
    "/api/openapi.json",
    # trust bootstrap — the internal-CA root PEM is served pre-auth by
    # design (the client cannot authenticate before it trusts the daemon; the
    # root cert is non-secret). GET-only route, mounted under /api only.
    "/api/proxy/ca",
}

_PUBLIC_STATIC_ROOT_FILES = {
    "/favicon.ico",
    "/manifest.webmanifest",
    "/site.webmanifest",
    "/robots.txt",
}

_PUBLIC_SHELL_PATHS = {"/", "/login"}


def _is_public(path: str, method: str) -> bool:
    """Whether this request needs no credential at all (grants no authority)."""
    return (
        path in _PUBLIC_PATHS
        or path.startswith("/assets/")
        or path in _PUBLIC_STATIC_ROOT_FILES
        or (method == "GET" and path in _PUBLIC_SHELL_PATHS)
    )


def _loopback_host(request: Request) -> bool:
    """Whether the request's Host names this machine's loopback interface."""
    return is_loopback_name(request.url.hostname)  # port and brackets already stripped


def _cross_site(request: Request) -> bool:
    """Whether a browser sent this request from a page other than the daemon's own.

    The Origin must be a loopback name on the Host's own host and port: an app
    served on another loopback port is another origin, and browsers without
    Fetch Metadata send only `Origin`. The scheme is ignored so an HTTPS proxy
    that keeps the Host still matches.
    """
    if request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}:
        return True
    origin = request.headers.get("origin")
    if origin is None:
        return False
    try:
        parts = urlsplit(origin)
        same_authority = (parts.hostname, parts.port) == (request.url.hostname, request.url.port)
    except ValueError:  # malformed IPv6 literal or port
        return True
    return not (same_authority and is_loopback_name(parts.hostname))  # "null" -> None


# Methods that never mutate state: skipped by the readonly gate, the token-less
# Origin gate, the default body cap and the `last_used_at` throttle (avoids
# serializing safe reads on the shared conn).
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}

# Throttle window for the per-token `last_used_at` write (hot-path guard).
_TOUCH_INTERVAL_SECONDS = 60.0

# Failed bearers per source per window before 429 `auth.rate_limited` (F69).
# The same window dedupes the INFO line for unattributed denials (F9/F70).
AUTH_FAILURE_LIMIT = 20
_AUTH_WINDOW_SECONDS = 60.0
_AUTH_FAILURE_SOURCES = 4096


def _expired(expires_at: datetime) -> bool:
    """Whether `expires_at` is in the past.

    A tz-naive value is only reachable through a hand-edited DB; coerce it to
    UTC rather than comparing it against an aware `now`, which would raise
    `TypeError` here — i.e. a 500 on every authenticated request.
    """
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    return expires_at <= datetime.now(UTC)


async def _capability_still_valid(app: Starlette, bearer: str) -> bool:
    """Whether `bearer` is still the live tunnel capability (relinks and lapses fail).

    Takes the app, not the request: the closure lives on `request.state`.
    """
    manager = getattr(app.state, "link_manager", None)
    return manager is not None and bool(manager.validate_capability(bearer, "submitter"))


def principal_from_token(row: ApiToken) -> Principal:
    """The principal an `api_tokens` row authenticates as; liveness is the caller's check."""
    return Principal(
        token_id=row.id,
        name=row.name,
        role=row.role,
        max_gpus=row.max_gpus,
        max_concurrent_jobs=row.max_concurrent_jobs,
        scope_services=frozenset(row.scope_services) if row.scope_services is not None else None,
        expires_at=row.expires_at,
    )


class ScopedTokenAuthMiddleware(BaseHTTPMiddleware):
    """Resolve the bearer token to a `Principal` on `request.state`.

    When *token* is `None` (no auth configured) every request
    passes through as the `LOCAL` admin principal, provided its Host is a
    loopback name (else 421 `invalid_host`) and no browser sent it cross-site
    (else 403 `origin_forbidden`). Otherwise the header is
    validated, the legacy global token maps to `LEGACY_ADMIN`, and any
    other value is looked up (by SHA-256 hash) against `api_tokens`.
    """

    def __init__(
        self,
        app,  # noqa: ANN001
        token: str | None,
        get_queries: Callable[[], object | None] | None = None,
    ) -> None:
        super().__init__(app)
        self.token = token
        self._get_queries = get_queries
        self._last_touch: dict[str, float] = {}
        # ponytail: per-process, keyed on the client host; a proxy that does
        # not forward the caller's address makes all its callers one source.
        self._auth_failures: dict[str, tuple[float, int]] = {}  # host -> (window start, count)
        self._denial_logged: dict[tuple[int, str], float] = {}

    def _queries(self):  # noqa: ANN202
        if self._get_queries is None:
            return None
        return self._get_queries()

    async def dispatch(self, request: Request, call_next):  # noqa: ANN001, PLR0912
        """Attach a principal and gate the request, hand-building any envelope."""
        path = request.url.path
        project_headers = request.headers.getlist(PROJECT_DELEGATION_HEADER)
        project_request = (
            bool(project_headers)
            or path == PROJECT_MCP_PATH
            or path.startswith(PROJECT_MCP_PATH + "/")
        )

        # One bearer, authenticated once (F19): the tunnel mux reads the first
        # `Authorization` value, so a second one could be honoured by a later
        # reader. Refused before any lookup, on every route, the tunnel path
        # included (the mux forwards all headers). Each branch that
        # authenticates a bearer stores it on `request.state.bearer`, the only
        # value the MCP transport guard replays on its inner loopback hop, and
        # stores `request.state.reauth`, which re-runs that branch's check for
        # long-lived SSE streams (`sse.still_authorized`). LOCAL sets neither.
        auth_values = request.headers.getlist("authorization")
        if len(auth_values) > 1:
            return await self._deny(
                request,
                400,
                "auth.duplicate_authorization",
                "The request carries more than one Authorization header.",
                request_id_of(request),
                hint="Send exactly one Authorization header.",
            )

        # Tunnel capability → the synthetic node-link principal. This branch
        # is FIRST by security requirement:
        #
        # (i) ORDERING. In local mode (`self.token is None`) the next branch
        #     grants LOCAL — an *admin* principal. A request arriving through
        #     the relay must never become a local admin: the tunnel's role is
        #     permanently `submitter`, enforced here at the single resolution
        #     choke point. Moving this branch below either the local shortcut
        #     or the legacy compare silently re-opens admin over the tunnel.
        # (ii) PROVENANCE. `token_id = "link:<node_id>"` is the tunnel's audit
        #     identity: every audit and `_deny` row for a tunnelled request
        #     carries it in `principal_id` (+ `submitter` in `principal_role`),
        #     filterable via GET /audit?principal_id=.
        # (iii) COST. `validate_capability` is `secrets.compare_digest`
        #     against the capability proven on the LIVE connection, so this
        #     pre-check adds no timing oracle; any other bearer falls through
        #     to the normal resolution chain unchanged.
        #
        # `_touch` is skipped (no `api_tokens` row to stamp), and so is the
        # readonly gate (submitter mutates).
        auth_header = auth_values[0] if auth_values else ""
        if project_request:
            return await self._serve_project(request, call_next, auth_header, project_headers)
        host = request.client.host if request.client else ""
        if auth_header:
            link_principal = self._link_principal(request, auth_header)
            if link_principal is not None:
                request.state.principal = link_principal
                request.state.bearer = auth_header.split(" ", 1)[1]
                request.state.reauth = partial(
                    _capability_still_valid, request.app, request.state.bearer
                )
                return await call_next(request)
            # F69: a source past its failure budget is refused before any
            # lookup. Below the live-capability branch on purpose: every tunnel
            # request arrives from loopback carrying the capability (the mux
            # validated it at admission), so a local process guessing bearers
            # must not lock out remote access.
            retry_after = self._lockout_left(host)
            if retry_after and not _is_public(path, request.method):
                denied = await self._deny(
                    request,
                    429,
                    "auth.rate_limited",
                    f"Too many failed authentications; retry in {retry_after} seconds.",
                    request_id_of(request),
                    hint="Check the token; the Retry-After header gives the wait.",
                )
                denied.headers["Retry-After"] = str(retry_after)
                return denied
            denial = await self._refuse_stale_tunnel_bearer(request, auth_header)
            if denial is not None:
                self._note_failure(host)
                return denial

        # No token configured → local principal, skip auth.
        if self.token is None:
            return await self._serve_local(request, call_next)

        # Public paths are always accessible (attach LOCAL defensively).
        if _is_public(path, request.method):
            request.state.principal = LOCAL
            return await call_next(request)

        rid = request_id_of(request)
        if not auth_header:
            return await self._deny(
                request,
                401,
                "unauthenticated",
                "Authentication required. Send an Authorization: Bearer <token> header.",
                rid,
            )

        parts = auth_header.split(" ", 1)
        # An empty bearer (`Bearer ` with the trailing space httptools keeps)
        # must never reach the legacy compare, whatever `self.token` holds.
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
            return await self._deny(
                request,
                401,
                "invalid_auth_format",
                "Invalid Authorization header format. Use: Bearer <token>.",
                rid,
            )
        presented = parts[1]

        # Legacy global token → admin principal.
        #
        # Compared as **bytes**, never as `str`: `compare_digest` raises
        # `TypeError` on a non-ASCII `str`, and `presented` is attacker-controlled
        # (Starlette decodes headers as latin-1, so `Bearer é` is reachable).
        # Auth is outermost, so that error would escape as a bare 500 with no
        # envelope and no denial audit row; encoded, it is a plain mismatch that
        # falls through to `invalid_token`. `[daemon].auth_token` is
        # ASCII-validated at settings load, so no legitimate credential is
        # affected.
        if secrets.compare_digest(
            presented.encode("utf-8", "replace"), self.token.encode("utf-8", "replace")
        ):
            self._auth_failures.pop(host, None)
            request.state.principal = LEGACY_ADMIN
            request.state.bearer = presented
            request.state.reauth = partial(self._legacy_still_valid, presented)
            return await call_next(request)

        # Scoped token: resolve by hash against api_tokens.
        principal = await self._scoped_principal(presented)
        if principal is None:
            self._note_failure(host)
            return await self._deny(
                request,
                403,
                "invalid_token",
                "Invalid token. Check your authentication token.",
                rid,
            )

        # Expiry at the single resolution choke point. Placed
        # BEFORE `request.state.principal` is attached, BEFORE `_touch` (an
        # expired token must not stamp `last_used_at`) and BEFORE the readonly
        # gate (expiry applies to every method, including safe reads, and to the
        # MCP mount — the readonly gate's boundary-exact MCP exemption is about
        # framing vs mutation and does NOT extend to expiry). The principal is
        # passed to `_deny` so the denial row keeps real attribution.
        if principal.expires_at is not None and _expired(principal.expires_at):
            return await self._deny(
                request,
                403,
                "token_expired",
                f"This token expired on {principal.expires_at.isoformat()}. An expired "
                "token cannot rotate itself — ask an admin for a new one "
                "('nerdit token create'). Rotate tokens BEFORE they expire with "
                "'nerdit token rotate'.",
                rid,
                principal=principal,
            )

        self._auth_failures.pop(host, None)
        request.state.principal = principal
        request.state.bearer = presented
        request.state.reauth = partial(self._scoped_still_valid, presented, principal)
        await self._touch(principal, request.method)

        # Coarse role gate: readonly tokens may not perform mutating methods.
        # Fine-grained owner/admin checks stay in the routes.
        # The MCP mount is exempted boundary-exactly: an MCP POST is
        # transport framing, not a mutation — every actual mutation happens on
        # the inner loopback hop carrying the same token, where this gate + the
        # route owner/admin checks + audit all run normally. Authentication is
        # untouched (/api/mcp is NOT public); denials elsewhere are unaffected.
        if (
            principal.role == TokenRole.readonly
            and request.method not in _SAFE_METHODS
            and not is_mcp_path(path)
        ):
            return await self._deny(
                request,
                403,
                "forbidden",
                "This token is read-only and cannot perform this operation.",
                rid,
                principal=principal,
            )

        return await call_next(request)

    async def _serve_project(self, request, call_next, auth_header, headers):  # noqa: ANN001
        principal = self._link_principal(request, auth_header)
        try:
            if principal is None:
                raise delegation_denial()
            narrowed = await narrow_project_request(request, principal, headers)
        except NerditError as exc:
            return await self._deny(
                request,
                exc.status_code,
                exc.code,
                exc.message,
                request_id_of(request),
                principal=principal,
            )
        request.state.principal = narrowed
        request.state.bearer = auth_header.split(" ", 1)[1]
        # Re-checks the capability only, not the project narrowing.
        request.state.reauth = partial(_capability_still_valid, request.app, request.state.bearer)
        return await call_next(request)

    async def _scoped_principal(self, presented: str) -> Principal | None:
        """Resolve a presented token against `api_tokens` by SHA-256 hash."""
        queries = self._queries()
        if queries is None:
            return None
        row = await queries.get_api_token_by_hash(hash_token(presented))
        return None if row is None else principal_from_token(row)

    async def _scoped_still_valid(self, presented: str, accepted: Principal) -> bool:
        """Whether `presented` still resolves to `accepted`'s token and role, unexpired.

        The hash lookup skips revoked rows, and a rotation replaces the hash, so
        both fail here. No denial row, failure count or `last_used_at` stamp.
        """
        now = await self._scoped_principal(presented)
        return (
            now is not None
            and now.token_id == accepted.token_id
            and now.role == accepted.role
            and not (now.expires_at is not None and _expired(now.expires_at))
        )

    async def _legacy_still_valid(self, presented: str) -> bool:
        """Whether `presented` is still the legacy global token.

        `self.token` is set once at boot and rotating it needs a restart, which
        drops every stream anyway, so today this stays `True`.
        """
        return self.token is not None and secrets.compare_digest(
            presented.encode("utf-8", "replace"), self.token.encode("utf-8", "replace")
        )

    async def _refuse_stale_tunnel_bearer(
        self, request: Request, auth_header: str
    ) -> JSONResponse | None:
        """Close the tunnel→LOCAL-admin fall-through.

        In local mode (`self.token is None`) the branch after this one grants
        LOCAL — an **admin** principal — to anything, bearer or not. On a
        link-enabled daemon that is a real window, not a theoretical one: the
        mux validates the injected capability at `open_stream` and this
        middleware re-checks it up to `REQUEST_BODY_TIMEOUT_S` (~30 s) later
        once a chunked body has been assembled, so a capability that lapses in
        between arrives here as a `Bearer` that just failed
        `_link_principal` — and would be promoted to admin.

        Returns a 403 for that case and `None` for everything else. Public
        paths are exempt: they grant no authority, and a monitor polling
        `/api/health` must not break because a caller still carries an old
        token.
        """
        if self.token is not None:
            return None
        if getattr(request.app.state, "link_manager", None) is None:
            return None
        if _is_public(request.url.path, request.method):
            return None
        parts = auth_header.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        return await self._deny(
            request,
            403,
            "invalid_token",
            "Invalid token. Check your authentication token.",
            request_id_of(request),
        )

    @staticmethod
    def _link_principal(request: Request, auth_header: str) -> Principal | None:
        """Resolve a presented bearer against the live tunnel capability.

        Returns the synthetic node-link principal when the header carries
        exactly the capability the daemon proved on its CURRENT relay
        connection, `None` for everything else (no link manager, a
        non-`Bearer` header, any other token). `None` is not a denial — the
        caller falls through to the ordinary resolution chain.
        """
        manager = getattr(request.app.state, "link_manager", None)
        if manager is None:
            return None
        parts = auth_header.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        if not manager.validate_capability(parts[1], "submitter"):
            return None
        # The node id is the audit provenance; `status()` is a pure snapshot.
        # `LINK_TOKEN_PREFIX` marks the id as synthetic (no `api_tokens` row):
        # the quota checks charge it `[link]`'s caps (`Queries.link_caps`),
        # mirrored here so `/capabilities` reports them. getattr: test apps
        # carry no settings.
        link = getattr(getattr(request.app.state, "settings", None), "link", None)
        return Principal(
            token_id=f"{LINK_TOKEN_PREFIX}{manager.status().node_id}",
            name="node-link",
            role=TokenRole.submitter,
            max_gpus=getattr(link, "max_gpus", None),
            max_concurrent_jobs=getattr(link, "max_concurrent_jobs", None),
        )

    async def _serve_local(self, request: Request, call_next):  # noqa: ANN001, ANN202
        """Serve a token-less daemon's request as `LOCAL`, loopback Hosts only.

        A browser page on a rebound DNS name carries that name as its Host, so
        refusing non-loopback Hosts keeps it off the unauthenticated admin
        surface. Public paths stay reachable under any Host.

        A page on any other site can still send a form or no-cors POST straight
        to `127.0.0.1` (no preflight, loopback Host), and LOCAL is admin, so
        unsafe methods from a browser context that is not same-origin are
        refused with 403 `origin_forbidden`, public paths included. Clients that
        send neither `Origin` nor `Sec-Fetch-Site` (CLI, curl, the MCP loopback
        hop) are not browsers and stay LOCAL.
        """
        if request.method not in _SAFE_METHODS and _cross_site(request):
            return await self._deny(
                request,
                403,
                "origin_forbidden",
                "Origin not permitted: a daemon without [daemon].auth_token only "
                "accepts writes from loopback origins.",
                request_id_of(request),
            )
        if not _is_public(request.url.path, request.method) and not _loopback_host(request):
            return await self._deny(
                request,
                421,
                "invalid_host",
                "Host not permitted: a daemon without [daemon].auth_token "
                "only answers loopback names.",
                request_id_of(request),
            )
        request.state.principal = LOCAL
        return await call_next(request)

    async def _deny(  # noqa: PLR0913 - the envelope's fields plus the denial's principal
        self,
        request: Request,
        status_code: int,
        code: str,
        message: str,
        rid: str | None,
        *,
        principal: Principal | None = None,
        hint: str | None = None,
    ) -> JSONResponse:
        """Record the denial (best-effort) and return the envelope."""
        if principal is None:
            self._log_unattributed(status_code, code)
        await self._record_denial(request, status_code, principal)
        # Pre-route denials carry `detail` as an empty OBJECT, matching the MCP
        # transport guard's shape (mcp/server.py). Route-level NerditError
        # envelopes deliberately keep the message-string `detail` alias
        # (errors.py:_envelope) for backward compatibility.
        return JSONResponse(
            status_code=status_code,
            content=_envelope(code, message, hint=hint, request_id=rid, detail={}),
        )

    async def _record_denial(
        self, request: Request, status_code: int, principal: Principal | None
    ) -> None:
        """Record a rejected request: an audit row when attributed, the bus always.

        Auth is outermost, so AuditMiddleware never sees the requests Auth
        rejects — recording here keeps attributed denials on the record. An
        unattributed one (no principal) writes no row (F9/F70): anyone can send
        those, and each row is a serialized INSERT + commit kept 90 days. Best
        effort: an audit failure must never mask the original denial.
        """
        action, target_type, target_id = derive_action(request.method, request.url.path)
        queries = self._queries()
        if principal is None:
            # An unauthenticated caller must not choose the action or target
            # of the bus event: keep the cardinality bounded.
            action, target_type, target_id = "auth.denied", None, None
            queries = None
        # `request.state.principal` is not set yet, so the actor keys on the
        # principal this denial is about (None for `auth.denied`).
        actor_id, actor_role = actor_of(principal, request.headers)
        # One writer for both halves (row + the admin-gated `audit.*` mirror an
        # admin watching live depends on), shared with the MCP transport's
        # pre-body refusals — see `audit.record_denial`.
        await record_denial(
            queries=queries,
            bus=getattr(request.app.state, "event_bus", None),
            action=action,
            target_type=target_type,
            target_id=target_id,
            status_code=status_code,
            principal_id=principal.token_id if principal else None,
            principal_role=principal.role.value if principal else None,
            request_id=request_id_of(request),
            actor_id=actor_id,
            actor_role=actor_role,
        )

    def _log_unattributed(self, status_code: int, code: str) -> None:
        """Log an unattributed denial at INFO, once per `(status, code)` per window.

        Path, host and bearer stay out of the line; the bus event carries the rest.
        """
        now = time.monotonic()
        last = self._denial_logged.get((status_code, code))
        if last is not None and now - last < _AUTH_WINDOW_SECONDS:
            return
        self._denial_logged[(status_code, code)] = now
        logger.info(
            "Refused an unauthenticated request: %d %s (repeats unlogged for %ds)",
            status_code,
            code,
            _AUTH_WINDOW_SECONDS,
        )

    def _lockout_left(self, host: str) -> int:
        """Return the seconds before `host` may authenticate again, 0 if it may now."""
        start, count = self._auth_failures.get(host, (0.0, 0))
        left = start + _AUTH_WINDOW_SECONDS - time.monotonic()
        return math.ceil(left) if count >= AUTH_FAILURE_LIMIT and left > 0 else 0

    def _note_failure(self, host: str) -> None:
        """Count one bearer that resolved to nothing against `host`'s window."""
        now = time.monotonic()
        start, count = self._auth_failures.pop(host, (now, 0))
        if now - start >= _AUTH_WINDOW_SECONDS:
            start, count = now, 0
        self._auth_failures[host] = (start, count + 1)  # re-inserted: newest last
        if len(self._auth_failures) > _AUTH_FAILURE_SOURCES:
            del self._auth_failures[next(iter(self._auth_failures))]

    async def _touch(self, principal: Principal, method: str) -> None:
        """Throttled `last_used_at` update; skipped on safe methods.

        A per-request `UPDATE … + commit` serializes against the GPU/quota
        `BEGIN IMMEDIATE` transactions on the single shared connection, so it
        is throttled to ~60s and never fires for GET/HEAD/OPTIONS.
        """
        if method in _SAFE_METHODS or principal.token_id is None:
            return
        now = time.monotonic()
        last = self._last_touch.get(principal.token_id)
        # First touch for this token always fires; only *subsequent* touches are
        # throttled. (Comparing against a 0.0 default is wrong on a freshly
        # booted host where `monotonic()` is itself < the interval.)
        if last is not None and now - last < _TOUCH_INTERVAL_SECONDS:
            return
        self._last_touch[principal.token_id] = now
        queries = self._queries()
        if queries is None:
            return
        try:
            await queries.touch_api_token(principal.token_id)
        except Exception:
            logger.warning("Failed to update token last_used_at", exc_info=True)

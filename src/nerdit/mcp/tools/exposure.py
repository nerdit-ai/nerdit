"""Hosted-share MCP tool implementations.

The gap these close is the one a remote agent hits immediately: ``deploy_app``
returns a ``public_url`` that is a **LAN** address, which the agent — sitting on
the other side of the cloud tunnel — cannot open. ``share_service`` publishes
the same app at ``https://<name>--<slug>.<hosted-domain>/`` over the tunnel that
is already up, so the agent can finally see what it shipped.

``add_domain``/``remove_domain`` are the same gesture on a name the
operator owns: the node's own Caddy serves ``https://<domain>/`` directly, in
either proxy mode and at the root — no tunnel, no ``/<app>/`` prefix.

Thin loopback projections of ``PUT``/``DELETE /api/services/{name}/share`` and
``PUT``/``DELETE /api/services/{name}/domains/{domain}`` and the
``/api/services/{name}/hooks`` trio and the ``/api/services/{name}/schedules``
five (Invariant #3): every
refusal — entitlement, consent, link state, workload kind, label length, domain
grammar, ownership, the node's ACME policy — is decided by the daemon and
surfaces as its structured envelope. Nothing is pre-checked here, and ``access``
stays a plain ``str`` (the daemon 422s anything outside the enum) so the tool
schema never drifts from the route's.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from pydantic import Field

from nerdit.cli.client import NerditClient
from nerdit.mcp.errors import _call
from nerdit.mcp.tools._shared import IdempotencyKey
from nerdit.mcp.transport import _request_client

# Local alias: the exposure tools address an APP, never the wider
# "app, model or database" that the daemon-wide service lookup accepts — so an alias is
# not stretched. The kind gate lives on the WRITE routes only; the delete routes
# resolve and delete with no kind check, so the description attributes the
# refusal to the two writes rather than to all four tools.
ExposedApp = Annotated[
    str,
    Field(
        description="Name (or row id) of an existing deployed app — only kind "
        "'service' can be exposed: ``share_service``/``add_domain`` refuse a model "
        "or database with 422 ``*.kind_unsupported``, while the remove tools just "
        "find nothing to undo."
    ),
]


async def _share_service_impl(
    client: NerditClient,
    *,
    name: str,
    access: str = "private",
    consent: bool = False,
    hosted_only: bool | None = None,
    idempotency_key: str | None = None,
) -> Any:
    """Set an app's hosted share, auto-minting a key (the write-tool idiom)."""
    if not idempotency_key:
        idempotency_key = str(uuid.uuid4())
    return await _call(
        client.set_share(
            name,
            access=access,
            consent=consent,
            # (Lot 5) A lock request alone must not downgrade a public share.
            preserve_existing=hosted_only is not None and access == "private",
            hosted_only=hosted_only,
            idempotency_key=idempotency_key,
        )
    )


async def _unshare_service_impl(
    client: NerditClient,
    *,
    name: str,
    idempotency_key: str | None = None,
) -> Any:
    """Remove an app's hosted share, auto-minting a key. Idempotent server-side."""
    if not idempotency_key:
        idempotency_key = str(uuid.uuid4())
    return await _call(client.remove_share(name, idempotency_key=idempotency_key))


async def _add_domain_impl(
    client: NerditClient,
    *,
    name: str,
    domain: str,
    acme: bool | None = None,
    idempotency_key: str | None = None,
) -> Any:
    """Add a custom domain to an app, auto-minting a key (the write-tool idiom)."""
    if not idempotency_key:
        idempotency_key = str(uuid.uuid4())
    return await _call(client.add_domain(name, domain, acme=acme, idempotency_key=idempotency_key))


async def _remove_domain_impl(
    client: NerditClient,
    *,
    name: str,
    domain: str,
    idempotency_key: str | None = None,
) -> Any:
    """Remove a custom domain, auto-minting a key. Idempotent server-side."""
    if not idempotency_key:
        idempotency_key = str(uuid.uuid4())
    return await _call(client.remove_domain(name, domain, idempotency_key=idempotency_key))


async def _list_hooks_impl(client: NerditClient, *, name: str) -> Any:
    """List an app's inbound webhooks (read-only, no key)."""
    return await _call(client.list_hooks(name))


async def _add_hook_impl(  # noqa: PLR0913 - the route's body fields, keyword-only
    client: NerditClient,
    *,
    name: str,
    hook_name: str,
    sender: str,
    path: str,
    header: str | None = None,
    prefix: str | None = None,
    idempotency_key: str | None = None,
) -> Any:
    """Add an inbound webhook, auto-minting a key (the write-tool idiom)."""
    if not idempotency_key:
        idempotency_key = str(uuid.uuid4())
    return await _call(
        client.add_hook(
            name,
            hook_name,
            sender=sender,
            path=path,
            header=header,
            prefix=prefix,
            idempotency_key=idempotency_key,
        )
    )


async def _remove_hook_impl(
    client: NerditClient,
    *,
    name: str,
    hook_name: str,
    idempotency_key: str | None = None,
) -> Any:
    """Remove an inbound webhook, auto-minting a key. Idempotent server-side."""
    if not idempotency_key:
        idempotency_key = str(uuid.uuid4())
    return await _call(client.remove_hook(name, hook_name, idempotency_key=idempotency_key))


async def _list_schedules_impl(client: NerditClient, *, name: str) -> Any:
    """List an app's schedules (read-only, no key)."""
    return await _call(client.list_schedules(name))


async def _add_schedule_impl(  # noqa: PLR0913 - the route's body fields, keyword-only
    client: NerditClient,
    *,
    name: str,
    schedule_name: str,
    cron: str,
    path: str,
    timezone: str | None = None,
    timeout_s: int | None = None,
    idempotency_key: str | None = None,
) -> Any:
    """Add or update a schedule, auto-minting a key (the write-tool idiom)."""
    if not idempotency_key:
        idempotency_key = str(uuid.uuid4())
    return await _call(
        client.add_schedule(
            name,
            schedule_name,
            cron=cron,
            path=path,
            timezone=timezone,
            timeout_s=timeout_s,
            idempotency_key=idempotency_key,
        )
    )


async def _remove_schedule_impl(
    client: NerditClient,
    *,
    name: str,
    schedule_name: str,
    idempotency_key: str | None = None,
) -> Any:
    """Remove a schedule, auto-minting a key. Idempotent server-side."""
    if not idempotency_key:
        idempotency_key = str(uuid.uuid4())
    return await _call(client.remove_schedule(name, schedule_name, idempotency_key=idempotency_key))


async def _run_schedule_impl(
    client: NerditClient,
    *,
    name: str,
    schedule_name: str,
    idempotency_key: str | None = None,
) -> Any:
    """Start a manual run, auto-minting a key; the daemon answers 202 at once."""
    if not idempotency_key:
        idempotency_key = str(uuid.uuid4())
    return await _call(client.run_schedule(name, schedule_name, idempotency_key=idempotency_key))


async def _list_schedule_runs_impl(
    client: NerditClient, *, name: str, schedule_name: str, limit: int = 20
) -> Any:
    """A schedule's runs, newest first (read-only, no key)."""
    return await _call(client.list_schedule_runs(name, schedule_name, limit=limit))


# fmt: off
async def share_service(
        name: ExposedApp,
        access: Annotated[
            str,
            Field(
                description="Exposure mode: ``private`` (the default — only the owner of "
                "this machine's Nerdit account and the people they allow in the Nerdit "
                "App) or ``public`` (world-reachable). Any other value is refused by "
                "the daemon with a 422."
            ),
        ] = "private",
        consent: Annotated[
            bool,
            Field(
                description="Acknowledges that a public share serves the app to anyone "
                "with the URL. Read only when ``access='public'``, where ``false`` (the "
                "default) is refused unless the app carries a ``[deploy].edge_auth`` "
                "block; ignored for a private share."
            ),
        ] = False,
        hosted_only: Annotated[
            bool | None,
            Field(
                description="``true`` locks the app to its hosted URL: no local proxy "
                "route (409 ``share.hosted_only_conflict`` while a domain is bound, 409 "
                "``share.hosted_only_no_token`` if the daemon is reachable without a "
                "token). ``false`` restores the LAN routes; omitted keeps the stored "
                "lock. With ``access='private'`` a lock request keeps an existing public "
                "share."
            ),
        ] = None,
        idempotency_key: IdempotencyKey = None,
    ) -> Any:
        """Use when: you need a URL you can open (public_url is LAN-only).

        Exposes the app at ``https://<name>--<slug>.<domain>/`` via the cloud
        link. ``access='private'`` (default) opens only for the owner of this
        machine's Nerdit account, signed in to the Nerdit App, and the people they
        allow there — works on every linked node, nothing to configure.
        ``access='public'`` makes the URL world-reachable: it needs an
        account in good standing (free during the public beta; else 409
        ``share.not_entitled``) AND either a
        ``[deploy].edge_auth`` on the app or ``consent=true`` (else 409
        ``share.unprotected``) — public means public. The node must be linked
        (409 ``share.link_required``). Returns ``{access, url, state}``; ``state``
        is ``ready`` | ``link_down`` | ``not_entitled``. The same URL then appears
        in ``get_service`` / ``list_routes`` under ``public_urls`` (kind
        ``hosted``).

        ``state`` and ``origin`` answer two DIFFERENT questions and you need
        both. ``state`` is about the LINK — is the hosted path provisioned.
        ``origin`` is about the APP behind it: ``{status, answers, hint}``, where
        ``answers`` is true only while the service is running. A share can be
        ``state: ready`` with ``origin.answers: false``, and then the URL returns
        ``share.not_shared`` (the hosted resolver refuses a service with no live
        origin) — which reads exactly like "never shared". When ``answers`` is
        false, ``origin.hint`` says what to do; call ``diagnose_service``.
        """
        return await _share_service_impl(
            _request_client(),
            name=name,
            access=access,
            consent=consent,
            hosted_only=hosted_only,
            idempotency_key=idempotency_key,
        )

async def unshare_service(
        name: ExposedApp,
        idempotency_key: IdempotencyKey = None,
    ) -> Any:
        """Use when: an app should stop being reachable at its hosted URL.

        The URL stops answering on the next request (the tunnel re-reads the row
        per stream — there is no cache to wait out). Idempotent: removing a
        share that does not exist is a success returning ``removed: false``,
        never an error. The response is the removal receipt
        (``{service_name, removed}``), not a share view — read ``share_service``
        or ``get_service`` for the state of a share that still exists.
        """
        return await _unshare_service_impl(
            _request_client(),
            name=name,
            idempotency_key=idempotency_key,
        )

async def add_domain(
        name: ExposedApp,
        domain: Annotated[
            str,
            Field(
                description="Bare lowercase DNS name of at least two labels: no scheme, "
                "path, port, wildcard, IP literal or IDN/punycode. Case and one trailing "
                "dot are folded server-side, so ``App.Example.COM.`` and "
                "``app.example.com`` are one resource. A name at or under this node's own "
                "hostname, ``base_domain`` or ``extra_hostnames`` is reserved."
            ),
        ],
        acme: Annotated[
            bool | None,
            Field(
                description="Tri-state certificate policy. ``true`` = request a public "
                "ACME certificate; ``false`` = serve with this node's internal CA; omit "
                "(the default ``null``) = keep the row's stored value, ``false`` on a new "
                "domain — so a re-run never downgrades an issued certificate."
            ),
        ] = None,
        idempotency_key: IdempotencyKey = None,
    ) -> Any:
        """Serve a deployed app at a domain YOU own, from this node's own proxy (P26).

        Unlike ``share_service`` (Nerdit's domain, over the cloud tunnel), this
        is the node's embedded Caddy answering ``https://<domain>/`` directly —
        in either proxy mode, at the ROOT, so a frontend needs no ``/<app>/``
        base path. The one thing the daemon cannot do for you: point the
        domain's DNS (A/AAAA/CNAME) at this machine. By default the domain is
        served with the node's internal CA, so a client must run
        ``nerdit trust`` once. ``acme=True`` requests a public ACME
        certificate; it needs an ADMIN token (403 ``domain.acme_forbidden``,
        ``reason: acme_admin_only`` — the node has one ACME account whose rate
        limits every domain on it shares) and 409 ``domain.acme_disabled``
        unless the daemon has ``[proxy.acme].enabled``.

        Refusals:
        422 ``domain.invalid`` — the name broke exactly one grammar rule and the
        message names it (``empty``, ``whitespace``, ``not_bare``,
        ``has_port``, ``wildcard``, ``ip_literal``, ``idn``, ``single_label``,
        ``grammar``, ``reserved``); 409 ``domain.taken`` (one domain, one
        service — never silently re-pointed); 422 ``domain.kind_unsupported``
        (models and databases are not routed).

        Returns ``{domain, url, state, cert_state, created}``; ``state`` is
        ``ready`` | ``withheld`` (``withheld`` = the proxy is off, the app is
        not routed yet, or its ``[deploy].edge_auth`` secret does not resolve —
        the row is stored either way and answers once it is). ``cert_state`` is
        the orthogonal certificate fact: ``internal`` (this node's CA) |
        ``disabled`` (``acme`` asked for, ``[proxy.acme]`` off) | ``pending``
        (issuing, or failing — check ``doctor``) | ``issued`` | ``expired``.
        The URL then appears in ``get_service`` / ``list_routes`` under
        ``public_urls`` (kind ``domain``).
        """
        return await _add_domain_impl(
            _request_client(),
            name=name,
            domain=domain,
            acme=acme,
            idempotency_key=idempotency_key,
        )

async def remove_domain(
        name: ExposedApp,
        domain: Annotated[
            str,
            Field(
                description="The bound domain to unbind, case and one trailing dot folded "
                "as on add. Grammar is not ENFORCED on delete (a legacy or now-reserved "
                "binding stays removable): a name that is not bound simply removes nothing."
            ),
        ],
        idempotency_key: IdempotencyKey = None,
    ) -> Any:
        """Remove a custom domain; its route disappears on the next reconcile tick. Idempotent."""
        return await _remove_domain_impl(
            _request_client(),
            name=name,
            domain=domain,
            idempotency_key=idempotency_key,
        )

HookName = Annotated[
    str,
    Field(
        description="Webhook name: lowercase letters, digits and '-', 1-32 characters, "
        "starting with a letter (e.g. ``stripe``); maps to ``NERDIT_HOOK_<NAME>_SECRET`` "
        "and ``NERDIT_HOOK_<NAME>_URL``."
    ),
]

async def list_hooks(name: ExposedApp) -> Any:
        """List a deployed app's inbound webhooks (owner or admin only).

        Returns ``{service_name, hooks: [{name, sender, path, header, prefix,
        secret_ref, secret_key, url, created_at}]}``. ``url`` is null until the
        machine is linked, and answers only once the app is shared.
        """
        return await _list_hooks_impl(_request_client(), name=name)

async def add_hook(  # noqa: PLR0913 - one parameter per route field
        name: ExposedApp,
        hook_name: HookName,
        sender: Annotated[
            str,
            Field(
                description="Who signs the deliveries: ``stripe`` (Stripe-Signature), "
                "``github`` (X-Hub-Signature-256), ``slack`` (X-Slack-Signature), ``hmac`` "
                "(HMAC-SHA256 lowercase hex in ``header``, after ``prefix``) or ``none`` "
                "(unsigned: the URL is the only guard)."
            ),
        ],
        path: Annotated[
            str,
            Field(description="App path each delivery is POSTed to, e.g. ``/webhooks/stripe``."),
        ],
        header: Annotated[
            str | None,
            Field(description="sender ``hmac`` only (required there): the signature header."),
        ] = None,
        prefix: Annotated[
            str | None,
            Field(description="sender ``hmac`` only: text before the hex digest (``sha256=``)."),
        ] = None,
        idempotency_key: IdempotencyKey = None,
    ) -> Any:
        """Give a deployed app an inbound webhook address a provider can POST to.

        The machine verifies each delivery's signature before the app sees it,
        then POSTs the provider's headers and exact body to ``path``. No secret
        travels through this tool: the response carries ``url`` (paste it at the
        provider) and ``secret_key``; then store the provider's signing secret
        with ``set_secret(name, {secret_key: value})``. ``url`` is null until
        the machine is linked, and answers only once the app is shared.

        Refusals: 422 ``hook.invalid`` (``reason`` ``name`` or ``shape``), 422
        ``hook.kind_unsupported`` (models and databases), 409 ``hook.exists``
        (a different webhook already has that name). A replay of the same
        webhook answers ``created: false``.
        """
        return await _add_hook_impl(
            _request_client(),
            name=name,
            hook_name=hook_name,
            sender=sender,
            path=path,
            header=header,
            prefix=prefix,
            idempotency_key=idempotency_key,
        )

async def remove_hook(
        name: ExposedApp,
        hook_name: HookName,
        idempotency_key: IdempotencyKey = None,
    ) -> Any:
        """Remove an inbound webhook; its address stops answering. Idempotent.

        The signing secret stays set (remove it with ``remove_secret``). A
        webhook still declared in nerdit.toml comes back with a NEW address on
        the next deploy.
        """
        return await _remove_hook_impl(
            _request_client(),
            name=name,
            hook_name=hook_name,
            idempotency_key=idempotency_key,
        )
ScheduleName = Annotated[
    str,
    Field(
        description="Schedule name: lowercase letters, digits and '-', 1-32 characters, "
        "starting with a letter (e.g. ``morning``); the app receives it as "
        "``X-Nerdit-Schedule``."
    ),
]

async def list_schedules(name: ExposedApp) -> Any:
        """List a deployed app's schedules (owner or admin only).

        Returns ``{service_name, schedules: [{name, cron, path, timezone,
        timeout_s, next_run_at, last_run}]}``. ``next_run_at`` is the next
        occurrence within 8 days (UTC), null when none; a schedule fires only
        while the app is running and healthy. ``last_run`` is the newest run
        (``{run_id, trigger, started_at, finished_at, outcome, status_code}``).
        """
        return await _list_schedules_impl(_request_client(), name=name)

async def add_schedule(  # noqa: PLR0913 - one parameter per route field
        name: ExposedApp,
        schedule_name: ScheduleName,
        cron: Annotated[
            str,
            Field(
                description="Five fields: minute hour day-of-month month day-of-week. Digits, "
                "``*``, lists ``a,b``, ranges ``a-b``, steps ``*/n`` and ``a-b/n``; day of week "
                "0-7 (0 and 7 are Sunday); no names, no ``@daily``. At most every 5 minutes, "
                "e.g. ``0 7 * * 1-5``."
            ),
        ],
        path: Annotated[
            str,
            Field(description="App path the daemon POSTs ``{}`` to, e.g. ``/_agent/run/morning``."),
        ],
        timezone: Annotated[
            str | None,
            Field(description="IANA zone the cron reads in (default ``UTC``)."),
        ] = None,
        timeout_s: Annotated[
            int | None,
            Field(description="Seconds the call may take, 5-900 (default 300)."),
        ] = None,
        idempotency_key: IdempotencyKey = None,
    ) -> Any:
        """Have this machine POST to a deployed app's ``path`` on a timer (cron).

        Each due minute the daemon POSTs ``{}`` to the running app with headers
        ``X-Nerdit-Schedule`` (the name), ``X-Nerdit-Schedule-Run`` (the run id)
        and ``X-Nerdit-Schedule-Token``: the app must compare that token, in
        constant time, with its ``NERDIT_SCHEDULE_TOKEN`` env var and refuse a
        mismatch. Answer ``202`` and work from your own queue for long jobs.
        An answered call is never retried; a refused connection (the app still
        starting) is redialled for up to 5 minutes. No overlap (a run still out
        makes the next ``skipped_overlap``), one catch-up run after downtime
        under 24 h. Upsert by name: the same
        name with new fields updates it. At most 10 per app.

        Refusals: 422 ``schedule.cron_invalid`` / ``schedule.too_frequent`` /
        ``schedule.path_invalid`` / ``schedule.timezone_unknown`` /
        ``schedule.name_invalid`` / ``schedule.kind_unsupported``; 409
        ``schedule.limit_reached``; 409 ``schedule.restart_required`` (the app
        was launched by an older daemon: restart it once). Returns
        ``{schedule, created}``.
        """
        return await _add_schedule_impl(
            _request_client(),
            name=name,
            schedule_name=schedule_name,
            cron=cron,
            path=path,
            timezone=timezone,
            timeout_s=timeout_s,
            idempotency_key=idempotency_key,
        )

async def remove_schedule(
        name: ExposedApp,
        schedule_name: ScheduleName,
        idempotency_key: IdempotencyKey = None,
    ) -> Any:
        """Remove a schedule and its run history. Idempotent (``removed: false``).

        A schedule still declared in nerdit.toml comes back on the next deploy.
        """
        return await _remove_schedule_impl(
            _request_client(),
            name=name,
            schedule_name=schedule_name,
            idempotency_key=idempotency_key,
        )

async def run_schedule(
        name: ExposedApp,
        schedule_name: ScheduleName,
        idempotency_key: IdempotencyKey = None,
    ) -> Any:
        """Call a schedule's path now (a ``manual`` run); answers 202 at once.

        Returns ``{run_id, outcome}``: ``running``, or ``skipped_overlap`` when
        the previous run is still out. Read the result with
        ``list_schedule_runs``. Refusals: 404 ``schedule.not_found``, 409
        ``schedule.service_not_running`` (stopped, failed, degraded or
        mid-cutover), 409 ``schedule.restart_required``.
        """
        return await _run_schedule_impl(
            _request_client(),
            name=name,
            schedule_name=schedule_name,
            idempotency_key=idempotency_key,
        )

async def list_schedule_runs(
        name: ExposedApp,
        schedule_name: ScheduleName,
        limit: Annotated[int, Field(ge=1, le=50, description="Runs to return (1-50).")] = 20,
    ) -> Any:
        """A schedule's runs, newest first (50 are kept).

        Each run is ``{run_id, trigger, started_at, finished_at, outcome,
        status_code}``. ``trigger``: ``cron`` | ``manual`` | ``catchup``.
        ``outcome``: ``running``, ``accepted`` (202), ``ok`` (other 2xx),
        ``failed`` (any other status), ``timeout``, ``unreachable`` (no
        connection) or ``skipped_overlap``. The app's response body is never kept.
        """
        return await _list_schedule_runs_impl(
            _request_client(), name=name, schedule_name=schedule_name, limit=limit
        )
# fmt: on


TOOLS = (
    share_service,
    unshare_service,
    add_domain,
    remove_domain,
    list_hooks,
    add_hook,
    remove_hook,
    list_schedules,
    add_schedule,
    remove_schedule,
    run_schedule,
    list_schedule_runs,
)

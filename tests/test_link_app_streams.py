"""Test hosted app resolution against real database state and bootstrap wiring.

Only shared, launched app rows with valid labels resolve; models, databases and
other refusals all return None. Bootstrap enables resolution only with a linked
slug and known nodes_base_domain, and supplies it to every MuxContext.
Public entitlement starts false until a cloud push, preventing premature public
sharing. Stream behavior itself is covered in test_link_mux.py.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
)

from nerdit.config.settings import DaemonSettings, LinkSettings
from nerdit.core.link.apps import AppStreamResolver
from nerdit.core.link.client import AppTarget, dial_relay
from nerdit.core.link.identity import NodeIdentity
from nerdit.core.link.manager import LinkManager
from nerdit.daemon.bootstrap import build_link_manager
from nerdit.db.models import Job, JobKind, JobStatus
from tests.link_fake_relay import FIXTURE_NODE_ID, FakeRelay
from tests.test_link_manager import Clockwork, FakeClock, _RecordingMux, _settings

SLUG = "gpu-box"
DOMAIN = "nodes.test"

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


async def _jid(queries: Any, name: str) -> str:
    """Id of the live service named ``name`` — the row the route would have authorized."""
    job = await queries.get_service_by_name(name)
    assert job is not None, name
    return job.id


async def _seed_service(queries: Any, name: str, *, kind: JobKind = JobKind.service) -> Job:
    """Create a workload row of ``kind`` named ``name`` (no endpoint yet)."""
    job = Job(
        name=name,
        kind=kind,
        service_name=name,
        gpu_count=0,
        status=JobStatus.running,
        desired_state="running",
        config='{"image": "demo:latest", "port": 8000}',
    )
    return await queries.create_job(job)


async def _seed_endpoint(queries: Any, job: Job, *, active_port: int | None = None) -> int:
    endpoint = await queries.acquire_service_port(job.service_name, job.id, 8000, (14300, 14400))
    if active_port is not None:
        await queries.set_endpoint_active_port(job.service_name, active_port)
        return active_port
    return endpoint.host_port


def _resolver(queries: Any) -> AppStreamResolver:
    return AppStreamResolver(queries, node_id=FIXTURE_NODE_ID, slug=SLUG, nodes_base_domain=DOMAIN)


async def _force_share_row(db: Any, service_name: str) -> None:
    """Plant a share row the API can no longer create (PR review, P26 WP-H).

    ``set_service_share`` now inserts only ``WHERE EXISTS`` a live
    ``kind='service'`` job — that is the TOCTOU fix, pinned in
    ``tests/test_service_shares_db.py``. The resolver's own kind/job checks are
    defence in depth for rows that predate a kind change or were written by
    hand, so proving them needs a row written by hand.
    """
    await db.conn.execute(
        "INSERT INTO service_shares (service_name, access) VALUES (?, 'private')",
        (service_name,),
    )
    await db.conn.commit()


class _SpyQueries:
    """Counts every read, so "refused without a DB call" is provable."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def resolve_shared_app(self, *args: object) -> None:
        self.calls.append("share")


# ---------------------------------------------------------------------------
# 1. AppStreamResolver against a real database
# ---------------------------------------------------------------------------


async def test_a_shared_running_service_resolves_to_its_live_port_and_hosted_host(
    queries,  # noqa: ANN001
) -> None:
    """The happy path, and the D-P24-4b detail that matters.

    ``live_port`` — not ``host_port`` — is dialled: during a health-gated
    cutover the serving container is on the transient port, and handing the
    browser the reserved one would serve the generation the daemon has already
    stopped advertising.
    """
    job = await _seed_service(queries, "demo")
    await _seed_endpoint(queries, job, active_port=14999)
    await queries.set_service_share("demo", "private", job_id=await _jid(queries, "demo"))

    target = await _resolver(queries).resolve("demo", "demo--gpu-box.nodes.test")

    assert target == AppTarget("demo", 14999, "demo--gpu-box.nodes.test", job.id, "private")


async def test_the_resolver_carries_the_persisted_forward_authorization_opt_in(
    queries,  # noqa: ANN001
) -> None:
    """Read per stream from the job row, so turning it off applies at once."""
    job = await _seed_service(queries, "demo")
    await _seed_endpoint(queries, job)
    await queries.set_service_share("demo", "private", job_id=job.id)
    resolver = _resolver(queries)
    assert (
        await resolver.resolve("demo", "demo--gpu-box.nodes.test")
    ).forward_authorization is False

    for stored, expected in (("true", True), ('"true"', False), ("1", False), ("false", False)):
        await queries.update_job_config(job.id, f'{{"forward_authorization": {stored}}}')
        target = await resolver.resolve("demo", "demo--gpu-box.nodes.test")
        assert target is not None
        assert target.forward_authorization is expected, stored

    # A malformed blob degrades to "not opted in" rather than refusing the stream.
    await queries.update_job_config(job.id, "{not json")
    target = await resolver.resolve("demo", "demo--gpu-box.nodes.test")
    assert target is not None
    assert target.forward_authorization is False


async def test_an_ordinary_endpoint_resolves_to_its_reserved_port(queries) -> None:  # noqa: ANN001
    job = await _seed_service(queries, "demo")
    reserved = await _seed_endpoint(queries, job)
    await queries.set_service_share("demo", "public", job_id=await _jid(queries, "demo"))

    target = await _resolver(queries).resolve("demo", "demo--gpu-box.nodes.test")

    assert target is not None
    assert target.port == reserved


async def test_a_service_without_a_share_row_is_refused(queries) -> None:  # noqa: ANN001
    """The fail-closed default: a deployed, running, routed app is NOT exposed
    through the tunnel until somebody shares it."""
    job = await _seed_service(queries, "demo")
    await _seed_endpoint(queries, job)

    assert await _resolver(queries).resolve("demo", "demo--gpu-box.nodes.test") is None


async def test_an_unshare_closes_the_path_on_the_next_resolve(queries) -> None:  # noqa: ANN001
    """D-P26-H1: no cache, no TTL, no invalidation protocol."""
    job = await _seed_service(queries, "demo")
    await _seed_endpoint(queries, job)
    await queries.set_service_share("demo", "private", job_id=await _jid(queries, "demo"))
    resolver = _resolver(queries)
    assert await resolver.resolve("demo", "demo--gpu-box.nodes.test") is not None

    await queries.delete_service_share("demo")

    assert await resolver.resolve("demo", "demo--gpu-box.nodes.test") is None


@pytest.mark.parametrize("kind", [JobKind.model, JobKind.database])
async def test_a_model_or_database_is_refused_even_with_a_share_row(
    db,  # noqa: ANN001
    queries,  # noqa: ANN001
    kind: JobKind,
) -> None:
    """Defence in depth: the share route refuses to write such a row at all
    (422 ``share.kind_unsupported``) and the upsert refuses too, so reaching
    this branch means the row predates a kind change or was written by hand —
    hence the hand-written row. It still must not serve: models and databases
    have no HTTP app semantics on the hosted path."""
    job = await _seed_service(queries, "demo", kind=kind)
    await _seed_endpoint(queries, job)
    await _force_share_row(db, "demo")

    assert await _resolver(queries).resolve("demo", "demo--gpu-box.nodes.test") is None


async def test_a_share_row_without_a_job_row_is_refused(db, queries) -> None:  # noqa: ANN001
    """An orphan row can no longer be created through the API — the upsert's
    ``WHERE EXISTS`` is what closed that window — but the resolver must still
    refuse one, because a stale row is precisely the state that would expose a
    later app deployed under the same name."""
    await _force_share_row(db, "ghost")

    assert await _resolver(queries).resolve("ghost", "ghost--gpu-box.nodes.test") is None


async def test_a_shared_service_with_no_endpoint_is_refused(queries) -> None:  # noqa: ANN001
    """Shared but never launched: there is no port to dial, and the answer is
    the same 404 as every other refusal."""
    await _seed_service(queries, "demo")
    await queries.set_service_share("demo", "private", job_id=await _jid(queries, "demo"))

    assert await _resolver(queries).resolve("demo", "demo--gpu-box.nodes.test") is None


@pytest.mark.parametrize(
    "value",
    ["A.b", "x" * 64, "--x", "-demo", "demo-", "demo/../etc", "", "de mo", "DEMO"],
)
async def test_a_malformed_name_is_refused_without_touching_the_database(value: str) -> None:
    """The cheap gate runs first — the header value is attacker-chosen input.

    Counted, not assumed: a spy whose every method appends to a list proves the
    resolver returned before any read.
    """
    spy = _SpyQueries()

    assert (
        await AppStreamResolver(
            spy, node_id=FIXTURE_NODE_ID, slug=SLUG, nodes_base_domain=DOMAIN
        ).resolve(value, "demo--gpu-box.nodes.test")
        is None
    )
    assert spy.calls == []


async def test_a_well_formed_name_does_reach_the_share_read() -> None:
    """The falsifier for the test above: the gate is a filter, not a wall."""
    spy = _SpyQueries()

    assert (
        await AppStreamResolver(
            spy, node_id=FIXTURE_NODE_ID, slug=SLUG, nodes_base_domain=DOMAIN
        ).resolve("demo", "demo--gpu-box.nodes.test")
        is None
    )
    assert spy.calls == ["share"]


async def test_the_resolver_never_logs_the_requested_name_when_it_is_malformed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A rejected value is unbounded, unvalidated, attacker-chosen input; it is
    the one thing this module must not echo into the log."""
    caplog.set_level(logging.DEBUG, logger="nerdit.link.apps")
    spy = _SpyQueries()

    await AppStreamResolver(
        spy, node_id=FIXTURE_NODE_ID, slug=SLUG, nodes_base_domain=DOMAIN
    ).resolve("SECRETVALUE/../x", "demo--gpu-box.nodes.test")

    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert logged
    assert "SECRETVALUE" not in logged


# ---------------------------------------------------------------------------
# 2. bootstrap wiring
# ---------------------------------------------------------------------------


def _boot_settings(link: LinkSettings, tmp_path: object) -> SimpleNamespace:
    return SimpleNamespace(
        link=link,
        data_dir=str(tmp_path),
        daemon=DaemonSettings(host="127.0.0.1", port=9321),
    )


def _linked(**kw: object) -> LinkSettings:
    return LinkSettings(
        enabled=True,
        relay_url="wss://relay.example.test/link",
        node_id=FIXTURE_NODE_ID,
        slug=SLUG,
        **kw,  # type: ignore[arg-type]
    )


async def test_a_linked_node_with_a_known_domain_gets_a_working_resolver(
    tmp_path,  # noqa: ANN001
    queries,  # noqa: ANN001
) -> None:
    """Wiring proved end to end, not by attribute-peeking: the callable the
    bootstrap installed is driven against the real database."""
    job = await _seed_service(queries, "demo")
    await _seed_endpoint(queries, job, active_port=14998)
    await queries.set_service_share("demo", "private", job_id=await _jid(queries, "demo"))
    settings = _boot_settings(_linked(nodes_base_domain=DOMAIN), tmp_path)

    manager = await build_link_manager(settings, AsyncMock(), queries=queries)  # type: ignore[arg-type]

    assert manager is not None
    resolve = manager._resolve_app
    assert resolve is not None
    assert await resolve("demo", f"demo--{SLUG}.{DOMAIN}", None, None) == AppTarget(
        "demo", 14998, f"demo--{SLUG}.{DOMAIN}", job.id, "private"
    )
    assert await resolve("other", f"other--{SLUG}.{DOMAIN}", None, None) is None


async def test_a_node_without_a_known_domain_serves_no_app_stream(
    tmp_path,  # noqa: ANN001
    queries,  # noqa: ANN001
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The pre-P26 linked node: it has a slug but has never learned the cloud's
    base domain, so there is no authority to rewrite ``Host`` to. The tunnel
    still serves the daemon API; app streams are 404 (fail-closed)."""
    caplog.set_level(logging.INFO, logger="nerdit.daemon.bootstrap")
    settings = _boot_settings(_linked(), tmp_path)

    manager = await build_link_manager(settings, AsyncMock(), queries=queries)  # type: ignore[arg-type]

    assert manager is not None
    assert manager._resolve_app is not None
    assert await manager._resolve_app("demo", "demo--gpu-box.nodes.test", None, None) is None


async def test_without_queries_the_resolver_is_never_installed(tmp_path) -> None:  # noqa: ANN001
    """The default call shape (every pre-P26 caller and test) stays inert."""
    settings = _boot_settings(_linked(nodes_base_domain=DOMAIN), tmp_path)

    manager = await build_link_manager(settings, AsyncMock())  # type: ignore[arg-type]

    assert manager is not None
    assert manager._resolve_app is None


async def test_bootstrap_wires_a_hook_gate_only_with_queries_and_a_secret_resolver(
    tmp_path,  # noqa: ANN001
    queries,  # noqa: ANN001
) -> None:
    """Both seams or no gate (every hook stream 404s); the gate installed is
    driven against the real database, not attribute-peeked."""
    job = await _seed_service(queries, "demo")
    outcome, hook = await queries.add_hook(
        "demo",
        job_id=job.id,
        name="ping",
        sender="none",
        path="/hook",
        header=None,
        prefix=None,
        secret_ref=None,
    )
    assert outcome == "inserted" and hook is not None
    settings = _boot_settings(_linked(nodes_base_domain=DOMAIN), tmp_path)

    def no_secret(service: str, project_id: str | None, ref: str) -> str | None:
        return None

    without_secret = await build_link_manager(settings, AsyncMock(), queries=queries)  # type: ignore[arg-type]
    without_queries = await build_link_manager(settings, AsyncMock(), resolve_secret=no_secret)  # type: ignore[arg-type]
    assert without_secret is not None and without_secret._admit_hook is None
    assert without_queries is not None and without_queries._admit_hook is None

    manager = await build_link_manager(
        settings,
        AsyncMock(),
        queries=queries,
        resolve_secret=no_secret,  # type: ignore[arg-type]
    )
    assert manager is not None and manager._admit_hook is not None
    admitted = await manager._admit_hook(hook.hook_id, "demo", [], b"{}")
    assert not isinstance(admitted, int)
    assert (admitted.name, admitted.path) == ("ping", "/hook")
    assert await manager._admit_hook(hook.hook_id, "other", [], b"{}") == 404


# ---------------------------------------------------------------------------
# 3. manager seam — MuxContext and LinkStatus
# ---------------------------------------------------------------------------


@pytest.fixture
def identity() -> NodeIdentity:
    raw = Ed25519PrivateKey.generate().private_bytes(
        Encoding.Raw, PrivateFormat.Raw, NoEncryption()
    )
    return NodeIdentity(base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii"))


async def test_every_mux_context_carries_the_resolver(identity: NodeIdentity) -> None:
    """The manager is the only thing that builds a ``MuxContext``; if the
    resolver did not ride along, the share table would be invisible to the mux
    and every hosted URL would 404 while the daemon reported it as ready."""
    _RecordingMux.instances = []
    clock = FakeClock()
    clockwork = Clockwork(clock)

    async def resolve(
        name: str, authority: str | None, job_id: str | None, access: str | None
    ) -> AppTarget | None:  # pragma: no cover - identity only
        return None

    async def admit(*_: Any) -> int:  # pragma: no cover - identity only
        return 404

    async with FakeRelay(verifier=identity.verifier, clock=clock) as relay:
        manager = LinkManager(
            _settings(),
            identity,
            node_id=FIXTURE_NODE_ID,
            node_name="dev-node",
            daemon_version="0.1.0",
            loopback_base_url="http://127.0.0.1:9321",
            connector=lambda: dial_relay(relay.url),
            mux_factory=_RecordingMux,
            resolve_app=resolve,
            admit_hook=admit,
            clock=clock,
            sleep=clockwork.sleep,
            monotonic=clock.monotonic,
            rng=lambda: 0.5,
        )
        try:
            await manager.start()
            deadline = 2000
            while manager.status().state != "connected" and deadline:
                await asyncio.sleep(0.001)
                deadline -= 1

            assert len(_RecordingMux.instances) == 1
            assert _RecordingMux.instances[0].ctx.resolve_app is resolve
            assert _RecordingMux.instances[0].ctx.admit_hook is admit
        finally:
            await manager.stop()


def test_hosted_public_entitlement_is_false_until_the_cloud_pushes(
    identity: NodeIdentity,
) -> None:
    """Boot state is the fail-closed one (S5, P32 D-P32-3).

    Nothing is persisted, so a fresh manager — and every restart — projects
    ``False`` and ``PUT share access=public`` refuses until the cloud asserts
    over the tunnel. The push itself is pinned in ``tests/test_link_manager.py``
    and ``tests/test_link_entitlement_route.py``; what is pinned HERE is that
    the seam's default never drifted open.
    """
    manager = LinkManager(
        _settings(),
        identity,
        node_id=FIXTURE_NODE_ID,
        node_name="dev-node",
        daemon_version="0.1.0",
        loopback_base_url="http://127.0.0.1:9321",
    )

    assert manager.status().hosted_public_entitled is False
    assert manager.status().hosted_public_entitled_at is None


async def test_explicit_legacy_nondefault_port_is_preserved(queries):
    job = await _seed_service(queries, "demo")
    await _seed_endpoint(queries, job)
    await queries.set_service_share("demo", "private", job_id=job.id)
    resolver = AppStreamResolver(
        queries, node_id=FIXTURE_NODE_ID, slug=SLUG, nodes_base_domain="nodes.localhost:8000"
    )
    authority = "demo--gpu-box.nodes.localhost:8000"
    target = await resolver.resolve("demo", authority)
    assert target is not None and target.host == authority
    assert await resolver.resolve("demo", "demo--gpu-box.nodes.localhost:8001") is None


@pytest.mark.parametrize(
    "authority",
    [
        "user@demo--gpu-box.nodes.test",
        "user:pass@demo--gpu-box.nodes.test",
        "demo--gpu-box.nodes.test:bad",
        "demo--gpu-box.nodes.test:65536",
        "demo--gpu-box.nodes.test:0",
        "demo--gpu-box.nodes.test:",
        "demo--gpu-box.nodes.test/path",
        "demo--gpu-box.nodes.test?query=x",
        "demo--gpu-box.nodes.test#fragment",
        "demo--gpu-box.nodes.test\n",
    ],
)
async def test_malformed_authority_is_refused_before_database(authority):
    spy = _SpyQueries()
    resolver = AppStreamResolver(spy, node_id=FIXTURE_NODE_ID, slug=SLUG, nodes_base_domain=DOMAIN)
    assert await resolver.resolve("demo", authority) is None
    assert spy.calls == []


async def test_legacy_audience_only_blocks_stale_public_cache_after_downgrade(queries):
    job = await _seed_service(queries, "demo")
    await _seed_endpoint(queries, job)
    await queries.set_service_share("demo", "public", job_id=job.id)
    resolver = _resolver(queries)
    authority = "demo--gpu-box.nodes.test"
    assert await resolver.resolve("demo", authority, None, "public") is not None
    await queries.set_service_share("demo", "private", job_id=job.id)
    assert await resolver.resolve("demo", authority, None, "public") is None
    owner = await resolver.resolve("demo", authority, None, "private")
    assert owner is not None and owner.job_id == job.id and owner.access == "private"


@pytest.mark.parametrize("desired", ["stopped", "failed", "cancelled", "completed"])
async def test_terminal_intent_cannot_route_a_retained_endpoint(queries, desired):
    job = await _seed_service(queries, "demo")
    await _seed_endpoint(queries, job, active_port=14999)
    await queries.set_service_share("demo", "public", job_id=job.id)
    await queries.set_desired_state(job.id, desired)
    assert (
        await _resolver(queries).resolve("demo", "demo--gpu-box.nodes.test", job.id, "public")
        is None
    )


async def test_restarting_blue_remains_available_during_cutover(queries):
    job = await _seed_service(queries, "demo")
    await _seed_endpoint(queries, job, active_port=14999)
    await queries.set_service_share("demo", "public", job_id=job.id)
    await queries.update_job_status(job.id, JobStatus.restarting)
    target = await _resolver(queries).resolve("demo", "demo--gpu-box.nodes.test", job.id, "public")
    assert target is not None and target.port == 14999


_LAUNCHED = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
_CRASHED = datetime(2026, 1, 1, 12, 0, 30, tzinfo=UTC)


@pytest.mark.parametrize("active_port", [None, 14999])
async def test_crash_backoff_is_not_routed_to_the_freed_port(queries, active_port):
    """F11/F81: during backoff no container holds the port a local process could bind."""
    job = await _seed_service(queries, "demo")
    await _seed_endpoint(queries, job, active_port=active_port)
    await queries.set_service_share("demo", "public", job_id=job.id)
    resolver = _resolver(queries)
    authority = "demo--gpu-box.nodes.test"
    await queries.update_job_status(job.id, JobStatus.running, started_at=_LAUNCHED)
    # A redeploy or restart keeps the launched container serving under `restarting`.
    await queries.update_job_status(job.id, JobStatus.restarting)
    assert await resolver.resolve("demo", authority, job.id, "public") is not None
    # The crash path stamps the exit after the launch, then backs off.
    await queries.record_service_exit(job.id, _CRASHED)
    assert await resolver.resolve("demo", authority, job.id, "public") is None
    await queries.update_job_status(job.id, JobStatus.failed)
    assert await resolver.resolve("demo", authority, job.id, "public") is None


@pytest.mark.parametrize("crashed", [False, True])
async def test_redeploy_routes_only_a_serving_old_container(queries, crashed):
    """F11/F81: a redeploy keeps `last_exit_at`, so one issued in crash backoff stays unrouted."""
    job = await _seed_service(queries, "demo")
    await _seed_endpoint(queries, job)
    await queries.set_service_share("demo", "public", job_id=job.id)
    await queries.update_job_status(job.id, JobStatus.running, started_at=_LAUNCHED)
    if crashed:
        await queries.record_service_exit(job.id, _CRASHED)
        await queries.update_job_status(job.id, JobStatus.restarting)
    assert await queries.update_service_config_guarded(
        job.id,
        job.config,
        expect_max_version=0,
        status=JobStatus.restarting,
        desired_state="running",
    )
    target = await _resolver(queries).resolve("demo", "demo--gpu-box.nodes.test", job.id, "public")
    routes = {r.service_name for r in await queries.list_active_service_routes()}
    assert (target is None) is crashed
    assert ("demo" in routes) is not crashed

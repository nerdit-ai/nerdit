"""App schedules: the cron matcher, DST, and the runner's fire-or-skip rules."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import pytest

from nerdit.core.eventlog import EventRecorder, set_recorder
from nerdit.core.schedules import (
    RUN_HEADER,
    SCHEDULE_HEADER,
    TOKEN_HEADER,
    ScheduleRunner,
    ScheduleSpecError,
    ensure_schedule_token,
    load_schedule_token,
    minute_key,
    next_run,
    occurrences,
    parse_cron,
    parse_timezone,
)
from nerdit.core.secrets import SCHEDULE_TOKEN_SCOPE, SecretManager
from nerdit.db.models import Job, JobKind, JobStatus

PARIS = ZoneInfo("Europe/Paris")


# --- the matcher --------------------------------------------------------------


@pytest.mark.parametrize(
    ("expr", "field", "expected"),
    [
        ("*/5 * * * *", "minutes", set(range(0, 60, 5))),
        ("0,30 * * * *", "minutes", {0, 30}),
        ("10-20/5 * * * *", "minutes", {10, 15, 20}),
        ("0 9-17 * * *", "hours", set(range(9, 18))),
        ("0 0 1,15 * *", "days", {1, 15}),
        ("0 0 * 1-3,12 *", "months", {1, 2, 3, 12}),
        ("0 0 * * 1-5", "weekdays", {1, 2, 3, 4, 5}),
        ("0 0 * * 7", "weekdays", {0}),  # 7 and 0 are both Sunday
        ("0 0 * * 0,7", "weekdays", {0}),
        ("59 23 31 12 6", "minutes", {59}),  # every upper bound
    ],
)
def test_cron_fields_parse(expr: str, field: str, expected: set[int]) -> None:
    assert getattr(parse_cron(expr), field) == expected


@pytest.mark.parametrize(
    ("expr", "code"),
    [
        ("* * * * *", "schedule.too_frequent"),
        ("*/4 * * * *", "schedule.too_frequent"),
        ("0,4 * * * *", "schedule.too_frequent"),
        # 23:58 then 00:00 the next day: the midnight wrap counts.
        ("0,58 0,23 * * *", "schedule.too_frequent"),
        ("60 * * * *", "schedule.cron_invalid"),
        ("0 24 * * *", "schedule.cron_invalid"),
        ("0 0 0 * *", "schedule.cron_invalid"),
        ("0 0 32 * *", "schedule.cron_invalid"),
        ("0 0 * 13 *", "schedule.cron_invalid"),
        ("0 0 * * 8", "schedule.cron_invalid"),
        ("0 0 * * MON", "schedule.cron_invalid"),
        ("@daily", "schedule.cron_invalid"),
        ("0 0 * *", "schedule.cron_invalid"),
        ("0 0 * * * *", "schedule.cron_invalid"),
        ("5/10 * * * *", "schedule.cron_invalid"),  # `a/n`: only */n and a-b/n
        ("20-10 * * * *", "schedule.cron_invalid"),
        ("*/0 * * * *", "schedule.cron_invalid"),
        ("0 0 * * 1,", "schedule.cron_invalid"),
        ("0\t0 * * *", "schedule.cron_invalid"),
        ("０ 0 * * *", "schedule.cron_invalid"),  # a Unicode digit
        (None, "schedule.cron_invalid"),
    ],
)
def test_refused_expressions_carry_their_code_and_no_value(expr: object, code: str) -> None:
    with pytest.raises(ScheduleSpecError) as caught:
        parse_cron(expr)
    assert caught.value.code == code
    if isinstance(expr, str) and expr.strip():
        assert expr not in str(caught.value)


def test_the_five_minute_floor_admits_every_five_minutes() -> None:
    parse_cron("*/5 * * * *")
    parse_cron("0,5 * * * *")
    parse_cron("55 23 * * *")


def test_day_of_month_or_day_of_week_when_both_are_restricted() -> None:
    """Standard cron: both restricted is OR; one starting with '*' leaves only the other."""
    both = parse_cron("0 9 1 * 1")
    monday_2nd = datetime(2026, 11, 2, 9, 0)  # a Monday
    sunday_1st = datetime(2026, 11, 1, 9, 0)  # a Sunday, the 1st
    tuesday_3rd = datetime(2026, 11, 3, 9, 0)
    assert both.matches(monday_2nd) and both.matches(sunday_1st)
    assert not both.matches(tuesday_3rd)
    assert parse_cron("0 9 * * 1").matches(monday_2nd)
    assert not parse_cron("0 9 * * 1").matches(sunday_1st)
    assert not parse_cron("0 9 1 * *").matches(monday_2nd)
    # A stepped '*' field is not "restricted": odd days AND Mondays.
    stepped = parse_cron("0 9 */2 * 1")
    assert not stepped.matches(monday_2nd)
    assert stepped.matches(datetime(2026, 11, 9, 9, 0))  # Monday the 9th


def test_timezone_names() -> None:
    assert parse_timezone("UTC") is UTC
    assert parse_timezone("Europe/Paris") == PARIS
    for bad in ("utc", "Nope/Nowhere", "../etc/passwd", "/etc/localtime", "", None, "a" * 70):
        with pytest.raises(ScheduleSpecError) as caught:
            parse_timezone(bad)
        assert caught.value.code == "schedule.timezone_unknown"
        assert not bad or str(bad) not in str(caught.value)


def _brute(expr: str, tz: ZoneInfo, start: datetime, end: datetime) -> list[datetime]:
    cron, out, t = parse_cron(expr), [], start
    while t < end:
        if cron.matches(t.astimezone(tz)):
            out.append(t)
        t += timedelta(minutes=1)
    return out


@pytest.mark.parametrize(
    "expr",
    ["*/5 * * * *", "30 2 * * *", "0 7 * * 1-5", "15 1-3 25 10 *", "0 0 1 * 0", "*/20 2 * * *"],
)
@pytest.mark.parametrize(
    "start", [datetime(2026, 3, 27, tzinfo=UTC), datetime(2026, 10, 23, tzinfo=UTC)]
)
def test_occurrences_equal_a_minute_by_minute_scan_across_dst(expr: str, start: datetime) -> None:
    end = start + timedelta(days=4)
    assert list(occurrences(parse_cron(expr), PARIS, start, end)) == _brute(expr, PARIS, start, end)


def test_spring_forward_skips_the_missing_local_hour() -> None:
    """2026-03-29 02:00 CET jumps to 03:00 CEST: a 02:30 schedule does not run that day."""
    cron = parse_cron("30 2 * * *")
    day = datetime(2026, 3, 28, 23, 0, tzinfo=UTC)  # 00:00 CET on the 29th
    assert list(occurrences(cron, PARIS, day, day + timedelta(hours=24))) == []
    assert next_run("30 2 * * *", "Europe/Paris", day) == datetime(2026, 3, 30, 0, 30, tzinfo=UTC)


def test_fall_back_repeats_the_hour_with_one_minute_key() -> None:
    """2026-10-25 03:00 CEST falls back to 02:00 CET: two UTC instants, one local key."""
    cron = parse_cron("30 2 * * *")
    day = datetime(2026, 10, 24, 22, 0, tzinfo=UTC)
    both = list(occurrences(cron, PARIS, day, day + timedelta(hours=24)))
    assert both == [
        datetime(2026, 10, 25, 0, 30, tzinfo=UTC),
        datetime(2026, 10, 25, 1, 30, tzinfo=UTC),
    ]
    assert {minute_key(t, PARIS) for t in both} == {"2026-10-25T02:30"}


def test_next_run_is_null_beyond_eight_days() -> None:
    now = datetime(2026, 11, 10, 12, 0, tzinfo=UTC)
    assert next_run("0 0 1 1 *", "UTC", now) is None
    assert next_run("0 12 * * *", "UTC", now) == datetime(2026, 11, 11, 12, 0, tzinfo=UTC)


# --- the runner ---------------------------------------------------------------


class _Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class _App:
    """A MockTransport handler recording requests; `reply` decides the answer."""

    def __init__(self, reply=None) -> None:  # noqa: ANN001
        self.requests: list[httpx.Request] = []
        self.reply = reply or (lambda request: httpx.Response(202))

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        result = self.reply(request)
        return await result if asyncio.iscoroutine(result) else result


async def _service(queries, status: JobStatus = JobStatus.running) -> Job:  # noqa: ANN001
    job = await queries.create_job(
        Job(
            name="digest",
            kind=JobKind.service,
            service_name="digest",
            gpu_count=0,
            status=status,
            desired_state="running",
            config="{}",
        )
    )
    await queries.acquire_service_port("digest", job.id, 8000, (9400, 9499))
    return job


async def _schedule(queries, job: Job, cron: str = "*/5 * * * *", **over) -> str:  # noqa: ANN001, ANN003
    spec = {"cron": cron, "path": "/_agent/run", "timezone": "UTC", "timeout_s": 300} | over
    outcome, row = await queries.add_schedule("digest", job_id=job.id, name="daily", spec=spec)
    assert outcome == "inserted" and row is not None
    return row.schedule_id


async def _set_floor(queries, schedule_id: str, minute: str | None) -> None:  # noqa: ANN001
    await queries._db.conn.execute(
        "UPDATE schedules SET last_fired_minute = ? WHERE schedule_id = ?", (minute, schedule_id)
    )
    await queries._db.conn.commit()


async def _runs(queries, schedule_id: str) -> list[tuple[str, str, int | None]]:  # noqa: ANN001
    return [
        (r.trigger, r.outcome, r.status_code)
        for r in reversed(await queries.list_schedule_runs(schedule_id, 50))
    ]


def _runner(queries, store, app: _App, clock: _Clock, **kw) -> ScheduleRunner:  # noqa: ANN001, ANN003
    client = httpx.AsyncClient(transport=httpx.MockTransport(app), follow_redirects=False)
    return ScheduleRunner(queries, store, client=client, clock=clock, **kw)


async def _settle(runner: ScheduleRunner) -> None:
    await asyncio.gather(*list(runner._tasks))


@pytest.fixture(autouse=True)
def _no_redial(monkeypatch) -> None:  # noqa: ANN001
    """No redial unless the test is about it."""
    monkeypatch.setattr("nerdit.core.schedules.CONNECT_WAIT_S", 0)
    monkeypatch.setattr("nerdit.core.schedules.CONNECT_RETRY_S", 0)


@pytest.fixture
def store(tmp_path) -> SecretManager:  # noqa: ANN001
    return SecretManager(tmp_path / "secrets")


async def test_a_due_minute_fires_once_across_ticks_with_the_three_headers(queries, store):  # noqa: ANN001
    job = await _service(queries)
    sid = await _schedule(queries, job)
    await _set_floor(queries, sid, "2026-11-10T09:55")
    token = ensure_schedule_token(store, job.id)
    app, clock = _App(), _Clock(datetime(2026, 11, 10, 10, 0, 5, tzinfo=UTC))
    runner = _runner(queries, store, app, clock)

    for second in (5, 35):  # two ticks inside the due minute
        clock.now = clock.now.replace(second=second)
        await runner.tick()
        await _settle(runner)
    clock.now = datetime(2026, 11, 10, 10, 2, tzinfo=UTC)  # not due
    await runner.tick()

    assert len(app.requests) == 1
    request = app.requests[0]
    port = (await queries.get_service_endpoint("digest")).host_port
    assert str(request.url) == f"http://127.0.0.1:{port}/_agent/run"
    assert request.method == "POST" and json.loads(request.content) == {}
    assert request.headers[SCHEDULE_HEADER] == "daily"
    assert request.headers[TOKEN_HEADER] == token
    [run] = await queries.list_schedule_runs(sid, 50)
    assert request.headers[RUN_HEADER] == run.run_id
    assert (run.trigger, run.outcome, run.status_code) == ("cron", "accepted", 202)
    await runner.aclose()


async def test_overlap_records_skipped_overlap_and_calls_nothing(queries, store):  # noqa: ANN001
    job = await _service(queries)
    sid = await _schedule(queries, job)
    await _set_floor(queries, sid, "2026-11-10T09:55")
    ensure_schedule_token(store, job.id)
    release = asyncio.Event()

    async def slow(request: httpx.Request) -> httpx.Response:
        await release.wait()
        return httpx.Response(200)

    app, clock = _App(slow), _Clock(datetime(2026, 11, 10, 10, 0, tzinfo=UTC))
    runner = _runner(queries, store, app, clock)
    await runner.tick()
    await asyncio.sleep(0)
    clock.now = datetime(2026, 11, 10, 10, 5, tzinfo=UTC)
    await runner.tick()
    release.set()
    await _settle(runner)

    assert len(app.requests) == 1
    assert await _runs(queries, sid) == [("cron", "ok", 200), ("cron", "skipped_overlap", None)]
    await runner.aclose()


async def test_one_catchup_after_downtime_never_a_burst(queries, store):  # noqa: ANN001
    job = await _service(queries)
    sid = await _schedule(queries, job)
    await _set_floor(queries, sid, "2026-11-10T07:00")
    ensure_schedule_token(store, job.id)
    app = _App()
    clock = _Clock(datetime(2026, 11, 10, 10, 2, 30, tzinfo=UTC))  # 3 h later, not due now
    runner = _runner(queries, store, app, clock)  # a fresh process: nothing judged yet

    await runner.tick()
    await _settle(runner)
    await runner.tick()  # same minute again
    await _settle(runner)

    assert len(app.requests) == 1
    assert await _runs(queries, sid) == [("catchup", "accepted", 202)]
    [schedule] = await queries.list_schedules("digest")
    assert schedule.last_fired_minute == "2026-11-10T10:00"  # the missed occurrence
    await runner.aclose()


async def test_a_missed_occurrence_older_than_24_hours_is_not_caught_up(queries, store):  # noqa: ANN001
    job = await _service(queries)
    sid = await _schedule(queries, job, cron="0 7 9 11 *")
    await _set_floor(queries, sid, "2026-11-08T07:00")
    ensure_schedule_token(store, job.id)
    app = _App()
    # The only missed occurrence (11-09 07:00) is 24.5 hours old.
    runner = _runner(queries, store, app, _Clock(datetime(2026, 11, 10, 7, 30, tzinfo=UTC)))
    await runner.tick()
    assert app.requests == [] and await _runs(queries, sid) == []
    await runner.aclose()


async def test_a_service_back_from_downtime_gets_its_catchup(queries, store):  # noqa: ANN001
    """Stopped: nothing called, nothing recorded; once running again, one catch-up."""
    job = await _service(queries)
    sid = await _schedule(queries, job)
    await _set_floor(queries, sid, "2026-11-10T09:55")
    ensure_schedule_token(store, job.id)
    app, clock = _App(), _Clock(datetime(2026, 11, 10, 10, 0, tzinfo=UTC))
    runner = _runner(queries, store, app, clock)
    for status in (JobStatus.degraded, JobStatus.stopped, JobStatus.failed):
        await queries.update_job_status(job.id, status)
        await runner.tick()
        clock.now += timedelta(minutes=5)
    assert app.requests == [] and await _runs(queries, sid) == []

    await queries.update_job_status(job.id, JobStatus.running)
    clock.now += timedelta(minutes=2)  # 10:17, not due
    await runner.tick()
    await _settle(runner)
    assert await _runs(queries, sid) == [("catchup", "accepted", 202)]
    await runner.aclose()


async def test_mid_cutover_and_missing_token_call_nothing(queries, store):  # noqa: ANN001
    job = await _service(queries)
    sid = await _schedule(queries, job)
    await _set_floor(queries, sid, "2026-11-10T09:55")
    app, clock = _App(), _Clock(datetime(2026, 11, 10, 10, 0, tzinfo=UTC))
    no_token = _runner(queries, store, app, clock)
    await no_token.tick()
    ensure_schedule_token(store, job.id)
    cutover = _runner(queries, store, app, clock, cutover_active=lambda job_id: True)
    await cutover.tick()
    assert app.requests == [] and await _runs(queries, sid) == []
    await no_token.aclose()
    await cutover.aclose()


async def test_the_token_goes_only_to_a_container_that_is_up(queries, store):  # noqa: ANN001
    """A `running` row whose container died may have lost its port to another process."""
    job = await _service(queries)
    sid = await _schedule(queries, job)
    ensure_schedule_token(store, job.id)
    app, clock = _App(), _Clock(datetime(2026, 11, 10, 10, 0, tzinfo=UTC))
    states: dict[str, str | None] = {"c1": "exited"}

    async def status(container_id: str) -> str | None:
        return states[container_id]  # an unknown id raises, like a silent runtime

    runner = _runner(queries, store, app, clock, container_status=status)
    await runner.run_now(await _fireable(queries, "daily"))  # no container id on the row
    await queries.update_job_status(job.id, JobStatus.running, container_id="c1")
    await runner.run_now(await _fireable(queries, "daily"))  # exited
    await queries.update_job_status(job.id, JobStatus.running, container_id="gone")
    await runner.run_now(await _fireable(queries, "daily"))  # the runtime cannot answer
    await _settle(runner)
    assert app.requests == []
    assert await _runs(queries, sid) == [("manual", "unreachable", None)] * 3

    states["c1"] = "running"
    await queries.update_job_status(job.id, JobStatus.running, container_id="c1")
    await runner.run_now(await _fireable(queries, "daily"))
    await _settle(runner)
    assert len(app.requests) == 1
    await runner.aclose()


async def test_a_refused_call_is_redialled_until_the_container_is_back(queries, store, monkeypatch):  # noqa: ANN001
    """After a machine wake the row reads `running` before its container is restarted."""
    monkeypatch.setattr("nerdit.core.schedules.CONNECT_WAIT_S", 60)
    job = await _service(queries)
    sid = await _schedule(queries, job)
    await _set_floor(queries, sid, "2026-11-10T09:55")
    ensure_schedule_token(store, job.id)
    await queries.update_job_status(job.id, JobStatus.running, container_id="old")
    app, clock = _App(), _Clock(datetime(2026, 11, 10, 10, 0, tzinfo=UTC))
    asked: list[str] = []

    async def status(container_id: str) -> str | None:
        asked.append(container_id)
        if len(asked) == 3:  # the reconciler relaunches the app under a new container
            await queries.update_job_status(job.id, JobStatus.running, container_id="new")
        return "running" if container_id == "new" else "exited"

    runner = _runner(queries, store, app, clock, container_status=status)
    await runner.tick()
    await _settle(runner)
    assert asked[-1] == "new" and len(app.requests) == 1
    assert await _runs(queries, sid) == [("cron", "accepted", 202)]
    await runner.aclose()


async def test_fall_back_hour_fires_once(queries, store):  # noqa: ANN001
    job = await _service(queries)
    sid = await _schedule(queries, job, cron="30 2 * * *", timezone="Europe/Paris")
    await _set_floor(queries, sid, "2026-10-24T02:30")
    ensure_schedule_token(store, job.id)
    app, clock = _App(), _Clock(datetime(2026, 10, 25, 0, 30, tzinfo=UTC))
    runner = _runner(queries, store, app, clock)
    for _ in range(4 * 60):  # every minute through both 02:xx hours and beyond
        await runner.tick()
        await _settle(runner)
        clock.now += timedelta(minutes=1)
    assert await _runs(queries, sid) == [("cron", "accepted", 202)]
    await runner.aclose()


@pytest.mark.parametrize(
    ("reply", "outcome", "status"),
    [
        (lambda r: httpx.Response(202), "accepted", 202),
        (lambda r: httpx.Response(204), "ok", 204),
        (lambda r: httpx.Response(500, text="secret-body"), "failed", 500),
        (lambda r: httpx.Response(302, headers={"location": "http://evil.test/"}), "failed", 302),
        (lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")), "unreachable", None),
        (lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("slow")), "timeout", None),
        (lambda r: (_ for _ in ()).throw(httpx.RemoteProtocolError("bye")), "failed", None),
        # Not an httpx.HTTPError: the row still settles, never stuck `running`.
        (lambda r: (_ for _ in ()).throw(httpx.InvalidURL("odd")), "failed", None),
    ],
)
async def test_outcomes_and_the_failure_event_carry_no_token(
    queries,
    store,
    caplog,
    reply,
    outcome,
    status,  # noqa: ANN001
):
    job = await _service(queries)
    sid = await _schedule(queries, job)
    token = ensure_schedule_token(store, job.id)
    set_recorder(EventRecorder(queries))
    caplog.set_level(logging.DEBUG)
    try:
        app = _App(reply)
        runner = _runner(queries, store, app, _Clock(datetime(2026, 11, 10, 10, 0, tzinfo=UTC)))
        [schedule] = await queries.list_schedules("digest")
        started = await runner.run_now(await _fireable(queries, schedule.name))
        assert started is not None and started[1] == "running"
        await _settle(runner)
        await runner.aclose()
    finally:
        set_recorder(None)

    assert len(app.requests) == 1  # a redirect is never followed
    assert await _runs(queries, sid) == [("manual", outcome, status)]
    cursor = await queries._db.conn.execute("SELECT type, reason, data FROM events")
    events = [tuple(r) for r in await cursor.fetchall()]
    if outcome in ("failed", "timeout", "unreachable"):
        assert events == [
            (
                "schedule.run_failed",
                outcome,
                json.dumps({"schedule": "daily", "trigger": "manual", "status_code": status}),
            )
        ] or [e[:2] for e in events] == [("schedule.run_failed", outcome)]
    else:
        assert events == []
    dump = json.dumps(events) + caplog.text
    cursor = await queries._db.conn.execute("SELECT * FROM schedule_runs")
    dump += json.dumps([list(r) for r in await cursor.fetchall()])
    assert token not in dump and "secret-body" not in dump


async def _fireable(queries, name: str):  # noqa: ANN001, ANN202
    return next(c for c in await queries.list_fireable_schedules() if c.name == name)


async def test_a_deadline_is_a_timeout(queries, store):  # noqa: ANN001
    job = await _service(queries)
    sid = await _schedule(queries, job, timeout_s=5)
    ensure_schedule_token(store, job.id)

    async def hang(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(60)
        return httpx.Response(200)

    runner = _runner(queries, store, _App(hang), _Clock(datetime.now(UTC)))
    cand = (await _fireable(queries, "daily")).model_copy(update={"timeout_s": 0.05})
    await runner.run_now(cand)
    await _settle(runner)
    assert await _runs(queries, sid) == [("manual", "timeout", None)]
    await runner.aclose()


async def test_the_call_waits_timeout_s_not_httpx_default(queries, store):  # noqa: ANN001
    job = await _service(queries)
    await _schedule(queries, job, timeout_s=300)
    ensure_schedule_token(store, job.id)
    app = _App(lambda r: httpx.Response(200))
    runner = _runner(queries, store, app, _Clock(datetime.now(UTC)))
    await runner.run_now(await _fireable(queries, "daily"))
    await _settle(runner)
    await runner.aclose()
    assert app.requests[0].extensions["timeout"]["read"] == 300


async def test_start_settles_runs_left_running_by_a_previous_process(queries, store):  # noqa: ANN001
    job = await _service(queries)
    sid = await _schedule(queries, job)
    assert await queries.begin_schedule_run(sid, "digest", "manual", minute=None)
    runner = _runner(queries, store, _App(), _Clock(datetime.now(UTC)))
    await runner.start()
    assert await _runs(queries, sid) == [("manual", "failed", None)]
    await runner.aclose()


async def test_runs_are_capped_at_fifty_per_schedule(queries):  # noqa: ANN001
    job = await _service(queries)
    sid = await _schedule(queries, job)
    for _ in range(55):
        run_id, _outcome = await queries.begin_schedule_run(sid, "digest", "manual", minute=None)
        await queries.finish_schedule_run(run_id, "ok", 200)
    assert len(await queries.list_schedule_runs(sid, 100)) == 50


def test_the_token_is_stored_encrypted_and_minted_once(store, tmp_path) -> None:  # noqa: ANN001
    first = ensure_schedule_token(store, "job-1")
    assert len(first) == 64 and ensure_schedule_token(store, "job-1") == first
    assert ensure_schedule_token(store, "job-2") != first
    assert load_schedule_token(store, "job-1") == first
    raw = b"".join(p.read_bytes() for p in (tmp_path / "secrets").iterdir())
    assert first.encode() not in raw
    assert (tmp_path / "secrets" / f"{SCHEDULE_TOKEN_SCOPE}.enc").is_file()

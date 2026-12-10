# Run work on a timer

Read this when the app must do something at fixed times: a daily digest, an hourly sync, a nightly cleanup.

A schedule is a timed `POST` from this machine to a route of the running app;
the app does the work. There is no "run this command" cron. A schedule needs
no link and no share: the daemon calls the app's port directly.

## nerdit.toml

```toml
[deploy]
name = "digest"
port = 8000
start = "uvicorn main:app --host 0.0.0.0 --port 8000"
health = "/health"

[schedules.daily]
cron = "0 7 * * 1-5"        # minute hour day-of-month month day-of-week
path = "/_agent/run/daily"
timezone = "Europe/Paris"   # IANA name; default "UTC"
timeout_s = 300             # 5..900; default 300
```

- **Cron:** digits, `*`, lists `1,15`, ranges `1-5`, steps `*/n` and `a-b/n`;
  day of week 0-7 (0 and 7 are Sunday). No names (`MON`), no `@daily`. At most
  one run every 5 minutes; at most 10 schedules per app.
- **Name:** lowercase letters, digits and `-`, 1-32 characters, starting with
  a letter.
- Each deploy upserts the declared schedules by name and never removes one it
  does not declare. `[schedules]` is for a single-app `nerdit.toml`; for a
  service of a `[project]`, call `add_schedule` on its label.

## What the app receives

`POST <path>` with body `{}` and three headers: `X-Nerdit-Schedule` (the
name), `X-Nerdit-Schedule-Run` (a run id) and `X-Nerdit-Schedule-Token`.

The handler must:

1. **Check the token.** Compare `X-Nerdit-Schedule-Token` with the
   `NERDIT_SCHEDULE_TOKEN` environment variable in constant time and refuse a
   mismatch. Refuse everyone when the variable is unset. Other containers on
   the machine can reach the app's port, so the caller's address proves
   nothing.
2. **Answer 202 at once** and do the work in the background or from a queue.
   A call that takes longer than `timeout_s` is recorded as `timeout`.
3. **Be idempotent on the run id.** Insert it into a table whose primary key
   it is; a second delivery of the same id does nothing.
4. **Not overlap itself.** The daemon never sends a run while the previous
   call is still out, but after a 202 that call is over: guard the worker.

```python
import hmac, os, threading
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request

app = FastAPI()
busy = threading.Lock()

@app.post("/_agent/run/daily", status_code=202)
def run_daily(request: Request, background: BackgroundTasks):
    expected = os.environ.get("NERDIT_SCHEDULE_TOKEN", "")
    given = request.headers.get("x-nerdit-schedule-token", "")
    if not expected or not hmac.compare_digest(expected.encode(), given.encode()):
        raise HTTPException(status_code=403)
    run_id = request.headers.get("x-nerdit-schedule-run", "")
    if not busy.acquire(blocking=False):
        return {"skipped": run_id}
    # record run_id first (unique key); on a duplicate, release and return
    background.add_task(work, run_id)   # work() releases `busy` when done
    return {"accepted": run_id}
```

## Calls in order

1. Deploy the app (see `app`), then `wait_for_service(name)`.
2. `list_schedules(name)`: each schedule with `next_run_at` and its last run.
3. `run_schedule(name, schedule_name)`: a `manual` run now; it answers at
   once with `{run_id, outcome}`.
4. `list_schedule_runs(name, schedule_name)`: outcomes, newest first.

Without a `nerdit.toml` table: `add_schedule(name, schedule_name, cron, path,
timezone, timeout_s)`; `remove_schedule` deletes one (drop its table too, or
the next deploy brings it back). Shell: `nerdit schedules add | list | run |
runs | rm`.

## Outcomes and failures

| `outcome` | Meaning |
|---|---|
| `accepted` | The app answered 202: it took the work |
| `ok` | Any other 2xx |
| `failed` | Any other status (`status_code` says which) |
| `timeout` | No answer within `timeout_s` |
| `unreachable` | Nothing listened on the port for 5 minutes |
| `skipped_overlap` | The previous run was still out |
| `running` | In flight |

`trigger` is `cron`, `manual` or `catchup`. Nerdit records only the HTTP
answer, never the body: the job's real result belongs in the app (a `runs`
table, a status page). A failed run emits a `schedule.run_failed` event.

A call the app answered is never retried; a refused connection (the app
still starting) is redialled for up to 5 minutes. Nothing fires while the app is stopped, unhealthy or
mid-cutover; when it comes back, an occurrence missed in the last 24 hours
fires once as `catchup`.

Refusals: `422 schedule.cron_invalid`, `schedule.too_frequent`,
`schedule.path_invalid`, `schedule.timezone_unknown`, `schedule.name_invalid`;
`409 schedule.limit_reached`; `409 schedule.service_not_running`;
`409 schedule.restart_required` (the app was launched before it had a token:
`restart_service(name)` once). A failing `[schedules.*]` table refuses the
deploy with `422 deploy.invalid_schedules`.

For a job that asks a model about each item, read `ai-job`.

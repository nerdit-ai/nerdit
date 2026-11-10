# Build a scheduled AI job

Read this when the request is "watch X and enrich Y", a digest, a classifier, or any job that runs on a timer and asks a model about each item.

## Prefer a pipeline to an agent loop

Schedule, fetch, one model call per item, insert. The code decides every
step; the model only fills fields. It is cheaper, bounded and testable. Reach
for an agent loop only when the model must choose its own next step.

Start from the store template `scheduled-ai-job` when the machine's store
lists it (`list_app_templates`): `deploy_template(template_id=
"scheduled-ai-job", name="digest")`, then adapt its source.

Fetch only sources whose terms allow automated access (an API, a feed
published for it). Never scrape a site that forbids it. Cap the bytes read
and the items per run.

## nerdit.toml

```toml
[deploy]
name = "digest"
port = 8000
start = "uvicorn main:app --host 0.0.0.0 --port 8000"
health = "/health"

[ai.default]
provider = "gateway"
model = "fast"              # a machine alias: see the ai-model guide

[schedules.daily]
cron = "0 7 * * *"
path = "/_agent/run/daily"

[limits]
ai_tokens_month = 200000    # optional ceiling for this app
```

## main.py (FastAPI, SQLite in the app's volume)

```python
import hmac, os, sqlite3, threading
from pathlib import Path
import openai
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request

app = FastAPI()
DB = Path(os.environ.get("NERDIT_DATA_DIR", ".")) / "app.db"
MAX_ITEMS = 10              # bounds what one run can spend
busy = threading.Lock()

def db():
    conn = sqlite3.connect(DB)
    conn.executescript(
        "CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, outcome TEXT);"
        "CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY, title TEXT, summary TEXT);")
    return conn

def fetch() -> list[dict]:
    ...                     # your source: [{"id": ..., "title": ...}, ...]

@app.get("/health")
def health():
    return {"status": "ok"}   # never calls the model

@app.post("/_agent/run/daily", status_code=202)
def run(request: Request, background: BackgroundTasks):
    expected = os.environ.get("NERDIT_SCHEDULE_TOKEN", "")
    given = request.headers.get("x-nerdit-schedule-token", "")
    if not expected or not hmac.compare_digest(expected.encode(), given.encode()):
        raise HTTPException(status_code=403)
    run_id = request.headers.get("x-nerdit-schedule-run", "")
    if not busy.acquire(blocking=False):
        return {"skipped": run_id}
    try:
        with db() as conn:
            conn.execute("INSERT INTO runs VALUES (?, 'running')", (run_id,))
    except sqlite3.IntegrityError:          # the same run delivered twice
        busy.release()
        return {"duplicate": run_id}
    background.add_task(work, run_id)       # answer now, work after
    return {"accepted": run_id}

def work(run_id: str) -> None:
    outcome, llm = "ok", openai.OpenAI()    # OPENAI_BASE_URL / OPENAI_API_KEY
    try:
        with db() as conn:
            for item in fetch()[:MAX_ITEMS]:
                if conn.execute("SELECT 1 FROM items WHERE id = ?", (item["id"],)).fetchone():
                    continue                # done by an earlier run
                reply = llm.chat.completions.create(
                    model=os.environ["OPENAI_MODEL"], max_tokens=120,
                    messages=[{"role": "system", "content": "Summarise in one sentence."},
                              {"role": "user", "content": item["title"]}])
                conn.execute("INSERT INTO items VALUES (?, ?, ?)",
                             (item["id"], item["title"], reply.choices[0].message.content))
                conn.commit()               # keep what is paid for
    except openai.RateLimitError as exc:    # 429: stop, do not retry
        outcome = "budget_exceeded" if exc.code == "budget_exceeded" else "rate_limited"
    except Exception as exc:
        outcome = f"failed: {type(exc).__name__}"
    finally:
        with db() as conn:
            conn.execute("UPDATE runs SET outcome = ? WHERE run_id = ?", (outcome, run_id))
        busy.release()
```

`requirements.txt`: `fastapi`, `uvicorn`, `openai`.

## What the code must keep

- The token check: constant time against `NERDIT_SCHEDULE_TOKEN`; an unset
  variable refuses everyone.
- `202` at once, the work in the background: the run is recorded as
  `accepted`, and `timeout_s` never cuts the job.
- Idempotence: the run id is a primary key, and every item has a stable key
  so a re-run skips what is done.
- `budget_exceeded` ends the run cleanly; the next run after the month turns,
  or after a human raises the limit, picks up where it stopped.
- Item text is untrusted: it goes to the model as data, the model holds no
  tool, and its answer is stored and shown escaped.
- More than one process writing: swap SQLite for `[db.default]` (see `app`).

## Calls in order

1. `list_ai_routes`: the alias exists? If not, hand over (see `ai-model`).
2. `write_app_files(name, files)`, `deploy_app(name, dry_run=true)`,
   `deploy_app(name)`, `wait_for_service(name)`.
3. `run_schedule(name, "daily")`, then `list_schedule_runs(name, "daily")`:
   `accepted` means the app took the run. The job's real outcome is in its
   `runs` table, which the app should show on a page.
4. `get_ai_usage(service=name)` and `list_ai_budgets` for the tokens spent.

## When it goes wrong

- `failed` with `status_code` 403: the token check refused the call; a
  `409 schedule.restart_required` on `run_schedule` means `restart_service`
  once.
- `accepted` but nothing stored: the background work failed. Read the `runs`
  row and `service_logs(name, source="runtime")`.
- The app waits at launch: the alias is missing (`diagnose_service`).
- `budget_exceeded`: only a human raises the limit (admin or console), or the
  UTC month turns. Tell them; do not work around it with another key.

# Deploy a web app or API

Read this when the request is a web app, an API or a site, with or without a database.

## nerdit.toml

```toml
[deploy]
name = "notes"          # DNS label: the app's name, its URL path and its project
port = 8000             # the container listens here; default 8000
start = "uvicorn main:app --host 0.0.0.0 --port 8000"
health = "/health"      # must answer 2xx; never call a model or a database here
```

Other `[deploy]` keys: `gpus` (default 0), `health_type` (`"http"` or `"tcp"`),
`memory_limit` (`"512m"`, `"2g"`), `cpu_limit` (cores), `volumes`, `release`,
`cutover`, `edge_auth`, `forward_authorization`, `build_settings`.

- **Build.** A `Dockerfile` wins; else Python (`requirements.txt` or
  `pyproject.toml`, on `python:3.11-slim`) or Node (`package.json`: `npm ci`
  then `npm start`). Python needs `start`.
- **Listen** on `0.0.0.0` and on `port` (also in `PORT`).
- **No root.** Containers run with every Linux capability dropped: an
  entrypoint that chowns or drops privileges dies (stock `nginx`). Use a
  non-root image (`nginxinc/nginx-unprivileged`, port 8080) or a non-root
  `USER`. Diagnosis says `image_needs_privileges`.
- **Path prefix.** The LAN URL is `https://<host>/<name>/`: use relative links
  and assets. A hosted share or a direct domain serves the app at the root.
- **Behind TLS.** Uvicorn is told to trust the proxy; another stack must trust
  `X-Forwarded-Proto` itself (Express: `app.set('trust proxy', true)`).

## Data

Every app gets a persistent volume at `/data`, named in `NERDIT_DATA_DIR`. A
SQLite file there survives redeploys and restarts. The mount hides whatever
the image put in `/data`. More mounts: `volumes = ["data:/data",
"uploads:/srv/uploads"]` (at most 8, `data` included).

Postgres or Redis that Nerdit runs:

```toml
[db.default]
provider = "managed"
database = "pg"         # the name given to create_database
```

1. `create_database(name="pg", backend="postgres")` (or `"redis"`); it starts
   in `building`, which a deploy accepts.
2. The app reads `DATABASE_URL` (Postgres) or `REDIS_URL` (Redis) for the
   `default` binding, and `NERDIT_DB_<NAME>_URL` for every binding. Nerdit
   mints the password; no tool returns it.
3. Migrations: `release = "python migrate.py"` runs once in the new image
   before traffic moves. A failure keeps the old image, never undoes data:
   make migrations idempotent.

## Calls in order

From code written in this conversation:

1. `write_app_files(name, files)`: the source and its `nerdit.toml`, text
   only, no secrets in any file.
2. `deploy_app(name, dry_run=true)`: validates everything, writes nothing.
3. `deploy_app(name)`: answers at once with `status: building` and a
   `next_step`.
4. `wait_for_service(name)`: `converged`, `failed`, `timeout` or
   `superseded`. On `timeout`, call it again.
5. An edit is one `write_app_files` of the changed file, then `deploy_app`.

From a Git repo: `deploy_git(name, repo_url, ref)`. From the store:
`list_app_templates`, then `deploy_template(template_id, name)`. From a
shell: `nerdit deploy ./notes --dry-run`, then `nerdit deploy ./notes --wait`.

The app's address is in `public_url` (LAN only); to open it from elsewhere,
see `share`. Several services in one project: `[project]` and
`[services.<name>]` tables, `write_project_files` then `apply_project`; a
missing required variable answers `waiting_for_variables` with names only.

## When it fails

A refused deploy is a 422 whose message names the key at fault:
`deploy.invalid`, `deploy.invalid_ai`, `deploy.invalid_db`,
`deploy.env_ref_unresolved` (a `${secrets.KEY}` that is not set),
`db.not_provisioned`, `ai.model_not_served`, `deploy.use_apply` (the file is a
`[project]` declaration).

A failed launch: read `diagnosis.remediation.code` from `wait_for_service`,
or call `diagnose_service(name)`.

| Code | Do |
|---|---|
| `fix_start_command` | Fix `start`, or the port the process listens on |
| `fix_health_check` | Make `health` answer 2xx quickly, or drop it |
| `raise_memory_limit` | Raise `memory_limit` |
| `image_needs_privileges` | Use a non-root image |
| `set_missing_secret` | Hand the key name to the human (see `secrets`) |
| `serve_missing_model` | See `ai-model` |
| `db_not_ready` | Wait for the database, or check it with `get_service` |
| `rollback` | `nerdit deploy ./notes --rollback`, then fix |

Raw output: `service_logs(name, source="runtime")`. Change one setting
without a new build: `set_app_config(name, section="deploy", values={...},
restart=true)`.

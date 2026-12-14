# Changelog

All notable changes to Nerdit are recorded here.

## Unreleased

## 0.10.2 (2026-12-14)

- **A private share of an app you deleted and redeployed under the same name
  now says why it cannot work.** A deleted app's `<app>--<machine>` address is
  never given to another app, and only public shares get a new address. The
  private share used to stay "pending" with no URL, forever. It is now refused
  with `share.name_retired`: deploy the app under a new name, share that one,
  and recreate its access rules.
- **The `share.ready` event says whether the address is ready.** Its data now
  carries `state` (`ready`, `pending`, `link_down` or `not_entitled`), the same
  value the share command shows.
- **The model picker shows OpenRouter's whole catalog.** It showed only 20
  Anthropic models, because the machine sent Anthropic-specific headers to
  every provider. Anthropic's own list is no longer cut at 20 either.
- **A token with the `submitter` role can deploy from GitHub only the
  repository its app already uses.** The console's "All repositories" option
  lets the machine's GitHub access cover every repository of your account. Such
  a token is now refused for any other repository
  (`deploy.github_installation_repo`). An admin token, the console and your own
  agents connected through Nerdit can still use any repository you granted.

## 0.10.1 (2026-12-10)

- **Remote access is ready to carry many more requests at once.** A machine
  reached through its Nerdit address can now accept up to 256 requests at the
  same time instead of 16. It limits the memory held by request bodies
  (256 MiB in all, 16 MiB per request as before) rather than the number of
  requests. Nothing changes for you yet: the hosted service still allows 8 at
  a time per machine, and pages that load many files stop queueing only once
  it raises that limit, which needs no further update of the machine.
- **Schedules no longer miss a run because the application was still
  starting.** When the application does not accept the connection yet, as in
  the minutes after a hosted machine wakes, the machine tries again every
  5 seconds for up to 5 minutes before it records the run as `unreachable`. A
  call the application answered is still never sent twice.
- **You can delete, from the hosted console, a project that was created on the
  machine itself.** Such a project was refused there with "forbidden", and
  only `nerdit projects delete` on the machine worked. The account that owns
  the machine can now delete it from the console's project page. The machine's
  own dashboard opened through the console, and AI agents connected through
  Nerdit, still cannot: use the console or the machine's command line.

## 0.10.0 (2026-11-10)

Applications can now run on a timetable and carry a monthly AI token limit,
and an AI agent connected to the machine finds built-in guides on how to build
on it. This release also hardens the machine in many places, and several
defaults change: read "Before you update" below, above all if your
applications use a local model, if you reach the machine from another computer
with the CLI, or if several people share it.

### Applications that work on their own

- **Schedules.** An application can be called on a timetable. Declare
  `[schedules.<name>]` in a single-app `nerdit.toml` (a five-field `cron`, at
  most every 5 minutes, a `path`, an optional `timezone`) or use
  `nerdit schedules add|list|rm|run|runs`; agents have the matching MCP tools.
  At each occurrence the machine sends a POST to the application's own port
  with a token, which the application compares with its
  `NERDIT_SCHEDULE_TOKEN` environment variable. Nothing is sent while the
  application is down or unhealthy, and one missed occurrence from the last
  24 hours is sent when it comes back. Runs never overlap and are not retried.
  Up to 10 schedules per application; the last 50 runs are kept and a failed
  run appears in the event feed.
- **A monthly AI token limit per application.** Set
  `[limits] ai_tokens_month = N` in a single-app `nerdit.toml`, or use
  `nerdit ai budget list|set|rm`. Once the application has used that many
  tokens through the machine's AI gateway in a calendar month (UTC), its AI
  calls are answered `429 budget_exceeded` until the month turns. Nothing is
  limited by default; `[ai_gateway].default_tokens_month` sets a limit for
  every application without its own. Raising or removing a limit takes an
  admin token or the hosted console; any other token, an agent's included, can
  only lower it. The event feed reports 80 % and 100 %. This is not a spending
  guarantee: a binding with `provider = "api"`, or a provider key the
  application holds itself, does not go through the gateway and is not counted.
- **Guides for AI agents.** Eight short guides ship with the machine (`index`,
  `app`, `ai-model`, `scheduled-job`, `webhook`, `ai-job`, `secrets`, `share`),
  written for this version's `nerdit.toml` and tools. An agent reads them with
  the MCP tools `list_guides` and `get_guide`; a person with
  `nerdit guides list|show` or `GET /api/guides`. The MCP server now tells a
  connecting agent to start with the index guide and never to ask for a secret
  value.

### Before you update

These changes can stop an application, a command or the machine itself from
working as before.

- **Applications that use a local model.** An application bound with
  `[ai.*] provider = "ollama"` now reaches its model through the AI gateway
  with a key of its own, and model ports are no longer open to other
  containers. After the update, restart each such application once
  (`nerdit services restart <app>`). The gateway serves the OpenAI `/v1`
  routes only: an application that calls Ollama's own `/api/*` routes must
  switch to `/v1`, or you set `[models].direct_bridge_access = true` and
  restart the machine's service to keep the old behaviour.
- **A machine without a token that the network can reach no longer starts.**
  This is a machine with no `[daemon].auth_token` whose `[daemon].host` is not
  a loopback address, or with `[proxy].dashboard_apex` on. Create a token with
  `nerdit init --auth-token-only` (as the service user) and restart, or bind
  to `127.0.0.1` and turn `dashboard_apex` off, or set
  `[daemon].allow_unauthenticated_exposure = true`. The refusal message is in
  `journalctl -u nerdit.service`. An empty `auth_token = ""` line is refused
  too: delete it or set a real value. A machine without a token no longer
  creates tokens (`409 token.auth_token_required`) and refuses writes sent by
  a web page from another site.
- **The CLI no longer sends its token over plain http to another computer.**
  Reconnect with `nerdit connect https://<host>:<port> --ca-file <ca.crt>`, or
  accept the risk with `nerdit connect <host> --insecure-http`. `nerdit init`
  now binds new machines to `127.0.0.1`; a `[daemon].host` you already set is
  kept.
- **`[client].auth_token` now also applies to the local machine.** The CLI and
  `nerdit mcp` run with that token's rights instead of admin. Remove the line,
  or put the admin token there, to stay admin locally.
- **`nerdit link <code>` is refused**, because the code was visible to other
  users of the computer. Use `nerdit link --code`, which asks for it without
  showing it or reads it from standard input. If you typed a code on the
  command line, create a new one.
- **`/api/docs` and `/redoc` are removed.** Load `/api/openapi.json` in any
  OpenAPI viewer. The dashboard can no longer be shown inside a frame.
- **Data folders become private.** The data and upload folders are set to
  owner-only access at every start, and the database file with them. The
  machine refuses to start when one of the two folders belongs to another user
  or is a shared folder such as `/tmp`, and refuses a secrets key file or a
  database file that is a symbolic link: point the setting at the real file.
- **Builds started with a token that is not admin** no longer use the
  machine's registry logins, so an application built on a private base image
  fails at its next build. Its Dockerfile may no longer use a BuildKit cache
  mount (`RUN --mount=type=cache`), a custom `# syntax=` frontend, or another
  application's image as a base, and such a token can no longer run another
  application's built image.
- **A shared secret that the machine uses itself is no longer handed to
  applications.** This covers a shared key named by an AI gateway alias, a
  notification target or a git token. An application that refers to one no
  longer starts: its status reads `restarting` and `nerdit logs <app>` gives
  the reason. Give it a key of its own and redeploy.
- **Start and release commands that look like they contain a credential are
  refused** (`--token=…`, `password=…`, `scheme://user:pass@`), and so is an
  `[ai.*].base_url` that carries a username, a password or a query string. An
  application saved with one is refused at its next deploy or settings change
  until the value is fixed or cleared
  (`nerdit config app set <app> deploy release=null start=null`).
- **Restarting counts against a token's quota.** A restart, redeploy or
  rollback of a stopped application is now checked against its owner's
  `max_concurrent_jobs` and `max_gpus`. A token already over its limit cannot
  restart anything until it is back under, and an application whose owner
  token was revoked keeps running but can no longer be restarted or
  redeployed: an admin deletes it and deploys it again.
- **Git addresses with a port.** A clone address on a port other than 443 now
  needs a `host:port` entry in `[git].allowed_hosts`, and a malformed entry
  there stops the configuration from loading.
- **Applications behind a non-standard Docker network.** Applications now
  trust forwarded headers only from the address in `[models].bridge_host`. With
  a custom Docker bridge address, rootless Docker or Docker Desktop, an
  application may produce `http://` links or loop on an https redirect: set
  `bridge_host` to the real gateway address, or set `FORWARDED_ALLOW_IPS` in
  the application's environment.
- **An application bound to a database another token owns** waits at start
  until an admin removes the binding and adds it again
  (`nerdit config app set <app> db <name>=null`, then the binding). A binding
  now stays attached to the exact database it was made for, so a database
  deleted and recreated under the same name is not handed over silently.
- **On a system install, containers can no longer reach the cloud metadata
  address** (`169.254.169.254`), and this applies to every Docker container on
  the computer, not only Nerdit's. Run the installer or `nerdit update` with
  `NERDIT_EGRESS=open` to skip it; the choice is not remembered.
- **AMD graphics cards.** An application using one now sees only its own
  device and runs under a system-call filter. Set
  `[containers].rocm_seccomp_profile = "unconfined"` to go back.

### New limits

- **AI gateway.** One application may run 16 AI requests at once
  (`[ai_gateway].max_in_flight_per_service`, 64 for the whole machine); beyond
  that it gets `503 gateway_busy` at once. A streamed answer is cut after 10
  minutes (`stream_timeout_s`). A token limited to one application or project
  can no longer create or change an alias, an alias belongs to the token that
  created it, and a token that is not admin can only point an alias at a local
  server or a provider in `[ai_gateway].allowed_provider_hosts` (setting it
  replaces the default list, so repeat the defaults you still need).
- **Requests and live streams.** A request that changes something is limited
  to 16 MiB, file uploads aside. A token may hold 8 live streams of each kind
  (events, logs), and every stream ends after 55 minutes or as soon as its
  token is revoked;
  `nerdit events --follow` resumes by itself. An address that sends 20 wrong
  tokens in a minute gets `429` for the rest of that minute, and a request
  with two `Authorization` headers gets `400`.
- **Deploys.** A build stops after 30 minutes
  (`[services].build_timeout_s`). A ZIP may unpack to 4 times the upload limit
  and 50 000 files at most, and a deploy is refused when the disk does not
  have room for it (`409 deploy.insufficient_disk`). An application holds at
  most 16 direct domains and 16 webhooks.
- **Application logs.** Stored output lines have the application's known
  secret values replaced by `***`, are cut at 2 KiB, and each application
  keeps its newest 10 000 lines (`[retention].job_log_max_lines`, `0` for no
  limit). Older lines are removed at the first write after the update.
- **Memory and CPU ceilings.** `[containers].max_memory_limit` and
  `max_cpu_limit` let you cap what any application may ask for,
  `[link].max_gpus` and `[link].max_concurrent_jobs` what remote access may
  run, and `[proxy].submitter_domain_suffixes` which domains a token that is
  not admin may bind. All are unset by default.
- **Names.** A token that is not admin can no longer create a name containing
  `--`. A deleted application's name stays reserved for its owner while its
  data folder remains (`--purge secrets,data` releases it), and writing files
  to an agent workspace now reserves its name.

### Security hardening

No action is needed for these.

- The proxy's management interface moved from a local network port to a
  private socket in the data folder, so other users of the computer can no
  longer change routes. A configuration that sets `[proxy].admin_addr`
  explicitly keeps its port, and `nerdit doctor` warns about it.
- The address of an application that crashed no longer reaches whatever else
  takes over its port while it waits to restart: the address answers empty
  until the application is back.
- Settings read with a token that is not admin no longer show local paths, and
  show web addresses cut down to their host, since a webhook address often
  carries its own credential.
- Automatic redeploys from git run with the rights of the application's owner
  instead of admin.
- The audit log records the person behind a request made from the hosted
  console. Requests refused for a missing or wrong token no longer fill the
  audit log.
- A volume backup skips links and special files instead of following them, so
  an application's database container cannot slip the machine's own files into
  it.
- The link to Nerdit Cloud no longer follows redirects and bounds what the
  other side can make the machine hold in memory.
- Local traffic (the CLI, the MCP server, the proxy's management calls) no
  longer goes through a proxy set in the environment.
- Secrets and link codes stay off the command line: a bare `--env KEY` reads
  the value from the CLI's own environment.
- `sudo nerdit uninstall` deletes a system install's data as the service user,
  refuses a symbolic link in its way, and says so, with exit code 1, when
  something is left on disk.
- Release bundles are built from a locked, hash-checked dependency list, and
  the installer leaves the installed files owned by root.
- Deleting an application with `purge=images` removes only the images this
  machine built. `nerdit db dumps` lists only the dumps of the current
  database of that name.

## 0.9.2 (2026-10-23)

Applications on a hosted machine come back on their own after the machine
wakes, their status is reported truthfully around a failure, and application
settings can now point at your secrets.

- **No more failed applications after a wake.** A hosted machine that woke up
  could try to rebuild an application whose image was not restored yet, fail,
  and leave it stopped until someone restarted it. The machine now waits for
  the image and starts the application as soon as it is back. An application
  already stopped this way needs one `nerdit services restart <app>`.
- **Clearer status after such a failure.** Once restarted, an application that
  runs again is reported healthy instead of failed, the diagnosis no longer
  claims an older version is still serving when nothing is, and an application
  that goes down this way now appears in the event feed and its webhooks.
- **Secret references in application settings.** A setting whose value is
  exactly `${secrets.KEY}`, `${secrets.shared.KEY}`, `${vars.KEY}` or
  `${vars.shared.KEY}` now receives the value instead of the text, and a deploy
  that refers to a value that is not set is refused with a clear error. An
  application whose stored settings embed such a reference inside a longer
  value, or refer to a key that is not set, will not restart until it is fixed
  and redeployed.
- **`data/` folders are uploaded.** `nerdit deploy` no longer leaves out
  `data/`; add it to a `.dockerignore` to keep the old behaviour. The CLI now
  lists what it left out.
- **The deploy result points at the address to open**, a hosted or custom
  address when there is one.
- **Applications can receive the browser's `Authorization` header** on hosted
  addresses, with `[deploy].forward_authorization = true`.
## 0.9.1 (2026-10-13)

Groundwork for custom domains on a machine linked to Nerdit Cloud: a hosted
application will be able to answer on your own domain name once the hosted side
turns the feature on. Nothing changes on the machine until then; when it does,
a machine older than 0.9.1 is asked to update first.

- **Custom domains (machine half).** The machine accepts a hosted request for an
  application under a domain the cloud has verified for your account, and the
  application sees that domain as its own host. Nerdit's own names, bare names,
  IP addresses and `localhost` are refused. `GET /api/services/{name}/share`
  now reports the application's current `job_id`.

## 0.9.0 (2026-10-11)

Applications can receive webhooks. If your machine is linked to Nerdit Cloud,
the hosted side has to be updated before the machine: a 0.9.0 daemon behind an
older cloud release does not accept hooks on its hosted address.

### Inbound webhooks

- **Webhook URLs for an application.** A provider (Stripe, GitHub, Slack, any
  sender that signs with HMAC-SHA256, or an unsigned one) can POST to a deployed
  application through its hosted address. The machine verifies the signature
  against a secret you set (`NERDIT_HOOK_<NAME>_SECRET`) before the application
  sees a byte, then forwards the request to the path you chose. The application
  finds its own URL in `NERDIT_HOOK_<NAME>_URL`.
- **Three ways to declare one.** `nerdit hooks list|add|rm`, a `[hooks.<name>]`
  section in a single-app `nerdit.toml` (applied on every deploy), or the
  `list_hooks` / `add_hook` / `remove_hook` MCP tools and REST operations
  (`GET`/`POST /api/services/{name}/hooks`,
  `DELETE /api/services/{name}/hooks/{hook}`). The secret itself goes through
  the usual secrets commands; it is never passed on the command line.
- **A `stripe-webhook` template** in the store: a FastAPI app that declares
  `[hooks.stripe]`, dedupes on the Stripe event id and records it only after
  handling. Set `NERDIT_HOOK_STRIPE_SECRET` after the first deploy, once Stripe
  shows the signing secret; deliveries are held until then. All templates now
  track `nerdit-templates` v1.2.0.

### Also in this release

- Setting a shared secret now also requires an unscoped token: a `submitter`
  token limited to one application or project is refused, since a shared value
  reaches every application on the machine.
- Agents and the console can ask the machine for a provider's model list
  (`POST /api/ai-gateway/providers/models`, MCP `list_ai_provider_models`) with
  a key the machine already holds, so a model can be picked before an alias is
  created. The key never leaves the machine; the answer is model ids only.

## 0.8.4 (2026-10-09)

- **Shared secrets from the console.** Setting a machine-wide (`shared`) secret,
  which is where the AI gateway's provider keys live, now accepts the
  `submitter` role, so a hosted box's console can add a provider key. Deleting a
  shared secret still requires `admin`.

## 0.8.3 (2026-10-09)

The AI gateway is on by default, and a hosted box can manage its own aliases.

### AI gateway

- **On by default.** The gateway listens as soon as the Engine starts, on the
  Docker bridge address only, and answers 401 without a virtual key. A machine
  upgrading from 0.8.2 opens port 9330 on its bridge at the next restart; set
  `[ai_gateway] enabled = false` and restart to turn it off.
- **Aliases from the console or an agent.** Creating and removing aliases and
  revoking an application's virtual key now accept the `submitter` role, which
  is what a hosted box's connection carries (a submitter revokes the keys of
  its own applications only). Changing the gateway's settings
  or turning it off still requires `admin`.

## 0.8.2 (2026-10-09)

Applications can talk to AI providers through the machine's own gateway, and a
Git deployment can join an existing project.

### AI gateway (off by default)

- **One endpoint per machine.** With `[ai_gateway] enabled = true` in
  `config.toml`, the Engine serves an OpenAI-compatible endpoint on the Docker
  bridge (port 9330 by default). Applications bind to it with
  `provider = "gateway"` and a model **alias** such as `fast`; the binding
  injects the same variables as the other providers (`OPENAI_BASE_URL`,
  `OPENAI_API_KEY` and `OPENAI_MODEL` for `[ai.default]`,
  `NERDIT_AI_<NAME>_URL`/`_KEY`/`_MODEL` for a named binding), so application
  code does not change.
- **Provider keys stay on the machine.** An alias maps to a provider model, a
  base URL and a reference to a shared secret. Containers only ever receive a
  per-application virtual key, re-minted on every launch and revocable with
  `nerdit ai keys revoke APP`. An alias can also point at a model this machine
  serves with Ollama.
- **Usage per application.** `nerdit ai usage` reports requests, prompt and
  completion tokens and upstream errors per application, alias and day;
  streamed answers are counted too.
- **Control surface.** `nerdit ai routes list|set|rm`, `nerdit ai keys`,
  `nerdit ai usage`; `/api/ai-gateway/*`; MCP tools `list_ai_routes`,
  `set_ai_route`, `remove_ai_route`, `get_ai_usage`; capability
  `ai_gateway_v1`. If the gateway is off, could not start, or an alias is
  missing, the application waits and its logs say why.

### Deploy

- **Add a service to an existing project.** `POST /api/deploy/git` and the
  store deploy take `project` and `service` together; the service is created
  in the project's `production` environment and redeploys like any Git-sourced
  application. Capability `deploy_into_project_v1`.

### Fixes

- **Dashboard opened from Nerdit Cloud.** It no longer asks for a local token
  when the console session already authenticates it, and it recovers an
  expired session in place instead of signing you out.
- **Hardening from review.** A deploy joining a project re-checks its seat
  after the clone, so two concurrent joins cannot overwrite each other; a
  gateway alias URL must be printable; usage counters are bounded so an
  out-of-range provider value cannot fail a request or the usage report.

## 0.8.1 (2026-10-04)

A VM template can be moved to a new version without rebuilding it.

### Install

- **Reinstall on a sealed template.** `install.sh --template --version x.y.z`
  now runs on a template that was sealed and never started, so the image keeps
  its identity across versions. It is refused when the template was started,
  holds machine state, or carries a unit or drop-in the installer did not
  write. A plain update of a sealed template is still refused.

### Fixes

- **Locked apps in the routes table.** When the proxy's live table cannot be
  read, or the proxy is off, a hosted-only app shows `hosted only (live state
  unknown)` instead of reporting a read failure.

## 0.8.0 (2026-10-03)

A shared app can be locked to its hosted link, and managed databases and
models come back after a reboot.

### Sharing

- **Hosted-only apps.** `nerdit share <app> --hosted-only` keeps an app
  reachable through its hosted link only: this machine's proxy stops serving
  it on the local network, and keeps it that way across restarts and
  redeploys. `nerdit share <app> --local-route` brings the local address back
  within a few seconds, and so does `nerdit unshare <app>` when the machine is
  offline. `nerdit share <app> --show` says whether a local route is still
  there. The lock is refused while a domain is bound to the app, and on a
  machine whose API can be reached from the network without a token. Agents
  get the same switch through the `share_service` tool, and the dashboard
  shows a "Hosted only" badge. A machine downgraded to an older version
  serves the app locally again until it is updated.

### Fixes

- **Databases and models survive a reboot.** A host shutdown stops their
  container cleanly, and the machine used to leave them stopped on the next
  boot. They now restart whatever the exit code. Apps are unchanged: with the
  default `always` policy an app restarts too, and only an app deployed with
  `on-failure` or `no` stays stopped after a clean exit. A database already
  left stopped by an earlier version comes back with
  `nerdit services restart <name>`, with its data.

### Docs

- A fresh install turns the HTTPS proxy and mDNS on, on port 8443; the
  installation and proxy guides said otherwise.

## 0.7.2 (2026-10-02)

VM templates close their own ports, and the texts say who can open a private
share.

### Installation

- **VM templates close their own ports.** A template built with
  `install.sh --template` now blocks connections from outside the machine to
  Nerdit's HTTPS port (8443) and API port (9321), over TCP and UDP (HTTP/3),
  IPv4 and IPv6, through the host's ufw firewall at every start. Apps stay
  reachable through their hosted links, and containers still reach databases
  and models. Machines cloned from an older template are unchanged until they
  are recreated from a new one. The rule needs ufw to be active, so check from
  outside the machine that both ports are closed, over TCP and UDP.
  `nerdit uninstall` removes the template's new unit drop-in, but the firewall
  rules it already added stay: on a machine that keeps running, remove them
  with `ufw delete deny proto tcp to any port 8443,9321` and the same command
  with `udp`.

### Docs and help text

- **Who can open a private share.** The `nerdit share --public` help, the
  dashboard's share card, the `share_service` MCP tool description, the API
  field descriptions and the README now describe a private hosted share as
  open to the owner of the machine's Nerdit account and the people they allow
  in the Nerdit App, where they used to say the machine's owners only. Nothing
  changes in behaviour on the machine: no command, option, API field or
  default changed, and who may come in is decided in the Nerdit App.

## 0.7.1 (2026-10-01)

Reliability fixes for waits, logs and VM templates.

### Fixes

- **Waiting after a stop.** `nerdit services wait`, `wait_for_service` and
  `GET /services/{name}/wait` now wait for a requested stop: after
  `stop_service` they converge once the service is actually stopped. A wait
  for an explicit version (`deploy --wait`) keeps that version as its target,
  so a concurrent stop does not read as the deploy succeeding.
- **Fewer lost log lines across a daemon restart.** The re-adopted log follow
  rewinds 10 seconds and skips the lines already stored, so lines emitted just
  before the restart are kept. A reader more than 10 seconds behind can still
  lose its unread backlog.
- **Filtered log reads return a cursor to delegated callers.** A forward read
  with `grep` or `since` now returns `X-Nerdit-Scan-Watermark` to
  project-delegated callers too, so a follower with no match does not rescan
  the same history. As before, a full page omits it: continue from its last
  row ID until a shorter page returns the watermark.

### Agents and API

- Every deploy response that creates or updates a service (not a
  `?dry_run=true` plan) carries the service's `project`, `project_id` and
  `service`, like `GET /services`. `POST /projects/{project}/apply` returns
  the project's `project_id` (`null` on a dry run that would create it).

### Installation

- **VM templates.** `install.sh --template` (or `NERDIT_TEMPLATE=1`) builds a
  fork-safe image: it installs the root service, proves `/health`, then
  disables it and removes every per-machine file, so each clone mints its own
  identity and admin token. Clones must cold-boot, or expose VMGenID; otherwise
  reboot a clone before its first start. On each clone, run
  `systemctl enable --now nerdit.service`, wait for `/health`, then run the
  link command the installer printed: it sets the unit user and its `HOME`. On
  hosts whose firewall denies incoming traffic by default, the template
  re-allows container traffic on the Docker bridge at each start.
  `nerdit uninstall` removes the template's unit drop-ins.
- The GPU dependency is `nvidia-ml-py` instead of the deprecated `pynvml`
  wrapper, which printed a `FutureWarning` on every Python start.
- The wheel ships only the built dashboard, about 1 MB smaller, and CLI
  commands start about 150 ms faster.

## 0.7.0 (2026-09-24)

MCP in every installation, stable project IDs for agents, and a hardening pass
that closes token-less LAN access. **Read "Before upgrading": some changes can
break existing setups.**

### Agents and MCP

- **MCP is included in every installation.** `pip install nerdit` now ships the
  MCP server alongside the prebuilt dashboard and mDNS, so `nerdit mcp` works
  with no extra. `nerdit[mcp]` still installs. HTTP MCP still needs explicit
  configuration (or linking) and a daemon authentication token.
- **Project logs and diagnosis.** The new MCP tools `project_logs` and
  `diagnose_project` take a project and a service (`web` by default), so an agent
  no longer needs to look up the service's internal name first.
- **Address projects by stable ID.** Project reads, apply and variable operations,
  over REST and MCP, accept the immutable `prj_…` ID as well as the name. The ID
  keeps pointing at the same project when its display name changes. A deleted ID
  is refused, even if a new project reuses the name.

### Projects

- **Rename a project's display label** with `nerdit projects rename <project-id>
  <name>`. Duplicate labels are allowed. The original namespace, service names,
  public slugs and granted access don't change.
- Project-scoped tokens can manage service-scope variables on the services
  inside their project. `/secrets/{service}` stays label-only.
- A Git project apply clones the repository once and builds every service from
  that same commit.
- **Delegated access from Nerdit Cloud.** A Cloud assistant connection can be
  approved for a single project instead of the whole machine. It can then read
  the project, its logs and diagnosis, and write variables, but can't deploy.
  Deploying needs machine access. Cloud forwards variable values to the daemon
  without storing them or reading them back. Older daemons refuse project-only
  access instead of treating it as machine access.

### Security and reliability

- New `[containers].pids_limit` (default 4096) caps the processes and threads of
  every service, run, model and database container.
- Webhook deliveries add `X-Nerdit-Timestamp` and a replay-resistant
  `X-Nerdit-Signature-V2`, an HMAC over `<timestamp>.<delivery>.<body>`.
  `X-Nerdit-Signature` is unchanged. Targets now drain concurrently, so a dead
  endpoint no longer delays the others.
- `POST /api/deploy` and `POST /api/projects/{project}/apply` require a
  `Content-Length`, so a chunked upload gets `411 length_required`. Both are
  bounded at `[daemon].max_upload_bytes` + 1 MiB before parsing
  (`413 payload_too_large`).
- Failed authentications (a missing, invalid or stale bearer token) are audited
  as `auth.denied`. Filter them with `GET /api/audit?action_prefix=auth`. An
  `X-Request-Id` outside `[A-Za-z0-9._:-]{1,128}` is replaced by a new ID
  instead of being echoed.
- `nerdit connect` can read the token from a hidden prompt or one line of stdin,
  which keeps it off argv (`--token` is still accepted). It warns when a
  non-loopback host uses plain HTTP. `connect` and `nerdit init` write
  `~/.nerdit/config.toml` atomically with mode 0600.
- `nerdit link nk_…` with a positional key exits 2 and points to `--key-stdin`:
  a pre-auth key never goes on argv.
- Deleting a service with `purge=data` no longer removes the data of a same-name
  service created after the delete committed. The response reports
  `purged.data: false`.
- The workspace cleanup no longer removes a project's workspace.
- Under `[proxy].dashboard_apex` in path mode, new services named `api` or
  `assets` are refused (`422 service.reserved_name`), and `nerdit doctor` warns
  about existing ones.

### Before upgrading

- **Token-less LAN access is refused.** A daemon without `[daemon].auth_token`
  now answers non-public requests only when the `Host` is `localhost` or a
  loopback IP. Other hosts get `421 invalid_host`. If you reach a token-less
  daemon from another machine (a `0.0.0.0` bind, or a token-less
  `dashboard_apex`), configure a token first. Public paths (`/health`,
  `/api/proxy/ca`, the dashboard shell, `/assets`) stay reachable. Daemons with
  a token behave as before.
- **`.env` files are no longer uploaded.** `nerdit deploy`, `apply`, `dev` and
  the MCP `deploy` tool skip `.env*` files and symlinks that resolve outside the
  app folder. If an image relied on a baked-in `.env`, move those values to
  `nerdit secrets set` or `nerdit vars set`.
- **Git redirects are no longer followed.** Clones and push-to-deploy polling
  fail with `400 deploy.git_clone_failed` for a renamed or moved repository.
  Redeploy it with its new URL. A `repo_url` containing whitespace or control
  characters gets `422 deploy.git_url_invalid`, including on redeploys of an
  existing source.
- **Containers get a 4096-task cap** on the first restart after the upgrade.
  Raise `[containers].pids_limit` if a workload needs more. The default memory
  limit is unchanged.
- Adding Cloud destinations or changing an assistant's approved scope
  invalidates earlier OAuth credentials: reconnect the assistant.

## 0.6.4 (2026-09-21)

Deploy a web frontend, API and worker as one project, with shared variables,
secrets ready before the first deploy, and a dashboard that brings them together.

### Installation

- **Install with pip as an alternative to the shell installer.** The installation
  guide now covers `pip install nerdit` in a dedicated Python 3.11+ environment,
  optional MCP and mDNS support, upgrades and removal. The package includes the dashboard;
  Caddy and startup after reboot are configured separately for pip installs.
- **LAN discovery is included.** `zeroconf` ships in both the base Python package
  and signed bundles. Fresh installations enable HTTPS on port 8443 and mDNS
  for the machine’s `.local` name. Existing configuration is preserved;
  mDNS requires a multicast-capable LAN, and HTTPS uses the local CA.

### Projects and deployment

- **Declare several services in one `nerdit.toml`.** Add a `[project]` section
  and a `[services.<name>]` table for each service, then run
  `nerdit apply --dry-run` to validate the plan or `nerdit apply --wait` to
  deploy it. Apply works from a local folder or Git repository; agents can use
  the `write_project_files` and `apply_project` MCP tools with their workspace.
- **Manage the project as a whole.** Use `nerdit projects list|create|show|delete`
  to inspect services, addresses and referenced models and databases, or remove
  the project and its services. Service commands accept `project/service`, for
  example `nerdit logs my-app/api`.
- **Existing apps become projects automatically.** Their service names and
  addresses stay unchanged, and the existing single-app deployment workflow
  remains available.

### Variables and secrets

- **Share configuration across services or override it per service.**
  `nerdit vars set|unset|list|resolve` manages plain and secret variables at
  project or service scope. Both are encrypted at rest; secret values are
  never returned by the variable APIs. `resolve` shows which scope supplies
  each key without exposing its value.
- **Provide secrets before the first deploy.** Set project variables or use
  `nerdit secrets set` before a service exists. Required variables declared in
  `[vars] required` are checked before deployment: if any are missing, apply
  lists their names and the command to set them, then exits without deploying.
  Use `--secret --prompt KEY` to enter a secret without putting it in shell
  history or command-line arguments. Existing `nerdit secrets` commands remain
  supported.

### Dashboard

- **One project, one place to look.** The Apps list groups services by project.
  The project page shows service status, addresses, referenced models and
  databases, and a variable editor for owners and admins. Individual service
  pages and existing links remain available.
- **More reliable editing.** Temporary network errors offer a retry instead
  of sending you to another page. Background refreshes preserve drafts;
  switching projects clears unsaved secret inputs.

### Security and reliability

- Retained secrets stay associated with their owner when a service is deleted,
  even during concurrent writes or database creation. A later deployment by
  another owner cannot inherit them, and a delayed purge cannot delete a new
  owner's secrets.
- Variable reads remain safe during concurrent changes between plain and
  secret values. Workspace deployments enforce the workspace owner's project
  and secret permissions, including when initiated by an admin.
- `nerdit apply --wait` tracks the deployment it started for each service and
  reports when another deployment supersedes it.

### API and agent compatibility

`GET /api/capabilities` exposes `features.projects`, `features.variables`,
`features.project_apply` and `features.secrets_before_deploy` for feature detection.

| Surface | HTTP endpoints | MCP tools |
| --- | --- | --- |
| Projects | `GET /api/projects`, `POST /api/projects`, `GET /api/projects/{project}`, `DELETE /api/projects/{project}` | `create_project`, `list_projects`, `get_project`, `delete_project` |
| Variables | `GET /api/projects/{project}/variables`, `PUT /api/projects/{project}/variables`, `GET /api/projects/{project}/variables/resolve`, `DELETE /api/projects/{project}/variables/{key}` | `set_variable`, `resolve_variables` |
| Apply | `POST /api/projects/{project}/apply` | `write_project_files`, `apply_project` |

- Apply accepts `workspace=true` for the caller's workspace or `repo_url` for
  Git. Missing required variables return `waiting_for_variables` (CLI exit 4).
  Partial failures return `project.apply_incomplete`; single-app deployment
  endpoints reject declarations with HTTP 422 `deploy.use_apply`.
  `--wait` tracks the applied `build_version`.
- Ownership conflicts use HTTP 409 `project.owned`, `service.name_claimed`
  or `secret.orphaned_scope`. Incomplete project deletion returns HTTP 409
  `project.delete_incomplete`.
- API/MCP variable writes default to secret. Launch precedence is
  `[deploy].env` < project < service < injected bindings. `${vars.KEY}` and
  `${vars.shared.KEY}` references work in `[ai.*].api_key`, `[db.*].password`,
  `[deploy.edge_auth].password` and Git `token_ref`; daemon notification targets
  continue to use `${secrets.shared.…}`. `nerdit vars set --machine` retains
  the `nerdit secrets set --shared` behavior.

### Behavior to know before upgrading

- A project remains after its last service is removed and keeps its name
  reserved. Use `nerdit projects delete <name>` to remove the project itself;
  retained secrets can also keep a service name reserved.
- Apply deploys services sequentially, with **no project-wide rollback**. If a
  service fails, earlier services stay deployed. Fix the failure and apply
  again; services already applied are redeployed too. Removing a service from
  `nerdit.toml` does not delete it: use `nerdit services rm <project>/<service>`.
- Declared services are updated by running `nerdit apply` again. Push-to-deploy
  (`auto_deploy`) is not supported for them and is disabled when apply converts
  an existing Git-deployed service.
- Projects currently use the production environment only; staging and preview
  environments are not included in this release.

## 0.6.3 (2026-09-17)

A security and correctness hardening release, drawn from two focused audits over the agent/MCP surface and the daemon. No new features and nothing breaking — upgrading is drop-in. Highlights:

- A managed database binding is authorized against the database it names: an app can only bind a managed database its own account created, or one an admin binds for it, checked at both the deploy and app-config paths.
- Build files the daemon generates into an app's build context are written without following symlinks, so a crafted source tree cannot redirect a daemon-side write out of the context.
- Over the remote MCP transport, a path-based `deploy` is refused with a clear error instead of reading the daemon host's own filesystem; content-bearing deploys (`deploy_app`, ZIP, git) are unaffected.
- Configuration-change audit entries record only which keys changed, never the submitted values — on every path, including dry-run and validation failure.
- A service-logs read without an explicit tail comes back as a bounded page with a continuation cursor instead of the full history.
- Two overlapping redeploys of one app can no longer land on the same version or leave a superseded build context behind on disk.
- Changes under `[containers]`, `[nerdit]` and `[monitor]` correctly report that they need a daemon restart.
- An app declaring the maximum number of volumes deploys and launches instead of being stranded, and per-service disk accounting walks each data directory once.
- A bearer token carrying non-ASCII characters is rejected as a normal 403.
- Agent path: MCP validation errors report sanitized field locations without echoing the submitted input, `wait_for_service` floors a negative timeout, the CLI brackets IPv6 daemon hosts when composing the daemon URL, `dump_database` surfaces its disk numbers at the top level, and a failed MCP-over-HTTP startup shuts its session manager down cleanly.

## 0.6.2 (2026-09-14)

Build-time variables for browser apps, secrets that never touch the command line, and an MCP surface an agent can drive from the schema alone. Highlights:

- Build-time public variables: `[deploy.build_settings.public_env]` values are passed to the build and embedded in browser assets, shown in clear in the dry-run plan; secret references and reserved names are refused. Advertised as `deploy.build_settings.public_env` in `GET /api/capabilities`.
- `nerdit secrets set NAME --prompt KEY` reads a secret value without echo (repeatable), so a value never has to sit on argv or in a transcript.
- `PUT /api/services/{name}/share` accepts `preserve_existing: true`: create a missing share as requested, but never downgrade an existing one, so opening your own app privately cannot un-publish it.
- An invalid local `nerdit.toml` makes `nerdit deploy`, `dev` and `serve` exit with one value-free line naming the field instead of a traceback.
- Agent path: the deploy tools and `get_app_config` describe `release` (pre-cutover command), `cutover` and the secret-reference contract (`env` is literal; refs only in `ai`/`db`/`edge_auth`/`token_ref`); a submitter hitting a private repository is told to ask the node owner instead of being pointed at admin-only remedies.
- Agent path: every MCP tool argument now carries its own one-sentence rule in the tool's input schema (default when omitted, what null means, bounds, reference-not-value), so an agent that reads only the schema gets the contract; tool descriptions shed the sentences that only restated an argument. The cloud gateway's `nerdit_list_tools` gains `compact` (name plus one line) and `prefix` so one node's tool list fits a tool-result cap.
- Build detection: a `pyproject.toml` that only carries tool configuration (`[tool.ruff]`, `[tool.black]`) no longer turns a Node app into a Python build; `[project]`, `[build-system]`, `[tool.poetry]`, `setup.py`/`setup.cfg` and `requirements.txt` keep Python precedence. Docs: the Vite `preview` + `base` redirect loop behind a path-mode proxy, and `submitted_via` is always `cli` today.

## 0.6.1

- Build Node.js and Next.js apps with automatic framework detection and selectable presets.
- Preview and save build commands, package manager, Node version and monorepo root; reset individual overrides when needed.
- Improve deployment validation, credential checks and recovery from incompatible saved presets.

The first public release starts this file's history. Nerdit was developed in a
private repository before it was opened; that pre-open-source history is not
reproduced here, and each release's notes on the releases page summarize what
the tag carries.

Entries land under this heading as changes merge, and move under a version
heading when that version is tagged.

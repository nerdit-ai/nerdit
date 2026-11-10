# Building on this Nerdit machine

Read this first, before you write a `nerdit.toml` or call a deploy tool.

Nerdit deploys and runs apps, models and databases on this machine behind its
own proxy. Data and workloads stay on this hardware; a linked Nerdit account
adds remote access and a hosted URL. Every step below is an MCP tool of this
daemon, or a `nerdit` command for an agent with a shell.

## Start every task the same way

1. `capabilities`: your role, the limits, the feature flags
   (`features.schedules_v1`, `features.ai_budget_v1`, `features.ai_gateway_v1`)
   and `exposure` (can this machine share at all).
2. `list_projects`, then `get_project(name)`: what already runs here.
3. Read the guide for the request (table below), then write the `nerdit.toml`.
4. Deploy with `dry_run=true` first, then for real, then `wait_for_service`.
   On `outcome: failed`, branch on `diagnosis.remediation.code`.

## Which guide

| The request | Guide |
|---|---|
| A web app, an API or a site, with or without a database | `app` |
| The app calls an LLM or an embedding model | `ai-model` |
| Something must happen at fixed times | `scheduled-job` |
| A provider (Stripe, GitHub, Slack...) posts events to the app | `webhook` |
| "Watch X and enrich Y", a digest, a classifier on a timer | `ai-job` |
| A password, an API key, a token, a signing secret | `secrets` |
| A URL someone else can open, an access rule, a domain name | `share` |

Read one with `get_guide(topic)`; `list_guides` lists them. From a shell:
`nerdit guides show <topic>`.

## What only a human can do

You prepare everything, then hand over with the exact command and the key
**name**. Never ask for a value in the conversation.

- **Provide a model key.** The human stores it once, hidden:
  `nerdit secrets set --shared --prompt OPENROUTER_API_KEY`, or the console's
  AI page. You then name it as `${secrets.shared.OPENROUTER_API_KEY}`.
- **Authorise an account outside this machine.** Link this machine to a Nerdit
  account (`nerdit link`), paste a webhook address into a provider's dashboard
  and store its signing secret, point a DNS record at this machine, decide who
  may open a private share (the Nerdit App).
- **Raise or remove a limit.** A monthly AI token limit is raised or removed by
  an admin or the console (`403 ai_budget.raise_forbidden` otherwise); you may
  only set one at or below the limit in force.

After the human answers, check instead of trusting: `list_secret_names`,
`resolve_variables`, `list_ai_routes`, `list_hooks`.

## Rules that hold everywhere

- One `nerdit.toml` at the root of the app's source. A single app uses
  `[deploy]`, `[ai.<name>]`, `[db.<name>]`, `[hooks.<name>]`,
  `[schedules.<name>]` and `[limits]`. Several services use `[project]`,
  `[services.<name>]` and `[vars]` with `apply_project` instead of `[deploy]`.
  Unknown sections are ignored; unknown `[deploy]` keys come back in the
  deploy `hints`. Do not invent sections.
- Credentials are references, never literals: `${secrets.KEY}` or
  `${secrets.shared.KEY}` (see `secrets`).
- Every write tool takes an `idempotency_key`: reuse the same key when you
  retry the same call.
- Prefer a plain pipeline (`ai-job`) to an agent loop when code can decide the
  steps.
- Fetch only sources whose terms allow automated access.

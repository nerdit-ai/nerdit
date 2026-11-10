# Secrets and keys

Read this whenever the app needs a password, an API key, a token or a signing secret.

## The rule

Never ask for a secret value in the conversation. Never write one into a file,
a `nerdit.toml`, an `env` value, a commit or a tool argument. You name keys; a
human types values into a hidden prompt or the console. Whatever you pass to a
tool is in your transcript in plaintext.

## References

`${secrets.KEY}` is a key of the app's own scope; `${secrets.shared.KEY}` a
machine-wide key; `${vars.KEY}` is an accepted alias of `${secrets.KEY}`.
`KEY` is an uppercase letter, then `A-Z`, `0-9`, `_`. A reference is always the
whole value, never part of a string.

```toml
[deploy]
name = "shop"
edge_auth = { user = "admin", password = "${secrets.SHOP_ADMIN_PW}" }

[ai.direct]
provider = "api"
base_url = "https://api.openai.com/v1"
model = "gpt-4o-mini"
api_key = "${secrets.OPENAI_KEY}"

[db.reporting]
provider = "external"
url = "postgresql://reader@db.example.com:5432/reports"   # no password in the URL
password = "${secrets.REPORTING_PW}"
```

References are accepted in `[ai.*].api_key`, `[db.*].password`,
`[deploy].edge_auth.password`, `[hooks.*].secret`, a deploy tool's `env`
values (`env={"STRIPE_KEY": "${secrets.STRIPE_KEY}"}`) and a Git `token_ref`.
A literal is refused with a 422 whose message never repeats it.

An app that reads a key from its environment needs no reference at all: every
secret of the app's scope is injected at launch under its own name.

## The handover

1. Ask the platform which names exist: `resolve_variables(project)` (per key,
   the scope a launch takes it from) or `list_secret_names(service)`. Neither
   returns a value.
2. Give the human the exact command and the key name:
   - for the app: `nerdit secrets set <app> --prompt STRIPE_KEY`, or
     `nerdit vars set <project> --secret --prompt STRIPE_KEY`;
   - machine-wide, e.g. a model provider key for the AI gateway:
     `nerdit secrets set --shared --prompt OPENROUTER_API_KEY`;
   - or the console.
3. Confirm with the same read. A changed value reaches the app on its next
   launch: deploy, or `restart_service(name)`.

The key may be set before the app exists: the name is then reserved for that
token until it deploys. A deploy whose `${secrets.KEY}` is not set fails with
`422 deploy.env_ref_unresolved`; a running app missing a key shows the
remediation code `set_missing_secret`.

`set_variable(project, values, secret=false)` is for values that may appear in
a transcript (a log level, a public URL, a feed address). `set_variable` with
a secret and `set_secret` store write-only values, but the value still passed
through your transcript: do not use them for credentials.

## Precedence at launch

Lowest to highest: the deploy's `env`, the project scope, the service scope,
then what the platform injects (`OPENAI_*`, `DATABASE_URL`,
`NERDIT_SCHEDULE_TOKEN`, ...), which no variable can override. A shared key
the daemon itself uses (an AI gateway alias key, for one) cannot be referenced
by an app: `422 secret.reserved_for_daemon`.

## Never through a tool

Nerdit's own API tokens are minted and rotated on the CLI only
(`nerdit token`), never over MCP: do not ask for one. A managed database's
password is minted by the daemon and only ever reaches the app's environment.

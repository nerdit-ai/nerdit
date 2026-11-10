# Receive webhooks from a provider

Read this when a provider (Stripe, GitHub, Slack, or any HMAC signer) must post events to the app.

The machine verifies each delivery's signature before the app sees it. Each
webhook gets a stable, unguessable address on the app's hosted host:

```
https://<app>--<slug>.<nodes_base_domain>/.nerdit/hooks/<id>
```

It needs a linked machine and answers only once the app is shared (see
`share`). Until the machine is linked, the hook's `url` is `null`. The daemon
side ships before the cloud edge: if a shared app's hook address does not
answer yet, say so to the human rather than working around it.

## nerdit.toml

```toml
[hooks.stripe]
sender = "stripe"
path = "/webhooks/stripe"   # the app route each verified delivery is POSTed to

[hooks.billing]
sender = "hmac"
path = "/webhooks/billing"
header = "X-Signature"      # required for hmac, and only for hmac
prefix = "sha256="          # optional text before the hex digest
```

| `sender` | What the machine checks (HMAC-SHA256, constant time) |
|---|---|
| `stripe` | `Stripe-Signature`, timestamp within 5 minutes |
| `github` | `X-Hub-Signature-256: sha256=<hex>` |
| `slack` | `X-Slack-Signature` and `X-Slack-Request-Timestamp` within 5 minutes |
| `hmac` | `header` equals `prefix` + lowercase hex of the body |
| `none` | Nothing: the address is the only guard. Avoid it |

- **Name:** lowercase letters, digits and `-` (no `_`), 1-32 characters,
  starting with a letter. It names the secret `NERDIT_HOOK_<NAME>_SECRET` and
  the address variable `NERDIT_HOOK_<NAME>_URL` (`-` becomes `_`).
- **Secret:** by default that service secret. `secret = "${secrets.KEY}"`
  points elsewhere; it is always a reference, never a value.
- `header` may not be `Authorization`, `Cookie`, `Host`, `Forwarded`,
  `X-Forwarded-*` or `X-Nerdit-*`: the edge strips them.
- At most 16 webhooks per app. `[hooks]` is for a single-app `nerdit.toml`;
  for a service of a `[project]`, call `add_hook` on its label.
- Base64 signatures (Shopify) and signers that use Basic auth are not
  supported.

## Calls in order

1. Deploy the app with its route (see `app`), then `wait_for_service(name)`.
2. `share_service(name)` (see `share`).
3. The deploy upserts declared hooks; or call `add_hook(name, hook_name,
   sender, path)`. Then `list_hooks(name)` gives each hook's `url` and
   `secret_key`.
4. Hand over to the human: paste `url` into the provider's webhook settings,
   copy the provider's signing secret, and store it hidden:
   `nerdit secrets set <app> --prompt NERDIT_HOOK_STRIPE_SECRET`
   (or `nerdit hooks add <app> stripe --sender stripe --path /webhooks/stripe
   --secret-prompt`). Do not ask for the secret in the conversation and do not
   pass it to `set_secret` yourself.
5. Check: `list_secret_names(service=<app>)` lists the key. Ask the human to
   send a test event from the provider, then read `service_logs(name,
   source="runtime")`.

`NERDIT_HOOK_<NAME>_URL` reaches the app's environment from its next launch
(`restart_service` or a redeploy).

## What the app receives

A `POST` to `path` (plus the query string) with the provider's headers and
the exact body, plus `X-Nerdit-Hook` (the name), `X-Nerdit-Hook-Delivery` (a
delivery id) and `X-Nerdit-Hook-Received-At` (RFC 3339). `Authorization`
never reaches the app.

- Delivery is **at least once**: dedupe on the provider's event id.
- Answer 2xx fast and do slow work in the background.
- The secret is also in the app's environment, so the app may verify again.
  The three `X-Nerdit-Hook-*` headers prove verification only on requests that
  came through Nerdit: other containers on the machine can reach the port
  directly, so an app that skips its own check must not trust them alone.

## Failures

| Answer | Meaning |
|---|---|
| `401` | The signature did not verify (wrong secret, old timestamp) |
| `404` | Unknown address, or the app is not shared |
| `503` | The secret is not set, or the app is stopped; the edge retries |

Refusals: `422 hook.invalid`, `422 hook.kind_unsupported`, `409 hook.exists`,
`409 hook.limit_reached`; a bad `[hooks.*]` table refuses the deploy with
`422 deploy.invalid_hooks`. `remove_hook` deletes one: drop its table too, or
the next deploy brings it back with a **new** address.

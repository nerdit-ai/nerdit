# Share an app: hosted URL, access, direct domains

Read this when someone outside this machine's network must open the app, or the app needs a domain name of its own.

An app's `public_url` is a LAN URL: right on this machine's network, unopenable
from anywhere else, including by you. Read `capabilities.exposure` first: it
says whether this machine can share (`hosted`, `hosted_public`) and serve
domains (`domains`, `acme`).

## Hosted share

`share_service(name)` publishes the app at
`https://<app>--<slug>.<hosted-domain>/`, over the machine's link to its Nerdit
account: no DNS, no certificate, no path prefix. It returns
`{access, url, state, origin}`, and from then on every read of the app
(`get_service`, `list_services`, `wait_for_service`) carries the URL in
`public_urls` as the entry with `kind == "hosted"`.

- **Private** (the default, and the right answer): only the account's owner
  and the people they allow in the Nerdit App get through. Who is allowed is
  decided there, by a human, not by a tool.
- **Public**: `share_service(name, access="public", consent=true)`, only when
  the human asked for a public app. It needs an account in good standing
  (`409 share.not_entitled`) and either `[deploy].edge_auth` or
  `consent=true` (`409 share.unprotected`). On the hosted path `edge_auth` is
  not a gate: the app's own login is what protects a public app.
- `state` is about the link: `ready`, `link_down`, `not_entitled`. `origin` is
  about the app: when `origin.answers` is false, the URL answers
  `share.not_shared` until the app runs; follow `origin.hint` and call
  `diagnose_service`.
- `409 share.link_required`: the machine is not linked. Hand over:
  the human runs `nerdit link`.
- `share_service(name, hosted_only=true)` drops the app's LAN routes and keeps
  the hosted URL. `unshare_service(name)` closes it on the next request.

By default the app never sees `Authorization` on its hosted URL. An app that
authenticates its API with bearer tokens opts in:

```toml
[deploy]
name = "my-api"
forward_authorization = true    # cannot be combined with edge_auth
```

Like the other `[deploy]` keys without a deploy argument, it carries forward
across redeploys; clear it with
`set_app_config(name, section="deploy", values={"forward_authorization": null})`.
A public app that answers per user must send `Cache-Control: private` or
`Vary: Authorization`.

## Direct domains

A name the human owns, served by this machine's own proxy at its root, in
either proxy mode, with or without a link:

1. The human points DNS at this machine (`A`/`AAAA`, or a `CNAME`). Nerdit
   never creates or checks the record.
2. `add_domain(name, domain="app.example.com")` returns
   `{domain, url, state, cert_state, created}`. `state` is `ready` or
   `withheld` (for a few seconds after adding, or while the proxy is off or
   the app's `edge_auth` secret is unset).
3. The certificate is the machine's internal CA by default (`cert_state:
   internal`): each client runs `nerdit trust` once. A public certificate is
   `add_domain(..., acme=true)`: admin only (`403 domain.acme_forbidden`), and
   only where `[proxy.acme]` is enabled (`409 domain.acme_disabled`). Leave
   `acme` out unless you are deciding about it: omitted keeps what the domain
   has, and `acme=false` downgrades an issued certificate.
4. `remove_domain(name, domain)` is idempotent.

Refusals: `422 domain.invalid` (the message names the rule), `409
domain.taken`, `409 domain.limit_reached` (16 per app), `403
domain.suffix_forbidden` (the hint lists the suffixes a non-admin may bind).

## A password on the LAN and direct-domain routes

```toml
[deploy]
name = "notes"
edge_auth = { user = "team", password = "${secrets.NOTES_PW}" }
```

The proxy checks HTTP basic auth before the app. The password is a reference
the human sets (`nerdit secrets set notes --prompt NOTES_PW`); while it does
not resolve, the app's routes are withheld, never published unprotected
(remediation `edge_auth.secret_missing`). It does not cover the hosted share.

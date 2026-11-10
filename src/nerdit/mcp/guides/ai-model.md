# Give an app a model

Read this when the app calls an LLM or an embedding model.

The app sees one contract, the OpenAI API: `OPENAI_BASE_URL`,
`OPENAI_API_KEY` and `OPENAI_MODEL` are injected at launch, so any OpenAI SDK
works unchanged and no key ever sits in the app's code or files.

## Prefer the machine's AI gateway

```toml
[ai.default]
provider = "gateway"
model = "fast"          # a machine alias, not a provider model name
```

The gateway holds the provider key on the machine (it never enters the
container), gives each app its own virtual key, counts usage per app and
enforces the app's monthly token limit. Changing provider or model is an alias
change, not an app change. `base_url` and `api_key` are refused with this
provider. An alias is a lowercase letter, then up to 31 of `a-z`, `0-9`, `_`,
`-`.

### Make sure the alias exists

1. `list_ai_routes`: is `fast` there? If so, deploy.
2. If not, the provider key comes from a human (never from the conversation):
   they run `nerdit secrets set --shared --prompt OPENROUTER_API_KEY`, or use
   the console's AI page, which also creates the alias.
3. Once `list_secret_names(service="shared")` lists the key, you may create
   the alias yourself:
   `set_ai_route(alias="fast", provider="api",
   base_url="https://openrouter.ai/api/v1", model="openai/gpt-4o-mini",
   api_key_ref="${secrets.shared.OPENROUTER_API_KEY}")`.
   It needs an admin or an unscoped submitter token (`403 forbidden` for a
   scoped one); a non-admin may only name a known provider host
   (`403 ai_gateway.provider_host_forbidden`). From a shell:
   `nerdit ai routes set fast --model ... --base-url ... --key-ref '...'`.

If the alias is missing when the app starts, the app waits and its logs and
`diagnose_service` say why.

### A model this machine serves

`serve_model(model="llama3.1:8b")`, then either name the model directly:

```toml
[ai.default]
provider = "ollama"
model = "llama3.1:8b"   # a model served with serve_model / nerdit serve
```

or alias it: `set_ai_route(alias="local", provider="ollama",
model="llama3.1:8b")` and bind `provider = "gateway"`, `model = "local"`. Both
go through the gateway. A model that is not served refuses the deploy with
`422 ai.model_not_served`; one still starting answers `503 model_not_ready`.

## `provider = "api"`: only when the human asks for it

```toml
[ai.direct]
provider = "api"
base_url = "https://api.openai.com/v1"
model = "gpt-4o-mini"
api_key = "${secrets.OPENAI_KEY}"   # a reference, set by the human
```

The key then enters the container, and nothing on the machine counts or
limits what the app spends.

## In the app

Every binding injects `NERDIT_AI_<NAME>_URL`, `_KEY` and `_MODEL`; the one
named `default` also sets the three `OPENAI_*` variables. A binding name is a
lowercase letter, then up to 31 of `a-z`, `0-9`, `_`.

```python
import os
from openai import OpenAI

client = OpenAI()   # reads OPENAI_BASE_URL and OPENAI_API_KEY
reply = client.chat.completions.create(
    model=os.environ["OPENAI_MODEL"],
    max_tokens=200,
    messages=[{"role": "user", "content": "Hello"}],
)
```

The gateway serves `POST /v1/chat/completions`, `/v1/completions`,
`/v1/embeddings` and `GET /v1/models`; anything else (Ollama's `/api/*`
included) is a 404.

## Spending

Advise the human to set a spending limit at the provider: it is the only hard
stop on the invoice. On the machine, an app may carry a monthly token limit
(prompt + completion tokens, per UTC month), single-app `nerdit.toml` only:

```toml
[limits]
ai_tokens_month = 200000
```

You may set or lower it (`set_ai_budget(service, tokens_month)`); raising or
removing it is for an admin or the console, and a raise declared in
`nerdit.toml` is skipped at deploy, never an error. Past the limit the gateway
answers that app `429` with error code `budget_exceeded` until the month
turns. The app must stop its work on that answer, not retry it. Read the state
with `list_ai_budgets` (`ok`, `warning` from 80 %, `exceeded`) and the usage
with `get_ai_usage(service=...)`.

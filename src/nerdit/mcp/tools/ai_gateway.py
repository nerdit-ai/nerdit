"""AI gateway MCP tools: machine aliases, their usage and the monthly token limits.

Thin loopback projections of ``/api/ai-gateway/routes``,
``/api/ai-gateway/providers/models``, ``/api/ai-gateway/usage`` and
``/api/ai-gateway/budgets`` (no remove tool: an agent cannot remove a limit) (Invariant
#3): every refusal (role, alias grammar, base_url SSRF gate, secret-ref grammar,
alias in use) is the daemon's structured envelope. No tool takes or returns a key: an alias names a
``${secrets.shared.KEY}`` reference, and virtual keys exist only in app envs.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from pydantic import Field

from nerdit.cli.client import NerditClient
from nerdit.mcp.errors import _call
from nerdit.mcp.tools._shared import IdempotencyKey
from nerdit.mcp.transport import _request_client

_Alias = Annotated[
    str,
    Field(
        description="Machine alias an app names in ``[ai.<name>] model`` with "
        '``provider = "gateway"``: a lowercase letter, then up to 31 of a-z, 0-9, '
        "'_' or '-'."
    ),
]


async def _list_ai_routes_impl(client: NerditClient) -> Any:
    return await _call(client.list_ai_routes())


async def _list_ai_provider_models_impl(
    client: NerditClient, *, base_url: str, api_key_ref: str
) -> Any:
    return await _call(client.list_ai_provider_models(base_url, api_key_ref))


async def _set_ai_route_impl(  # noqa: PLR0913 - one wire field per keyword
    client: NerditClient,
    alias: str,
    *,
    provider: str,
    model: str,
    base_url: str | None = None,
    api_key_ref: str | None = None,
    idempotency_key: str | None = None,
) -> Any:
    """Create or replace an alias, minting an idempotency key when absent."""
    return await _call(
        client.set_ai_route(
            alias,
            provider=provider,
            model=model,
            base_url=base_url,
            api_key_ref=api_key_ref,
            idempotency_key=idempotency_key or str(uuid.uuid4()),
        )
    )


async def _remove_ai_route_impl(
    client: NerditClient,
    alias: str,
    *,
    force: bool = False,
    idempotency_key: str | None = None,
) -> Any:
    return await _call(
        client.remove_ai_route(
            alias, force=force, idempotency_key=idempotency_key or str(uuid.uuid4())
        )
    )


async def _list_ai_budgets_impl(client: NerditClient) -> Any:
    return await _call(client.list_ai_budgets())


async def _set_ai_budget_impl(
    client: NerditClient, service: str, *, tokens_month: int, idempotency_key: str | None = None
) -> Any:
    """Set an app's monthly token limit, minting an idempotency key when absent."""
    return await _call(
        client.set_ai_budget(
            service, tokens_month, idempotency_key=idempotency_key or str(uuid.uuid4())
        )
    )


async def _get_ai_usage_impl(
    client: NerditClient, *, service: str | None = None, days: int = 7
) -> Any:
    return await _call(client.get_ai_usage(service=service, days=max(1, min(days, 90))))


# fmt: off
async def list_ai_routes() -> Any:
        """List the machine AI gateway's aliases and whether the gateway is enabled.

        Each alias shows its provider, provider model, base_url and the
        ``${secrets.shared.KEY}`` reference of its key: never a key value.
        """
        return await _list_ai_routes_impl(_request_client())

async def list_ai_provider_models(
        base_url: Annotated[
            str,
            Field(description="OpenAI-compatible base URL, usually ending in ``/v1``; https to "
                  "a public host, or http to loopback or the models bridge."),
        ],
        api_key_ref: Annotated[
            str,
            Field(description="A ``${secrets.shared.KEY}`` reference to the provider key, set "
                  "beforehand with ``set_secret`` on scope ``shared``. Never the key itself."),
        ],
    ) -> Any:
        """List the model ids an OpenAI-compatible provider offers (submitter or admin).

        The daemon calls ``GET {base_url}/models`` with the referenced shared
        key, so you can pick a model for ``set_ai_route`` while the key stays on
        the machine. Returns ``{base_url_host, models}`` (sorted ids only).
        Read-only despite the POST underneath (no idempotency key).
        Refusals: 422 ``ai_gateway.base_url_invalid`` / ``ai_gateway.secret_ref_invalid``,
        503 ``secret_missing``, 502 ``ai_gateway.provider_unreachable`` /
        ``ai_gateway.provider_error`` (the HTTP status, never the provider's text).
        """
        return await _list_ai_provider_models_impl(
            _request_client(), base_url=base_url, api_key_ref=api_key_ref
        )

async def set_ai_route(
        alias: _Alias,
        model: Annotated[
            str,
            Field(description="Provider model the alias maps to (an ollama model name for "
                  "provider 'ollama')."),
        ],
        provider: Annotated[
            str,
            Field(description="``api`` (an OpenAI-compatible provider) or ``ollama`` (a "
                  "model served on this machine)."),
        ] = "api",
        base_url: Annotated[
            str | None,
            Field(description="Provider ``api`` only: OpenAI-compatible base URL, usually "
                  "ending in ``/v1``; https to a public host, or http to loopback or the "
                  "models bridge."),
        ] = None,
        api_key_ref: Annotated[
            str | None,
            Field(description="Provider ``api`` only: a ``${secrets.shared.KEY}`` reference "
                  "to the provider key, set beforehand with ``set_secret`` on scope "
                  "``shared``. Never the key itself."),
        ] = None,
        idempotency_key: IdempotencyKey = None,
    ) -> Any:
        """Create or replace a machine AI gateway alias (submitter or admin).

        Apps then declare ``[ai.default] provider = "gateway"`` and
        ``model = "<alias>"``: the daemon injects the gateway URL and a per-app
        virtual key, and the provider key never enters a container. Answers
        ``enabled: false`` while ``[ai_gateway]`` is off (the alias is stored
        and serves once it is enabled). Refusals: 422 ``ai_gateway.alias_invalid``,
        ``ai_gateway.base_url_invalid`` (not https, private address, userinfo),
        ``ai_gateway.secret_ref_invalid``.
        """
        return await _set_ai_route_impl(
            _request_client(),
            alias,
            provider=provider,
            model=model,
            base_url=base_url,
            api_key_ref=api_key_ref,
            idempotency_key=idempotency_key,
        )

async def remove_ai_route(
        alias: _Alias,
        force: Annotated[
            bool,
            Field(description="true = remove even while a running app uses the alias (its "
                  "AI calls then fail with 404 ``alias_not_found``)."),
        ] = False,
        idempotency_key: IdempotencyKey = None,
    ) -> Any:
        """Remove a machine AI gateway alias (submitter or admin).

        Refused with 409 ``ai_gateway.alias_in_use`` (naming the apps) while a
        running app's ``[ai.*]`` uses it, unless ``force``.
        """
        return await _remove_ai_route_impl(
            _request_client(), alias, force=force, idempotency_key=idempotency_key
        )

async def get_ai_usage(
        service: Annotated[
            str | None,
            Field(description="Only this app's usage; omit for every app."),
        ] = None,
        days: Annotated[
            int,
            Field(description="UTC days back, today included (1-90)."),
        ] = 7,
    ) -> Any:
        """AI gateway usage per (UTC day, app, alias): requests, prompt and
        completion tokens, upstream errors. No cost estimate, no prompt trace."""
        return await _get_ai_usage_impl(_request_client(), service=service, days=days)

async def list_ai_budgets() -> Any:
        """List the monthly AI gateway token limits in force and this UTC month's use.

        Returns ``{default_tokens_month, budgets: [{service, tokens_month,
        used_tokens, month, state, own}]}``; ``state`` is ``ok``, ``warning``
        (80 %) or ``exceeded`` (the gateway answers that app 429
        ``budget_exceeded`` until the UTC month turns). ``own: false`` means
        the machine default alone applies. A non-admin sees its own apps only.
        """
        return await _list_ai_budgets_impl(_request_client())

async def set_ai_budget(
        service: Annotated[str, Field(description="The app to limit.")],
        tokens_month: Annotated[
            int,
            Field(gt=0, description="Prompt + completion tokens per UTC month, every alias "
                  "of the app summed."),
        ],
        idempotency_key: IdempotencyKey = None,
    ) -> Any:
        """Set an app's monthly AI gateway token limit.

        A submitter may only set a value at or below the limit in force (the
        app's own, else the machine default) on apps it owns: raising or
        removing a limit is for an admin or the console, 403
        ``ai_budget.raise_forbidden``. Not a spending guarantee: a
        ``provider = "api"`` binding or a key in a variable never crosses the
        gateway. Refusals: 404 ``service.not_found``, 403 ``forbidden`` (not
        your app).
        """
        return await _set_ai_budget_impl(
            _request_client(), service, tokens_month=tokens_month, idempotency_key=idempotency_key
        )
# fmt: on


TOOLS = (
    list_ai_routes,
    list_ai_provider_models,
    set_ai_route,
    remove_ai_route,
    get_ai_usage,
    list_ai_budgets,
    set_ai_budget,
)

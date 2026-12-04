"""Per-model token prices and the cost of one call.

Prices are USD per million tokens. Claude: Anthropic's published list as cached on
2026-11-03. Azure OpenAI fallback models (M14): OpenAI's published list as cached on
2026-12-04, which Azure's Global Standard deployments match; a regional or data-zone
deployment can cost more. Verify against the pricing pages before quoting figures.
Thinking tokens are billed as output tokens and are included in ``output_tokens``.
"""

from dataclasses import dataclass

TOKENS_PER_MILLION = 1_000_000


@dataclass(frozen=True, slots=True)
class ModelPrice:
    input_usd_per_million: float
    output_usd_per_million: float


PRICES: dict[str, ModelPrice] = {
    "claude-opus-5-5": ModelPrice(input_usd_per_million=4.00, output_usd_per_million=20.00),
    "claude-haiku-5-5": ModelPrice(input_usd_per_million=0.10, output_usd_per_million=0.50),
    # Azure OpenAI provider fallback (M14): models a fallback deployment may run.
    "gpt-4o-mini": ModelPrice(input_usd_per_million=0.15, output_usd_per_million=0.60),
    "gpt-4.1-mini": ModelPrice(input_usd_per_million=0.40, output_usd_per_million=1.60),
    "gpt-4.1-nano": ModelPrice(input_usd_per_million=0.10, output_usd_per_million=0.40),
    "gpt-5-mini": ModelPrice(input_usd_per_million=0.25, output_usd_per_million=2.00),
    "gpt-5-nano": ModelPrice(input_usd_per_million=0.05, output_usd_per_million=0.40),
    "gpt-6.1-sol": ModelPrice(input_usd_per_million=2.00, output_usd_per_million=10.00),
}


def _price_for(model: str, prices: dict[str, ModelPrice]) -> ModelPrice:
    if model in prices:
        return prices[model]
    for name, price in prices.items():
        if model.startswith(f"{name}-"):
            return price
    raise ValueError(f"no price configured for model {model!r}")


def is_priced(model: str, prices: dict[str, ModelPrice] = PRICES) -> bool:
    """True when a cost can be computed for ``model``, so routing can reject it up front."""
    try:
        _price_for(model, prices)
    except ValueError:
        return False
    return True


def call_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    prices: dict[str, ModelPrice] = PRICES,
) -> float:
    """Cost of one call. An unpriced model fails loudly rather than reporting $0.

    A dated or suffixed ID the API may echo back (``claude-opus-5-5-...``) is
    priced as its base model.
    """
    price = _price_for(model, prices)
    return (
        input_tokens * price.input_usd_per_million + output_tokens * price.output_usd_per_million
    ) / TOKENS_PER_MILLION

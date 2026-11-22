"""Model prices from ``config/pricing.yaml`` and the cost of one call.

Costs are compared across providers in dollars, never in tokens: the two providers use different tokenisers.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

import yaml

PRICING_PATH = Path(__file__).resolve().parents[1] / "config" / "pricing.yaml"
PER_MILLION = 1_000_000


@cache
def load_pricing(path: Path = PRICING_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def provider_pricing(provider: str) -> dict[str, Any]:
    pricing = load_pricing()
    if provider not in pricing:
        raise KeyError(f"No pricing section for provider '{provider}' in {PRICING_PATH.name}")
    return pricing[provider]


def priced_models(provider: str) -> list[str]:
    return list(provider_pricing(provider)["models"])


def cost(
    provider: str,
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    batch: bool = False,
) -> dict[str, float] | None:
    """Cost of one call in USD, broken down, or ``None`` if the model has no price.

    ``input_tokens`` is uncached input only. ``cache_write_tokens`` are written at the default TTL and
    ``cache_write_1h_tokens`` at the 1 hour TTL. ``batch`` applies the provider's Batch API discount.
    """
    section = provider_pricing(provider)
    prices = section["models"].get(model)
    if prices is None:
        return None

    prompt_tokens = input_tokens + cache_read_tokens + cache_write_tokens + cache_write_1h_tokens
    long_context = prices.get("long_context")
    if long_context and prompt_tokens > long_context["threshold"]:
        prices = long_context

    input_cost = input_tokens * prices["input"] / PER_MILLION
    output_cost = output_tokens * prices["output"] / PER_MILLION
    cache_read_cost = cache_read_tokens * prices["cache_read"] / PER_MILLION
    cache_write_cost = (
        cache_write_tokens * prices["input"] * section["cache_write_multiplier"]
        + cache_write_1h_tokens * prices["input"] * section["cache_write_1h_multiplier"]
    ) / PER_MILLION

    breakdown = {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "cache_read_cost": cache_read_cost,
        "cache_write_cost": cache_write_cost,
    }
    if batch:
        breakdown = {k: v * section["batch_discount"] for k, v in breakdown.items()}
    breakdown["total_cost"] = sum(breakdown.values())
    return breakdown

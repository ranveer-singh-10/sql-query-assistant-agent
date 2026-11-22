"""The provider interface shared by every model provider.

The agent, grader and harness call ``Provider.complete()`` and get back a ``ProviderResult``. They never call an
SDK directly. Each adapter does two things: build the provider's request and read its response. Timing, costing
and the result shape are done here once, so they are the same for every provider.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Literal, get_args

from agent.pricing import cost as estimate_cost
from agent.pricing import priced_models

# The shared reasoning scale. Each adapter maps it to its own setting and the native value is recorded too.
Reasoning = Literal["off", "low", "high"]
REASONING_LEVELS: tuple[str, ...] = get_args(Reasoning)

DEFAULT_MAX_TOKENS = 16_000


class UnsupportedSetting(ValueError):
    """The model can't run with this setting (e.g. reasoning off on a model where thinking is always on).

    Raised before any request is sent, so the harness can record the cell as not applicable rather than run
    something other than what the grid asked for.
    """


@dataclass(frozen=True)
class Usage:
    """Token counts for one call, in the same shape for every provider.

    ``input_tokens`` is uncached input only. ``reasoning_tokens`` is ``None`` when the provider doesn't report it
    separately (Anthropic counts thinking inside ``output_tokens``). Token counts are not comparable across
    providers, since they use different tokenisers; compare cost instead.
    """

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class ProviderResult:
    provider: str
    model: str
    text: str
    stop_reason: str | None
    usage: Usage
    cost: dict[str, float] | None  # USD breakdown from config/pricing.yaml; None if the model has no price
    latency_s: float
    response_id: str | None
    reasoning: Reasoning
    reasoning_native: dict[str, Any]  # the provider's own request parameters for that reasoning level
    cache: bool

    def as_row(self) -> dict[str, Any]:
        """One flat dict per call, ready for a results CSV."""
        row = {k: v for k, v in asdict(self).items() if k not in ("usage", "cost", "reasoning_native")}
        row.update(asdict(self.usage))
        row["total_cost"] = self.cost["total_cost"] if self.cost else None
        row["reasoning_native"] = repr(self.reasoning_native)
        return row


@dataclass(frozen=True)
class ParsedResponse:
    """What an adapter reads out of its provider's response."""

    text: str
    stop_reason: str | None
    usage: Usage
    response_id: str | None


class Provider(ABC):
    name: str
    api_key_env: str

    def __init__(self, client: Any = None) -> None:
        # A client can be passed in (tests use a fake); otherwise one is created on first use, so building a
        # Provider needs no API key
        self._client = client

    def configured(self) -> bool:
        return bool(os.environ.get(self.api_key_env))

    def models(self) -> list[str]:
        return priced_models(self.name)

    @property
    def client(self) -> Any:
        if self._client is None:
            if not self.configured():
                raise RuntimeError(f"{self.api_key_env} isn't set: add it to .env")
            self._client = self._make_client()
        return self._client

    def complete(
        self,
        model: str,
        system: str,
        user: str,
        *,
        reasoning: Reasoning = "off",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        cache: bool = False,
    ) -> ProviderResult:
        """Send one request and return the reply with its tokens, cost and latency."""
        if reasoning not in REASONING_LEVELS:
            raise ValueError(f"reasoning must be one of {REASONING_LEVELS}, not {reasoning!r}")
        native = self.reasoning_params(model, reasoning)

        start = time.perf_counter()
        response = self._send(model, system, user, native=native, max_tokens=max_tokens, cache=cache)
        latency_s = time.perf_counter() - start

        parsed = self._parse(response)
        u = parsed.usage
        return ProviderResult(
            provider=self.name,
            model=model,
            text=parsed.text,
            stop_reason=parsed.stop_reason,
            usage=u,
            cost=estimate_cost(
                self.name,
                model,
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cache_read_tokens=u.cache_read_tokens,
                cache_write_tokens=u.cache_write_tokens,
                cache_write_1h_tokens=u.cache_write_1h_tokens,
            ),
            latency_s=latency_s,
            response_id=parsed.response_id,
            reasoning=reasoning,
            reasoning_native=native,
            cache=cache,
        )

    @abstractmethod
    def _make_client(self) -> Any: ...

    @abstractmethod
    def reasoning_params(self, model: str, reasoning: Reasoning) -> dict[str, Any]:
        """The request parameters for this reasoning level, or ``UnsupportedSetting``."""

    @abstractmethod
    def _send(
        self, model: str, system: str, user: str, *, native: dict[str, Any], max_tokens: int, cache: bool
    ) -> Any: ...

    @abstractmethod
    def _parse(self, response: Any) -> ParsedResponse: ...

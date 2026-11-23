"""The provider interface shared by every model provider.

The agent, grader and harness call ``Provider.complete()`` (real time) or the batch methods and get back
``ProviderResult``s. They never call an SDK directly. Each adapter does three things: build the provider's
request parameters, send them (one at a time or as a batch), and read the response. Timing, costing and the
result shape are done here once, so they are the same for every provider.

Real-time and batch calls send exactly the same request body, so the only differences between the two modes
are price (the batch discount) and latency (not meaningful for a batch).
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
    latency_s: float | None  # None for batch calls
    response_id: str | None
    reasoning: Reasoning
    reasoning_native: dict[str, Any]  # the provider's own request parameters for that reasoning level
    cache: bool
    batch: bool = False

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


@dataclass(frozen=True)
class BatchRequest:
    """One request in a batch. ``custom_id`` must be unique in the batch: letters, digits, _ and - only."""

    custom_id: str
    model: str
    system: str
    user: str
    reasoning: Reasoning = "off"
    max_tokens: int = DEFAULT_MAX_TOKENS
    cache: bool = False


@dataclass(frozen=True)
class BatchStatus:
    done: bool  # results (complete or partial) can be fetched
    state: str  # the provider's own status
    succeeded: int = 0
    failed: int = 0
    pending: int = 0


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

    def _check(self, reasoning: str, model: str) -> dict[str, Any]:
        if reasoning not in REASONING_LEVELS:
            raise ValueError(f"reasoning must be one of {REASONING_LEVELS}, not {reasoning!r}")
        return self.reasoning_params(model, reasoning)  # type: ignore[arg-type]

    def _result(
        self, parsed: ParsedResponse, model: str, reasoning: Reasoning, native: dict[str, Any], cache: bool,
        latency_s: float | None, batch: bool,
    ) -> ProviderResult:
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
                batch=batch,
            ),
            latency_s=latency_s,
            response_id=parsed.response_id,
            reasoning=reasoning,
            reasoning_native=native,
            cache=cache,
            batch=batch,
        )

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
        native = self._check(reasoning, model)
        params = self._params(model, system, user, native=native, max_tokens=max_tokens, cache=cache)
        start = time.perf_counter()
        response = self._send(params)
        latency_s = time.perf_counter() - start
        return self._result(self._parse(response), model, reasoning, native, cache, latency_s, batch=False)

    # --- Batch API -----------------------------------------------------------------------------------------

    def submit_batch(self, requests: list[BatchRequest]) -> str:
        """Submit requests as one batch; returns the provider's batch id. Raises UnsupportedSetting first."""
        if not requests:
            raise ValueError("a batch needs at least one request")
        if len({r.custom_id for r in requests}) != len(requests):
            raise ValueError("custom_id must be unique within a batch")
        bodies = []
        for r in requests:
            native = self._check(r.reasoning, r.model)
            params = self._params(r.model, r.system, r.user, native=native, max_tokens=r.max_tokens, cache=r.cache)
            bodies.append((r.custom_id, params))
        return self._submit_batch(bodies)

    def batch_results(self, batch_id: str, requests: list[BatchRequest]) -> dict[str, ProviderResult | str]:
        """Results of a finished batch by custom_id: a ProviderResult, or an error message for that request.

        Requests with no result at all (e.g. the batch expired first) are reported as errors too.
        """
        by_id = {r.custom_id: r for r in requests}
        out: dict[str, ProviderResult | str] = {}
        for custom_id, response, error in self._fetch_batch(batch_id):
            r = by_id.get(custom_id)
            if r is None:
                continue
            if error is not None:
                out[custom_id] = error
                continue
            native = self.reasoning_params(r.model, r.reasoning)
            out[custom_id] = self._result(self._parse(response), r.model, r.reasoning, native, r.cache, None, True)
        for custom_id in by_id:
            out.setdefault(custom_id, "no result returned (the batch may have expired or been cancelled)")
        return out

    @abstractmethod
    def batch_status(self, batch_id: str) -> BatchStatus: ...

    # --- What each adapter provides ------------------------------------------------------------------------

    @abstractmethod
    def _make_client(self) -> Any: ...

    @abstractmethod
    def reasoning_params(self, model: str, reasoning: Reasoning) -> dict[str, Any]:
        """The request parameters for this reasoning level, or ``UnsupportedSetting``."""

    @abstractmethod
    def _params(
        self, model: str, system: str, user: str, *, native: dict[str, Any], max_tokens: int, cache: bool
    ) -> dict[str, Any]:
        """The request body, the same for a real-time call and a batch entry."""

    @abstractmethod
    def _send(self, params: dict[str, Any]) -> Any: ...

    @abstractmethod
    def _parse(self, response: Any) -> ParsedResponse: ...

    @abstractmethod
    def _submit_batch(self, bodies: list[tuple[str, dict[str, Any]]]) -> str: ...

    @abstractmethod
    def _fetch_batch(self, batch_id: str) -> list[tuple[str, Any, str | None]]:
        """(custom_id, response object or None, error message or None) for each result in the batch."""

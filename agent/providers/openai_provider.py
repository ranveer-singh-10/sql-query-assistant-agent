"""OpenAI models through the Responses API."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from .base import ParsedResponse, Provider, Reasoning, UnsupportedSetting, Usage

# Models that reject reasoning effort "none" (per https://developers.openai.com/api/docs/guides/reasoning,
# checked 2026-11-22). The guide doesn't say for gpt-6-sol, gpt-6.1-terra or gpt-6-luna; they're assumed to
# accept "none" until a live call says otherwise.
_NO_REASONING_OFF = ("gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-")


class OpenAIProvider(Provider):
    name = "openai"
    api_key_env = "OPENAI_API_KEY"

    def _make_client(self) -> OpenAI:
        return OpenAI()

    def reasoning_params(self, model: str, reasoning: Reasoning) -> dict[str, Any]:
        if reasoning == "off":
            if model.startswith(_NO_REASONING_OFF):
                raise UnsupportedSetting(f"{model} can't run with reasoning off")
            return {"reasoning": {"effort": "none"}}
        return {"reasoning": {"effort": reasoning}}

    def _send(
        self, model: str, system: str, user: str, *, native: dict[str, Any], max_tokens: int, cache: bool
    ) -> Any:
        # OpenAI caches repeated prompt prefixes by itself, so `cache` changes nothing in the request; it is only
        # recorded. Cached tokens are still read from the usage below.
        return self.client.responses.create(
            model=model,
            instructions=system,
            input=[{"role": "user", "content": user}],
            max_output_tokens=max_tokens,
            **native,
        )

    def _parse(self, response: Any) -> ParsedResponse:
        u = response.usage
        in_detail = u.input_tokens_details
        out_detail = u.output_tokens_details
        cache_read = (in_detail.cached_tokens or 0) if in_detail else 0
        cache_write = (getattr(in_detail, "cache_write_tokens", 0) or 0) if in_detail else 0
        if response.status == "incomplete" and response.incomplete_details:
            stop_reason = response.incomplete_details.reason  # e.g. "max_output_tokens"
        else:
            stop_reason = response.status
        return ParsedResponse(
            text=response.output_text,
            stop_reason=stop_reason,
            usage=Usage(
                # OpenAI's input_tokens includes cached tokens; keep uncached input only, as for Anthropic
                input_tokens=max((u.input_tokens or 0) - cache_read - cache_write, 0),
                output_tokens=u.output_tokens or 0,  # includes reasoning tokens, billed as output
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                reasoning_tokens=(out_detail.reasoning_tokens or 0) if out_detail else 0,
            ),
            response_id=response.id,
        )

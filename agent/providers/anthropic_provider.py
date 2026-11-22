"""Claude models through the Anthropic Messages API."""

from __future__ import annotations

from typing import Any

from anthropic import Anthropic

from .base import ParsedResponse, Provider, Reasoning, UnsupportedSetting, Usage

# Thinking can't be turned off on these: {"type": "disabled"} returns a 400 at every effort level
_ALWAYS_THINKING = ("claude-opus-5-5", "claude-fable-", "claude-mythos-")
# Sonnet 5.5 rejects "disabled"; "between_tools" is its thinking-off mode
_BETWEEN_TOOLS_OFF = ("claude-sonnet-5-5",)
# Haiku 4.5 predates adaptive thinking and effort, so only "off" is offered
_NO_ADAPTIVE = ("claude-haiku-4-5",)


class AnthropicProvider(Provider):
    name = "anthropic"
    api_key_env = "ANTHROPIC_API_KEY"

    def _make_client(self) -> Anthropic:
        return Anthropic()

    def reasoning_params(self, model: str, reasoning: Reasoning) -> dict[str, Any]:
        if reasoning == "off":
            if model.startswith(_ALWAYS_THINKING):
                raise UnsupportedSetting(f"{model} can't run with thinking off")
            if model.startswith(_BETWEEN_TOOLS_OFF):
                return {"thinking": {"type": "between_tools"}}
            return {"thinking": {"type": "disabled"}}
        if model.startswith(_NO_ADAPTIVE):
            raise UnsupportedSetting(f"{model} has no adaptive thinking or effort setting")
        return {"thinking": {"type": "adaptive"}, "output_config": {"effort": reasoning}}

    def _send(
        self, model: str, system: str, user: str, *, native: dict[str, Any], max_tokens: int, cache: bool
    ) -> Any:
        # No temperature: the API rejects sampling parameters with a 400.
        # No server-side refusal fallback: another model answering under this model's name would skew both
        # accuracy and cost, so a refusal is recorded as stop_reason="refusal" instead.
        system_block: dict[str, Any] = {"type": "text", "text": system}
        if cache:
            # Caches the system prompt (schema + data dictionary), which is the same for every request
            system_block["cache_control"] = {"type": "ephemeral"}
        return self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=[system_block],
            messages=[{"role": "user", "content": user}],
            **native,
        )

    def _parse(self, response: Any) -> ParsedResponse:
        u = response.usage
        cache_write = u.cache_creation_input_tokens or 0
        # Split cache writes by TTL when the API reports it, otherwise assume the default 5 minute TTL
        detail = getattr(u, "cache_creation", None)
        if detail is not None:
            write_5m = detail.ephemeral_5m_input_tokens or 0
            write_1h = detail.ephemeral_1h_input_tokens or 0
        else:
            write_5m, write_1h = cache_write, 0
        return ParsedResponse(
            text="\n".join(block.text for block in response.content if block.type == "text"),
            stop_reason=response.stop_reason,
            usage=Usage(
                input_tokens=u.input_tokens or 0,
                output_tokens=u.output_tokens or 0,
                cache_read_tokens=u.cache_read_input_tokens or 0,
                cache_write_tokens=write_5m,
                cache_write_1h_tokens=write_1h,
                reasoning_tokens=None,  # included in output_tokens, not reported separately
            ),
            response_id=response.id,
        )

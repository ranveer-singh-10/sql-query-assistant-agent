"""Claude models through the Anthropic Messages API."""

from __future__ import annotations

from typing import Any

from anthropic import Anthropic

from .base import BatchStatus, ParsedResponse, Provider, Reasoning, UnsupportedSetting, Usage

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

    def _params(
        self, model: str, system: str, user: str, *, native: dict[str, Any], max_tokens: int, cache: bool
    ) -> dict[str, Any]:
        # No temperature: the API rejects sampling parameters with a 400.
        # No server-side refusal fallback: another model answering under this model's name would skew both
        # accuracy and cost, so a refusal is recorded as stop_reason="refusal" instead.
        system_block: dict[str, Any] = {"type": "text", "text": system}
        if cache:
            # Caches the system prompt (schema + data dictionary), which is the same for every request
            system_block["cache_control"] = {"type": "ephemeral"}
        return {
            "model": model,
            "max_tokens": max_tokens,
            "system": [system_block],
            "messages": [{"role": "user", "content": user}],
            **native,
        }

    def _send(self, params: dict[str, Any]) -> Any:
        return self.client.messages.create(**params)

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

    # --- Message Batches API -------------------------------------------------------------------------------

    def _submit_batch(self, bodies: list[tuple[str, dict[str, Any]]]) -> str:
        batch = self.client.messages.batches.create(
            requests=[{"custom_id": custom_id, "params": params} for custom_id, params in bodies]
        )
        return batch.id

    def batch_status(self, batch_id: str) -> BatchStatus:
        b = self.client.messages.batches.retrieve(batch_id)
        c = b.request_counts
        return BatchStatus(
            done=b.processing_status == "ended",
            state=b.processing_status,
            succeeded=c.succeeded,
            failed=c.errored + c.canceled + c.expired,
            pending=c.processing,
        )

    def _fetch_batch(self, batch_id: str) -> list[tuple[str, Any, str | None]]:
        out = []
        for entry in self.client.messages.batches.results(batch_id):
            result = entry.result
            if result.type == "succeeded":
                out.append((entry.custom_id, result.message, None))
            elif result.type == "errored":
                error = getattr(result.error, "error", result.error)
                out.append((entry.custom_id, None, f"errored: {getattr(error, 'message', error)}"))
            else:
                out.append((entry.custom_id, None, result.type))  # canceled / expired
        return out

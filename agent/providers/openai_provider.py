"""OpenAI models through the Responses API."""

from __future__ import annotations

import json
from typing import Any

from openai import OpenAI
from openai._models import construct_type  # private, but it is how the SDK builds its own responses
from openai.types.responses import Response

from .base import BatchStatus, ParsedResponse, Provider, Reasoning, UnsupportedSetting, Usage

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

    def _params(
        self, model: str, system: str, user: str, *, native: dict[str, Any], max_tokens: int, cache: bool
    ) -> dict[str, Any]:
        # OpenAI caches repeated prompt prefixes by itself, so `cache` changes nothing in the request; it is only
        # recorded. Cached tokens are still read from the usage below.
        return {
            "model": model,
            "instructions": system,
            "input": [{"role": "user", "content": user}],
            "max_output_tokens": max_tokens,
            **native,
        }

    def _send(self, params: dict[str, Any]) -> Any:
        return self.client.responses.create(**params)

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

    # --- Batch API (a JSONL file of /v1/responses requests) ------------------------------------------------

    def _submit_batch(self, bodies: list[tuple[str, dict[str, Any]]]) -> str:
        lines = [
            json.dumps({"custom_id": custom_id, "method": "POST", "url": "/v1/responses", "body": params})
            for custom_id, params in bodies
        ]
        upload = self.client.files.create(file=("batch.jsonl", "\n".join(lines).encode("utf-8")), purpose="batch")
        batch = self.client.batches.create(
            input_file_id=upload.id, endpoint="/v1/responses", completion_window="24h"
        )
        return batch.id

    def batch_status(self, batch_id: str) -> BatchStatus:
        b = self.client.batches.retrieve(batch_id)
        c = b.request_counts
        total, completed, failed = (c.total, c.completed, c.failed) if c else (0, 0, 0)
        return BatchStatus(
            done=b.status in ("completed", "failed", "expired", "cancelled"),
            state=b.status,
            succeeded=completed,
            failed=failed,
            pending=max(total - completed - failed, 0),
        )

    def _fetch_batch(self, batch_id: str) -> list[tuple[str, Any, str | None]]:
        b = self.client.batches.retrieve(batch_id)
        out = []
        for file_id in (b.output_file_id, b.error_file_id):
            if not file_id:
                continue
            for line in self.client.files.content(file_id).text.splitlines():
                if not line.strip():
                    continue
                entry = json.loads(line)
                response = entry.get("response") or {}
                if entry.get("error") or response.get("status_code") != 200:
                    error = entry.get("error") or response.get("body", {}).get("error") or response
                    message = error.get("message", error) if isinstance(error, dict) else error
                    out.append((entry["custom_id"], None, f"errored: {message}"))
                else:
                    # Built leniently, exactly as the SDK builds a real-time response (strict validation rejects bodies
                    # that leave out fields the real-time path tolerates)
                    out.append((entry["custom_id"], construct_type(type_=Response, value=response["body"]), None))
        return out

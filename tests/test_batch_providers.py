"""Batch API support in both providers, with fake SDK clients: no network calls, no spend."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from agent.providers import AnthropicProvider, OpenAIProvider, UnsupportedSetting
from agent.providers.base import BatchRequest

REQUESTS = [
    BatchRequest("r0", "claude-haiku-5-5", "SYSTEM", "Q0", cache=True),
    BatchRequest("r1", "claude-haiku-5-5", "SYSTEM", "Q1", cache=True),
    BatchRequest("r2", "claude-haiku-5-5", "SYSTEM", "Q2", cache=True),
]


# ---------- Anthropic ----------


def anthropic_message(text, input_tokens=100, cache_read=5000):
    return NS(
        id=f"msg_{text}", stop_reason="end_turn", content=[NS(type="text", text=text)],
        usage=NS(input_tokens=input_tokens, output_tokens=50, cache_read_input_tokens=cache_read,
                 cache_creation_input_tokens=0, cache_creation=None),
    )


class FakeAnthropicBatches:
    def __init__(self):
        self.created = None

    def create(self, requests):
        self.created = list(requests)
        return NS(id="msgbatch_1")

    def retrieve(self, batch_id):
        return NS(processing_status="ended",
                  request_counts=NS(succeeded=1, errored=1, canceled=0, expired=0, processing=0))

    def results(self, batch_id):
        return [
            NS(custom_id="r0", result=NS(type="succeeded", message=anthropic_message("A0"))),
            NS(custom_id="r1", result=NS(type="errored", error=NS(error=NS(message="overloaded")))),
            # r2: no result at all
        ]


@pytest.fixture
def anthropic():
    batches = FakeAnthropicBatches()
    return AnthropicProvider(client=NS(messages=NS(batches=batches))), batches


def test_anthropic_batch_sends_the_same_body_as_real_time(anthropic):
    provider, batches = anthropic
    assert provider.submit_batch(REQUESTS) == "msgbatch_1"
    first = batches.created[0]
    assert first["custom_id"] == "r0"
    assert first["params"] == provider._params(
        "claude-haiku-5-5", "SYSTEM", "Q0", native={"thinking": {"type": "disabled"}}, max_tokens=16_000, cache=True
    )
    assert first["params"]["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_anthropic_batch_status_and_results(anthropic):
    provider, _ = anthropic
    status = provider.batch_status("msgbatch_1")
    assert status.done and (status.succeeded, status.failed) == (1, 1)
    results = provider.batch_results("msgbatch_1", REQUESTS)
    ok = results["r0"]
    assert ok.text == "A0" and ok.batch and ok.latency_s is None
    # Haiku 5.5: 100 x $0.10 + 50 x $0.50 + 5000 x $0.01 per million, half price in a batch
    assert ok.cost["total_cost"] == pytest.approx((100 * 0.10 + 50 * 0.50 + 5000 * 0.01) / 1e6 * 0.5)
    assert results["r1"] == "errored: overloaded"
    assert results["r2"].startswith("no result returned")


def test_batch_rejects_unsupported_settings_before_sending(anthropic):
    provider, batches = anthropic
    with pytest.raises(UnsupportedSetting):
        provider.submit_batch([BatchRequest("r0", "claude-opus-5-5", "S", "U", reasoning="off")])
    assert batches.created is None


def test_batch_rejects_duplicate_ids_and_empty(anthropic):
    provider, _ = anthropic
    with pytest.raises(ValueError, match="unique"):
        provider.submit_batch([REQUESTS[0], REQUESTS[0]])
    with pytest.raises(ValueError, match="at least one"):
        provider.submit_batch([])


# ---------- OpenAI ----------


def openai_body(text, cached=3000):
    return {
        "id": f"resp_{text}", "object": "response", "created_at": 0, "model": "gpt-6-luna", "status": "completed",
        "output": [{"type": "message", "id": "m", "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": text, "annotations": []}]}],
        "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 3100, "output_tokens": 40, "total_tokens": 3140,
                  "input_tokens_details": {"cached_tokens": cached}, "output_tokens_details": {"reasoning_tokens": 0}},
    }


class FakeOpenAI:
    def __init__(self):
        self.uploaded = None
        self.batch_args = None
        output = "\n".join(json.dumps(x) for x in [
            {"id": "b1", "custom_id": "r0", "response": {"status_code": 200, "body": openai_body("A0")}, "error": None},
        ])
        errors = json.dumps({"id": "b2", "custom_id": "r1", "error": None,
                             "response": {"status_code": 400, "body": {"error": {"message": "bad request"}}}})
        self.files = NS(create=self._upload, content=lambda fid: NS(text={"out": output, "err": errors}[fid]))
        self.batches = NS(create=self._create, retrieve=lambda bid: NS(
            status="completed", output_file_id="out", error_file_id="err",
            request_counts=NS(total=3, completed=1, failed=1)))

    def _upload(self, file, purpose):
        self.uploaded = (file, purpose)
        return NS(id="file_1")

    def _create(self, **kwargs):
        self.batch_args = kwargs
        return NS(id="batch_1")


OPENAI_REQUESTS = [BatchRequest(f"r{i}", "gpt-6-luna", "SYSTEM", f"Q{i}") for i in range(3)]


def test_openai_batch_uploads_jsonl_of_responses_requests():
    client = FakeOpenAI()
    provider = OpenAIProvider(client=client)
    assert provider.submit_batch(OPENAI_REQUESTS) == "batch_1"
    (name, content), purpose = client.uploaded
    lines = [json.loads(line) for line in content.decode().splitlines()]
    assert purpose == "batch" and len(lines) == 3
    assert lines[0]["url"] == "/v1/responses" and lines[0]["method"] == "POST"
    assert lines[0]["body"] == provider._params("gpt-6-luna", "SYSTEM", "Q0", native={"reasoning": {"effort": "none"}},
                                                max_tokens=16_000, cache=False)
    assert client.batch_args == {"input_file_id": "file_1", "endpoint": "/v1/responses", "completion_window": "24h"}


def test_openai_batch_status_and_results():
    provider = OpenAIProvider(client=FakeOpenAI())
    status = provider.batch_status("batch_1")
    assert status.done and (status.succeeded, status.failed, status.pending) == (1, 1, 1)
    results = provider.batch_results("batch_1", OPENAI_REQUESTS)
    ok = results["r0"]
    assert ok.text == "A0" and ok.batch and ok.latency_s is None
    assert (ok.usage.input_tokens, ok.usage.cache_read_tokens) == (100, 3000)
    assert results["r1"] == "errored: bad request"
    assert results["r2"].startswith("no result returned")

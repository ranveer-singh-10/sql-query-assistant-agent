"""Provider tests with fake SDK clients: no network calls, no spend."""

from dataclasses import fields
from types import SimpleNamespace as NS

import pytest

from agent.providers import (
    AnthropicProvider,
    OpenAIProvider,
    UnsupportedSetting,
    Usage,
    default_models,
    get_provider,
    provider_for,
)
from agent.providers.base import ProviderResult


class FakeEndpoint:
    """Records the request and returns a canned response."""

    def __init__(self, response):
        self.response = response
        self.request = None

    def create(self, **kwargs):
        self.request = kwargs
        return self.response


def anthropic_response(**usage):
    defaults = dict(
        input_tokens=1000,
        output_tokens=200,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        cache_creation=None,
    )
    return NS(
        id="msg_123",
        stop_reason="end_turn",
        content=[
            NS(type="thinking", thinking=""),
            NS(type="text", text="SELECT 1"),
            NS(type="text", text="FROM items"),
        ],
        usage=NS(**{**defaults, **usage}),
    )


def openai_response(input_tokens=1000, cached=0, output_tokens=200, reasoning=50, status="completed"):
    return NS(
        id="resp_123",
        status=status,
        incomplete_details=NS(reason="max_output_tokens") if status == "incomplete" else None,
        output_text="SELECT 1",
        usage=NS(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_tokens_details=NS(cached_tokens=cached),
            output_tokens_details=NS(reasoning_tokens=reasoning),
        ),
    )


def make_anthropic(response):
    endpoint = FakeEndpoint(response)
    return AnthropicProvider(client=NS(messages=endpoint)), endpoint


def make_openai(response):
    endpoint = FakeEndpoint(response)
    return OpenAIProvider(client=NS(responses=endpoint)), endpoint


# ---------- Result shape ----------


def test_both_providers_return_the_same_result_shape():
    a, _ = make_anthropic(anthropic_response())
    o, _ = make_openai(openai_response())
    ra = a.complete("claude-haiku-5-5", "system", "question", reasoning="low")
    ro = o.complete("gpt-6-luna", "system", "question", reasoning="low")
    for r in (ra, ro):
        assert isinstance(r, ProviderResult)
        assert isinstance(r.usage, Usage)
        assert r.latency_s >= 0
        assert r.response_id
        assert r.cost["total_cost"] > 0
    assert ra.as_row().keys() == ro.as_row().keys()
    assert "reasoning_tokens" in ra.as_row()


def test_anthropic_reasoning_tokens_is_none_not_missing():
    a, _ = make_anthropic(anthropic_response())
    r = a.complete("claude-haiku-5-5", "s", "u", reasoning="high")
    assert r.usage.reasoning_tokens is None
    assert "reasoning_tokens" in {f.name for f in fields(Usage)}


def test_anthropic_joins_text_blocks_with_newline():
    a, _ = make_anthropic(anthropic_response())
    assert a.complete("claude-haiku-5-5", "s", "u").text == "SELECT 1\nFROM items"


# ---------- Anthropic request ----------


def test_anthropic_cache_puts_breakpoint_on_system_block():
    a, endpoint = make_anthropic(anthropic_response())
    a.complete("claude-haiku-5-5", "schema here", "u", cache=True)
    assert endpoint.request["system"] == [
        {"type": "text", "text": "schema here", "cache_control": {"type": "ephemeral"}}
    ]
    a.complete("claude-haiku-5-5", "schema here", "u", cache=False)
    assert "cache_control" not in endpoint.request["system"][0]


def test_anthropic_never_sends_temperature():
    a, endpoint = make_anthropic(anthropic_response())
    a.complete("claude-haiku-5-5", "s", "u")
    assert "temperature" not in endpoint.request


def test_anthropic_cache_writes_split_by_ttl():
    response = anthropic_response(
        input_tokens=0,
        output_tokens=0,
        cache_creation_input_tokens=3000,
        cache_creation=NS(ephemeral_5m_input_tokens=1000, ephemeral_1h_input_tokens=2000),
    )
    a, _ = make_anthropic(response)
    r = a.complete("claude-opus-5-5", "s", "u", reasoning="low")
    assert (r.usage.cache_write_tokens, r.usage.cache_write_1h_tokens) == (1000, 2000)
    assert r.cost["cache_write_cost"] == pytest.approx((1000 * 4 * 1.25 + 2000 * 4 * 2.0) / 1e6)


# ---------- Reasoning mapping ----------


@pytest.mark.parametrize(
    "model, expected",
    [
        ("claude-haiku-5-5", {"thinking": {"type": "disabled"}}),
        ("claude-opus-5", {"thinking": {"type": "disabled"}}),
        ("claude-sonnet-5-5", {"thinking": {"type": "between_tools"}}),
    ],
)
def test_anthropic_reasoning_off(model, expected):
    assert AnthropicProvider().reasoning_params(model, "off") == expected


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-fable-5-2", "claude-fable-5-1"])
def test_anthropic_off_unsupported_where_thinking_is_always_on(model):
    with pytest.raises(UnsupportedSetting):
        AnthropicProvider().reasoning_params(model, "off")


def test_anthropic_low_high_use_adaptive_thinking_and_effort():
    p = AnthropicProvider()
    assert p.reasoning_params("claude-opus-5-5", "high") == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }


def test_unsupported_setting_sends_nothing():
    a, endpoint = make_anthropic(anthropic_response())
    with pytest.raises(UnsupportedSetting):
        a.complete("claude-opus-5-5", "s", "u", reasoning="off")
    assert endpoint.request is None


def test_reasoning_native_is_recorded():
    a, _ = make_anthropic(anthropic_response())
    r = a.complete("claude-sonnet-5-5", "s", "u", reasoning="off")
    assert r.reasoning == "off"
    assert r.reasoning_native == {"thinking": {"type": "between_tools"}}


def test_openai_reasoning_mapping():
    p = OpenAIProvider()
    assert p.reasoning_params("gpt-6-luna", "off") == {"reasoning": {"effort": "none"}}
    assert p.reasoning_params("gpt-6-luna", "high") == {"reasoning": {"effort": "high"}}
    with pytest.raises(UnsupportedSetting):
        p.reasoning_params("gpt-6-astra", "off")


def test_invalid_reasoning_level():
    a, _ = make_anthropic(anthropic_response())
    with pytest.raises(ValueError):
        a.complete("claude-haiku-5-5", "s", "u", reasoning="medium")


# ---------- OpenAI usage ----------


def test_openai_subtracts_cached_tokens_and_reports_reasoning():
    o, endpoint = make_openai(openai_response(input_tokens=1000, cached=600, reasoning=50))
    r = o.complete("gpt-6-luna", "system", "u", reasoning="low")
    assert r.usage.input_tokens == 400
    assert r.usage.cache_read_tokens == 600
    assert r.usage.reasoning_tokens == 50
    assert endpoint.request["instructions"] == "system"


def test_openai_incomplete_stop_reason():
    o, _ = make_openai(openai_response(status="incomplete"))
    assert o.complete("gpt-6-luna", "s", "u", reasoning="low").stop_reason == "max_output_tokens"


# ---------- Registry ----------


def test_provider_for():
    assert provider_for("claude-opus-5-5") == "anthropic"
    assert provider_for("gpt-6-luna") == "openai"
    assert provider_for("claude-not-priced") == "anthropic"
    with pytest.raises(ValueError):
        provider_for("llama-9")


def test_default_models_empty_list_gives_no_models():
    assert default_models([]) == []


def test_default_models_skips_unconfigured(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    models = default_models()
    assert "claude-opus-5-5" in models
    assert not any(m.startswith("gpt-") for m in models)


def test_default_models_named_provider_included_even_if_unconfigured(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "gpt-6-luna" in default_models(["openai"])


def test_unknown_provider():
    with pytest.raises(ValueError):
        get_provider("openrouter")


def test_missing_key_fails_clearly(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIProvider().complete("gpt-6-luna", "s", "u", reasoning="low")

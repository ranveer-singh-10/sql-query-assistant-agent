from datetime import date

import pytest

from agent.pricing import cost, load_pricing, priced_models


def test_every_provider_has_source_and_check_date():
    for name, section in load_pricing().items():
        assert section["source_url"].startswith("https://"), name
        assert isinstance(section["last_checked"], date), name


def test_every_model_has_the_three_prices():
    for section in load_pricing().values():
        for model, prices in section["models"].items():
            assert {"input", "output", "cache_read"} <= prices.keys(), model


def test_sonnet_5_5_cache_read_is_0_05x_input():
    prices = load_pricing()["anthropic"]["models"]["claude-sonnet-5-5"]
    assert prices["cache_read"] == pytest.approx(prices["input"] * 0.05)


def test_unpriced_model_returns_none():
    assert cost("anthropic", "claude-unknown", input_tokens=1, output_tokens=1) is None


def test_basic_cost():
    c = cost("anthropic", "claude-opus-5-5", input_tokens=1_000_000, output_tokens=1_000_000)
    assert c["input_cost"] == pytest.approx(4.00)
    assert c["output_cost"] == pytest.approx(20.00)
    assert c["total_cost"] == pytest.approx(24.00)


def test_cache_read_and_write_split_by_ttl():
    c = cost(
        "anthropic",
        "claude-opus-5-5",
        input_tokens=0,
        output_tokens=0,
        cache_read_tokens=1_000_000,
        cache_write_tokens=1_000_000,
        cache_write_1h_tokens=1_000_000,
    )
    assert c["cache_read_cost"] == pytest.approx(0.20)
    assert c["cache_write_cost"] == pytest.approx(4.00 * 1.25 + 4.00 * 2.0)


def test_haiku_long_context_switch_counts_cached_tokens():
    short = cost("anthropic", "claude-haiku-5-5", input_tokens=100_000, output_tokens=0)
    assert short["input_cost"] == pytest.approx(0.01)
    # 60K uncached + 50K cache reads is over the 100K threshold, so every token is at the higher rate
    long = cost("anthropic", "claude-haiku-5-5", input_tokens=60_000, output_tokens=0, cache_read_tokens=50_000)
    assert long["input_cost"] == pytest.approx(60_000 * 0.50 / 1e6)
    assert long["cache_read_cost"] == pytest.approx(50_000 * 0.05 / 1e6)


def test_openai_long_context_above_272k():
    c = cost("openai", "gpt-6-luna", input_tokens=300_000, output_tokens=0)
    assert c["input_cost"] == pytest.approx(300_000 * 0.20 / 1e6)


def test_batch_halves_everything():
    full = cost("openai", "gpt-6-sol", input_tokens=1000, output_tokens=1000, cache_read_tokens=1000)
    half = cost("openai", "gpt-6-sol", input_tokens=1000, output_tokens=1000, cache_read_tokens=1000, batch=True)
    assert half["total_cost"] == pytest.approx(full["total_cost"] / 2)


def test_priced_models_lists_both_providers():
    assert "claude-fable-5-2" in priced_models("anthropic")
    assert "gpt-6-luna" in priced_models("openai")

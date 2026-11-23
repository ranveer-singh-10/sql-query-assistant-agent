"""The summariser, on a small hand-made results file."""

from __future__ import annotations

import pytest

from evals.run import append_rows
from evals.summarise import consistency, load_results, main, summarise, wilson


def row(model, qid, repeat, correct, cost, *, tier=1, expected="answer", kind="report", verdict=None,
        outcome="answered", latency=1.0, mode="realtime", strict=None):
    provider = "anthropic" if model.startswith("claude") else "openai"
    return {
        "run_id": "t", "mode": mode, "key": f"{model}|{qid}|{repeat}", "question_id": qid, "tier": tier,
        "expected": expected, "kind": kind, "repeat": repeat, "provider": provider, "model": model,
        "grounding": "full", "reasoning": "off", "cache": True, "retries": 2, "outcome": outcome,
        "verdict": verdict or ("correct" if correct else "wrong_result"), "correct": correct,
        "strict_correct": correct if strict is None else strict, "total_cost": cost, "latency_s": latency,
        "retries_used": 0, "attempts": 1,
    }


@pytest.fixture
def results(tmp_path):
    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    rows = [
        # Cheap model: 2 of 4 right, inconsistent on Q1
        row("gpt-6-luna", "Q1", 1, True, 0.001, latency=1.0),
        row("gpt-6-luna", "Q1", 2, False, 0.001, latency=3.0),
        row("gpt-6-luna", "Q2", 1, True, 0.001, tier=2, latency=2.0, strict=False),
        row("gpt-6-luna", "Q2", 2, False, 0.001, tier=2, verdict="over_refusal", outcome="refused", kind=None),
        # Dearer model: 4 of 4 right, consistent
        row("claude-sonnet-5-5", "Q1", 1, True, 0.01),
        row("claude-sonnet-5-5", "Q1", 2, True, 0.01),
        row("claude-sonnet-5-5", "Q2", 1, True, 0.01, tier=2),
        row("claude-sonnet-5-5", "Q2", 2, True, 0.01, tier=2),
        # Left out of every rate
        row("claude-opus-5-5", "Q1", 1, None, None, outcome="not_applicable", verdict="not_applicable"),
        row("gpt-6-luna", "Q3", 1, None, None, outcome="api_error", verdict="api_error"),
    ]
    append_rows(run_dir, rows)
    return run_dir


def by_model(summary):
    return summary.set_index("model")


def test_rates_costs_and_exclusions(results):
    s = by_model(summarise(load_results([results])))
    assert set(s.index) == {"gpt-6-luna", "claude-sonnet-5-5"}  # opus was not applicable only
    luna, sonnet = s.loc["gpt-6-luna"], s.loc["claude-sonnet-5-5"]
    assert (luna.requests, luna.correct, luna.accuracy) == (4, 2, 0.5)
    assert luna.cost_per_request == pytest.approx(0.001)
    assert luna.cost_per_correct == pytest.approx(0.002)
    assert sonnet.cost_per_correct == pytest.approx(0.01)
    assert luna.over_refusal_rate == 0.25
    assert luna.latency_p50 == pytest.approx(1.5)  # latencies 1, 3, 2, 1
    assert luna.consistency == 0.0 and sonnet.consistency == 1.0
    assert luna.ci_low < 0.5 < luna.ci_high


def test_both_are_on_the_frontier_when_one_is_cheaper_and_one_more_accurate(results):
    s = by_model(summarise(load_results([results])))
    assert s.loc["gpt-6-luna", "on_frontier"] and s.loc["claude-sonnet-5-5", "on_frontier"]


def test_wilson_interval():
    low, high = wilson(9, 10)
    assert low == pytest.approx(0.596, abs=0.01) and high == pytest.approx(0.982, abs=0.01)


def test_consistency_needs_repeats():
    import pandas as pd

    assert pd.isna(consistency(pd.DataFrame({"question_id": ["a", "b"], "correct": [True, False]})))


def test_cli_writes_summary(results, monkeypatch, capsys):
    import evals.summarise as module

    monkeypatch.setattr(module, "RESULTS_DIR", results.parent)
    assert main(["run1"]) == 0
    text = (results / "summary.md").read_text(encoding="utf-8")
    assert "Accuracy and cost by setting" in text and "Accuracy by tier" in text
    assert "★ gpt-6-luna" in text and "1 not applicable, 1 API errors" in text
    assert "over_refusal" in text  # listed under wrong answers
    assert (results / "summary.csv").exists()


def test_validate_splits_settings_and_old_runs_count_as_checked(tmp_path):
    run_dir = tmp_path / "run2"
    run_dir.mkdir()
    rows = [row("gpt-6-luna", "Q1", 1, True, 0.001), row("gpt-6-luna", "Q1", 1, False, 0.001)]
    rows[1]["validate"] = False
    rows[0]["validate"] = True
    append_rows(run_dir, rows)
    s = summarise(load_results([run_dir]))
    assert sorted(s["validate"]) == [False, True]
    assert any("db checks off" in x for x in s["setting"])

    old = tmp_path / "old"
    old.mkdir()
    (old / "results.csv").write_text(
        (run_dir / "results.csv").read_text(encoding="utf-8").replace(",validate,", ",legacy,"), encoding="utf-8")
    df = load_results([old])
    assert df["validate"].all()

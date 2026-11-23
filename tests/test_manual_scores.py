"""Saving, loading and summarising manual scores."""

from __future__ import annotations

import pytest

from agent.assistant import AgentResult, AgentSettings, Attempt
from agent.providers import ProviderResult, Usage
from agent.response import AgentReply
from evals.manual_scores import SCORE_FIELDS, latest_scores, load_scores, save_score, summarise_scores


def result(request_id, model="claude-haiku-5-5", cost=0.002, validate=True):
    s = AgentSettings("anthropic", model, validate=validate)
    call = ProviderResult(provider="anthropic", model=model, text="", stop_reason="end_turn",
                          usage=Usage(input_tokens=1, output_tokens=1), cost={"total_cost": cost}, latency_s=1.234,
                          response_id="r", reasoning="off", reasoning_native={}, cache=True)
    return AgentResult(request_id, "t", "How many items?", s, "answered", kind="report",
                       reply=AgentReply("answer", sql="SELECT count(*) FROM items"),
                       attempts=[Attempt(1, call, "ok")])


def test_save_and_load(tmp_path):
    path = tmp_path / "scores.csv"
    row = save_score(result("r1"), "correct", " fine ", lane="B", blind=True, path=path)
    assert set(row) == set(SCORE_FIELDS)
    assert (row["note"], row["lane"], row["blind"], row["sql"]) == ("fine", "B", True, "SELECT count(*) FROM items")
    df = load_scores(path)
    assert len(df) == 1 and df.loc[0, "score"] == "correct" and df.loc[0, "latency_s"] == 1.234


def test_rescoring_keeps_history_but_latest_counts(tmp_path):
    path = tmp_path / "scores.csv"
    save_score(result("r1"), "wrong", path=path)
    save_score(result("r1"), "partly_correct", "on reflection", path=path)
    assert path.read_text(encoding="utf-8").count("\n") == 3  # header + 2 rows kept
    assert latest_scores(path) == {"r1": "partly_correct"}


def test_invalid_score(tmp_path):
    with pytest.raises(ValueError, match="score must be one of"):
        save_score(result("r1"), "great", path=tmp_path / "s.csv")


def test_missing_file_is_empty(tmp_path):
    assert load_scores(tmp_path / "none.csv").empty
    assert summarise_scores(load_scores(tmp_path / "none.csv")).empty


def test_summary_by_setting(tmp_path):
    path = tmp_path / "scores.csv"
    for i, score in enumerate(["correct", "correct", "partly_correct", "wrong"]):
        save_score(result(f"h{i}"), score, path=path)
    save_score(result("s1", model="claude-sonnet-5-5", cost=0.01), "correct", path=path)
    save_score(result("n1", validate=False), "wrong", path=path)
    s = summarise_scores(load_scores(path)).set_index("setting")
    haiku = s.loc[next(k for k in s.index if k.startswith("claude-haiku-5-5") and "db checks on" in k)]
    assert (haiku.scored, haiku.correct, haiku.partly_correct, haiku.wrong) == (4, 2, 1, 1)
    assert haiku.share_correct == 0.5 and haiku.ci_low < 0.5 < haiku.ci_high
    assert haiku.cost_per_correct == pytest.approx(0.004)  # $0.008 spent / 2 correct
    assert any("db checks off" in k for k in s.index)  # database checks split the settings
    assert s.index[0].startswith("claude-sonnet-5-5")  # sorted by share correct

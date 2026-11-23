"""The Results page and its chart, on the committed pilot runs (no API calls, no database)."""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from app import services
from app.charts import cost_accuracy_figure
from evals.run import RESULTS_DIR
from evals.summarise import load_results, summarise

ENTRY = "../app/Home.py"
PILOT_BEFORE_FIX = "pilot-20261123-052645"  # 7/8: one wrong answer
PILOT_AFTER_FIX = "pilot-20261123-052847"  # 8/8


@pytest.fixture(autouse=True)
def scores_file(monkeypatch, tmp_path):
    """Manual scores go to a temporary file, never evals/manual_scores.csv."""
    path = tmp_path / "scores.csv"
    monkeypatch.setattr(services, "scores_path", lambda: path)
    return path


def open_results():
    at = AppTest.from_file(ENTRY, default_timeout=30).run()
    at.switch_page("app_pages/results.py").run()
    assert not at.exception, at.exception
    return at


def test_list_runs_newest_first():
    runs = services.list_runs()
    ids = [r.run_id for r in runs]
    assert PILOT_BEFORE_FIX in ids and PILOT_AFTER_FIX in ids
    assert ids.index(PILOT_AFTER_FIX) < ids.index(PILOT_BEFORE_FIX)
    assert all(r.rows > 0 for r in runs)


def test_chart_has_one_trace_per_provider_with_error_bars():
    summary = summarise(load_results([RESULTS_DIR / PILOT_BEFORE_FIX]))
    fig = cost_accuracy_figure(summary)
    points = [t for t in fig.data if t.mode == "markers+text"]
    assert {t.name for t in points} == {"Anthropic", "OpenAI"}
    assert all(t.error_y.array is not None for t in points)
    assert fig.layout.xaxis.type == "log"
    dark = cost_accuracy_figure(summary, theme="dark")
    assert dark.data[-1].marker.line.color != fig.data[-1].marker.line.color  # dark-mode steps


def test_results_page_shows_latest_run():
    at = open_results()
    assert at.multiselect(key="runs").value == [services.list_runs()[0].run_id]
    assert any(m.label == "Graded requests" for m in at.metric)
    assert len(at.get("plotly_chart")) == 1


def test_wrong_answers_listed_with_sql():
    at = open_results()
    at.multiselect(key="runs").set_value([PILOT_BEFORE_FIX]).run()
    assert not at.exception
    labels = [e.label for e in at.expander]
    assert any(label.startswith("C001 · gpt-6-luna") and "error" in label for label in labels)
    assert any("UPDATE stock_levels" in c.value for c in at.code)


def test_combining_runs():
    at = open_results()
    at.multiselect(key="runs").set_value([PILOT_BEFORE_FIX, PILOT_AFTER_FIX]).run()
    assert not at.exception
    graded = next(m for m in at.metric if m.label == "Graded requests")
    assert graded.value == "16"


def test_no_runs_selected():
    at = open_results()
    at.multiselect(key="runs").set_value([]).run()
    assert any("Pick at least one run." in i.value for i in at.info)


# ---------- Manual scores tab ----------


def test_manual_scores_tab_empty():
    at = open_results()
    assert any("No manual scores yet" in i.value for i in at.info)


def test_manual_scores_tab_summary_and_flagged(scores_file):
    from agent.assistant import AgentResult, AgentSettings
    from agent.response import AgentReply
    from evals.manual_scores import save_score

    def result(rid, model):
        return AgentResult(rid, "t", f"Request {rid}", AgentSettings("anthropic", model), "answered",
                           kind="report", reply=AgentReply("answer", sql=f"SELECT {rid}"))

    save_score(result("a", "claude-haiku-5-5"), "correct", path=scores_file)
    save_score(result("b", "claude-haiku-5-5"), "wrong", "missed inactive items", path=scores_file)
    save_score(result("c", "claude-sonnet-5-5"), "correct", path=scores_file, blind=True)
    at = open_results()
    assert next(m for m in at.metric if m.label == "Answers scored").value == "3"
    table = next(df.value for df in at.dataframe if "share_correct" in df.value.columns)
    assert len(table) == 2
    flagged = [e for e in at.expander if e.label.startswith("Wrong · claude-haiku-5-5")]
    assert len(flagged) == 1
    assert any("missed inactive items" in m.value for m in at.markdown)
    assert any("1 of 3 answers were scored blind" in c.value for c in at.caption)

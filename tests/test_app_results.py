"""The Results page and its chart, on the committed pilot runs (no API calls, no database)."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from app import services
from app.charts import cost_accuracy_figure
from evals.run import RESULTS_DIR
from evals.summarise import load_results, summarise

ENTRY = "../app/Home.py"
PILOT_BEFORE_FIX = "pilot-20261123-052645"  # 7/8: one wrong answer
PILOT_AFTER_FIX = "pilot-20261123-052847"  # 8/8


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
    assert "Pick at least one run." in at.info[0].value

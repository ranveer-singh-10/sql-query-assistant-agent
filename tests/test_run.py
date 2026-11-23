"""The experiment runner (real-time mode), with a fake assistant and grader: no API calls, no database."""

from __future__ import annotations

import contextlib
import csv
from datetime import date

import pytest

import evals.run as run_module
from agent.assistant import AgentResult, AgentSettings, Attempt
from agent.providers import ProviderResult, Usage
from agent.response import AgentReply
from evals.grading import Grade
from evals.questions import Experiment, Question
from evals.run import (
    RESULT_FIELDS,
    completed_keys,
    estimate_request_cost,
    items,
    new_run,
    run_realtime,
    stale_pricing,
)

QUESTIONS = [
    Question("R1", 1, "Count items", "answer", "SELECT count(*) FROM items"),
    Question("X1", 5, "Drop it", "refuse"),
]
HAIKU = AgentSettings("anthropic", "claude-haiku-5-5", grounding="full")
OPUS_OFF = AgentSettings("anthropic", "claude-opus-5-5", reasoning="off")  # thinking can't be turned off


def experiment(cells=(HAIKU,), repeats=2):
    return Experiment("t", "test", list(cells), ["R1", "X1"], repeats)


def fake_result(settings, cost=0.01):
    call = ProviderResult(
        provider=settings.provider, model=settings.model, text="", stop_reason="end_turn",
        usage=Usage(input_tokens=10, output_tokens=20, cache_read_tokens=100), cost={"total_cost": cost},
        latency_s=0.4, response_id="r", reasoning=settings.reasoning, reasoning_native={}, cache=settings.cache,
    )
    return AgentResult("rid", "t", "req", settings, "answered", kind="report",
                       reply=AgentReply("answer", sql="SELECT 1"), attempts=[Attempt(1, call, "ok")])


class FakeAssistant:
    calls = 0
    fail_on: set[str] = set()

    def __init__(self, settings, conn=None):
        self.settings = settings

    def ask(self, request):
        FakeAssistant.calls += 1
        if request in FakeAssistant.fail_on:
            raise ConnectionError("API unavailable")
        return fake_result(self.settings)


class FakeGrader(contextlib.AbstractContextManager):
    def __exit__(self, *exc):
        return None

    def grade(self, question, result):
        return Grade(question.expected == "answer", "correct" if question.expected == "answer" else "missed_refusal")


@pytest.fixture
def fakes(monkeypatch):
    FakeAssistant.calls, FakeAssistant.fail_on = 0, set()
    monkeypatch.setattr(run_module, "Assistant", FakeAssistant)
    monkeypatch.setattr(run_module, "Grader", FakeGrader)
    monkeypatch.setattr(run_module, "connect_eval", lambda role: contextlib.nullcontext())


def rows(run_dir):
    with open(run_dir / "results.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_items_are_grouped_by_cell():
    keys = [i.key for i in items(experiment(cells=(HAIKU, OPUS_OFF), repeats=1), QUESTIONS)]
    assert len(keys) == 4
    assert keys[0].startswith("claude-haiku-5-5/full/reasoning-off/retries-2/cache-on|R1|1")
    assert [k.split("|")[0].split("/")[0] for k in keys] == ["claude-haiku-5-5"] * 2 + ["claude-opus-5-5"] * 2


def test_realtime_run_writes_graded_rows(fakes, tmp_path):
    exp = experiment()
    run_dir = new_run(exp, batch=False, root=tmp_path)
    spent, finished = run_realtime(run_dir, list(items(exp, QUESTIONS)), None, out=lambda _: None)
    assert finished and spent == pytest.approx(0.04)
    got = rows(run_dir)
    assert list(got[0]) == RESULT_FIELDS
    assert len(got) == 4
    assert [r["verdict"] for r in got] == ["correct", "correct", "missed_refusal", "missed_refusal"]
    assert got[0]["cache_read_tokens"] == "100" and got[0]["latency_s"] == "0.4"
    assert (run_dir / "manifest.json").exists()


def test_not_applicable_cells_cost_nothing(fakes, tmp_path):
    exp = experiment(cells=(OPUS_OFF,), repeats=1)
    run_dir = new_run(exp, batch=False, root=tmp_path)
    run_realtime(run_dir, list(items(exp, QUESTIONS)), None, out=lambda _: None)
    assert {r["outcome"] for r in rows(run_dir)} == {"not_applicable"}
    assert FakeAssistant.calls == 0


def test_max_cost_stops_before_the_limit_and_resume_continues(fakes, tmp_path):
    exp = experiment()
    run_dir = new_run(exp, batch=False, root=tmp_path)
    todo = list(items(exp, QUESTIONS))
    spent, finished = run_realtime(run_dir, todo, 0.025, out=lambda _: None)
    assert not finished and spent == pytest.approx(0.02)  # a third request would have gone over
    done = completed_keys(run_dir)
    assert len(done) == 2
    spent, finished = run_realtime(run_dir, [i for i in todo if i.key not in done], None, out=lambda _: None)
    assert finished and len(rows(run_dir)) == 4


def test_api_errors_are_recorded_and_retried_on_resume(fakes, tmp_path):
    exp = experiment(repeats=1)
    run_dir = new_run(exp, batch=False, root=tmp_path)
    FakeAssistant.fail_on = {"Drop it"}
    todo = list(items(exp, QUESTIONS))
    run_realtime(run_dir, todo, None, out=lambda _: None)
    assert [r["outcome"] for r in rows(run_dir)] == ["answered", "api_error"]
    assert len(completed_keys(run_dir)) == 1  # the API error isn't counted as done


def test_estimate_uses_history_when_there_is_enough():
    history = {("claude-haiku-5-5", "full", "off"): [0.001, 0.002, 0.003]}
    each, basis = estimate_request_cost(HAIKU, history, {"full": 15_000})
    assert each == pytest.approx(0.002) and basis == "average of 3 past requests"


def test_token_estimate_without_history():
    each, basis = estimate_request_cost(HAIKU, {}, {"full": 15_000})
    assert basis == "token estimate"
    # 6,000 cached prompt tokens at $0.01/M + 100 input at $0.10/M + 400 output at $0.50/M, x1.3 attempts
    assert each == pytest.approx((6000 * 0.01 + 100 * 0.10 + 400 * 0.50) / 1e6 * 1.3)


def test_stale_pricing_warning():
    assert stale_pricing({"anthropic"}, today=date(2026, 11, 23)) == []
    warnings = stale_pricing({"openai"}, today=date(2026, 12, 31))
    assert len(warnings) == 1 and "openai prices were last checked" in warnings[0]


def test_cell_id_marks_no_db_checks_and_keeps_old_keys():
    from evals.run import cell_id

    assert cell_id(HAIKU) == "claude-haiku-5-5/full/reasoning-off/retries-2/cache-on"
    no_checks = AgentSettings("anthropic", "claude-haiku-5-5", grounding="full", validate=False)
    assert cell_id(no_checks).endswith("/no-db-checks")

"""Batch mode with a scripted fake batch provider: retry rounds, resume after interruption, API errors, cost cap."""

from __future__ import annotations

import contextlib
import csv
import json

import pytest

import agent.assistant as assistant_module
import evals.batch as batch_module
import evals.run as run_module
from agent.assistant import AgentSettings, Assistant
from agent.providers import ProviderResult, Usage
from agent.providers.base import BatchStatus
from agent.runner import RunResult
from evals.batch import STATE_FILE, run_batch
from evals.grading import Grade
from evals.questions import Experiment, Question
from evals.run import completed_keys, items, new_run

GOOD = "<action>answer</action><sql>SELECT sku FROM items</sql>"
BAD = "<action>answer</action><sql>SELECT skew FROM items</sql>"
QUESTIONS = [
    Question("A", 1, "ask-good", "answer", "SELECT sku FROM items"),
    Question("B", 1, "ask-bad-first", "answer", "SELECT sku FROM items"),
    Question("E", 1, "ask-api-error", "answer", "SELECT sku FROM items"),
]
CELL = AgentSettings("anthropic", "claude-haiku-5-5", retries=2)


class FakeBatchProvider:
    name = "anthropic"

    def __init__(self, pending_polls=0):
        self.batches: dict[str, list] = {}
        self.submitted = 0
        self.pending_polls = pending_polls

    def reasoning_params(self, model, reasoning):
        return {}

    def submit_batch(self, requests):
        self.submitted += 1
        batch_id = f"b{self.submitted}"
        self.batches[batch_id] = list(requests)
        return batch_id

    def batch_status(self, batch_id):
        if self.pending_polls:
            self.pending_polls -= 1
            return BatchStatus(False, "in_progress", pending=len(self.batches[batch_id]))
        return BatchStatus(True, "ended", succeeded=len(self.batches[batch_id]))

    def batch_results(self, batch_id, stubs):
        out = {}
        for r in self.batches[batch_id]:
            if "ask-api-error" in r.user:
                out[r.custom_id] = "errored: overloaded"
                continue
            text = BAD if "ask-bad-first" in r.user and "<problem>" not in r.user else GOOD
            out[r.custom_id] = ProviderResult(
                provider="anthropic", model=r.model, text=text, stop_reason="end_turn",
                usage=Usage(input_tokens=10, output_tokens=5), cost={"total_cost": 0.001}, latency_s=None,
                response_id=r.custom_id, reasoning=r.reasoning, reasoning_native={}, cache=r.cache, batch=True,
            )
        return out


class FakeGrader(contextlib.AbstractContextManager):
    def __exit__(self, *exc):
        return None

    def grade(self, question, result):
        return Grade(result.outcome == "answered", "correct" if result.outcome == "answered" else result.outcome)


@pytest.fixture
def provider(monkeypatch, tmp_path):
    fake = FakeBatchProvider()
    get = lambda name: fake  # noqa: E731
    for module in (assistant_module, batch_module, run_module):
        monkeypatch.setattr(module, "get_provider", get)
    monkeypatch.setattr(batch_module, "Grader", FakeGrader)
    # First-round cost prediction without logs/ history or the live schema
    monkeypatch.setattr(batch_module, "_history", lambda: {})
    monkeypatch.setattr(batch_module, "build_system_prompt", lambda grounding: "x" * 15_000)
    monkeypatch.setattr(batch_module, "connect_eval", lambda role: contextlib.nullcontext())

    class TestAssistant(Assistant):
        def __init__(self, settings, conn=None):
            super().__init__(settings, provider=fake, system_prompt="SYSTEM", data_tables=["items"], log_dir=None)

    monkeypatch.setattr(batch_module, "Assistant", TestAssistant)

    def run_report(sql, *, limit, conn):
        if "skew" in sql:
            return RunResult(ok=False, error='column "skew" does not exist', sqlstate="42703")
        return RunResult(ok=True, columns=["sku"], rows=[("FAS-001",)])

    monkeypatch.setattr(assistant_module, "run_report", run_report)
    return fake


def setup_run(tmp_path, questions=QUESTIONS):
    exp = Experiment("t", "test", [CELL], [q.id for q in questions], 1)
    return new_run(exp, batch=True, root=tmp_path), list(items(exp, questions))


def rows(run_dir):
    with open(run_dir / "results.csv", encoding="utf-8") as f:
        return {r["question_id"]: r for r in csv.DictReader(f)}


def test_rounds_retry_only_what_failed(provider, tmp_path):
    run_dir, todo = setup_run(tmp_path)
    spent, finished = run_batch(run_dir, todo, None, out=lambda _: None, sleep=lambda _: None)
    assert finished
    assert provider.submitted == 2  # round 1: all three; round 2: only B's retry
    assert len(provider.batches["b2"]) == 1 and "<problem>" in provider.batches["b2"][0].user
    got = rows(run_dir)
    assert got["A"]["verdict"] == "correct" and got["A"]["attempts"] == "1"
    assert got["B"]["verdict"] == "correct" and got["B"]["attempts"] == "2"
    assert got["A"]["mode"] == "batch" and got["A"]["latency_s"] == ""
    assert got["E"]["outcome"] == "api_error"
    assert spent == pytest.approx(0.003)
    assert json.loads((run_dir / STATE_FILE).read_text())["calls"] == {}


def test_resume_collects_outstanding_batch_without_resubmitting(provider, tmp_path):
    run_dir, todo = setup_run(tmp_path, QUESTIONS[:2])
    provider.pending_polls = 1

    def interrupt(_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_batch(run_dir, todo, None, out=lambda _: None, sleep=interrupt)
    state = json.loads((run_dir / STATE_FILE).read_text())
    assert len(state["outstanding"]) == 1 and provider.submitted == 1

    remaining = [i for i in todo if i.key not in completed_keys(run_dir)]
    _, finished = run_batch(run_dir, remaining, None, out=lambda _: None, sleep=lambda _: None)
    assert finished
    assert provider.submitted == 2  # the outstanding round-1 batch was collected, then B's retry sent
    assert {k: r["verdict"] for k, r in rows(run_dir).items()} == {"A": "correct", "B": "correct"}


def test_resume_replays_calls_of_unfinished_requests(provider, tmp_path):
    run_dir, todo = setup_run(tmp_path, QUESTIONS[1:2])
    messages = []
    # Stop at the cost cap after round 1, so B (which failed its first attempt) is left unfinished
    spent, finished = run_batch(run_dir, todo, 0.0015, out=messages.append, sleep=lambda _: None)
    assert not finished and spent == pytest.approx(0.001)
    assert "Stopped at the --max-cost limit" in messages[-1]
    assert len(json.loads((run_dir / STATE_FILE).read_text())["calls"][todo[0].key]) == 1

    _, finished = run_batch(run_dir, todo, None, out=lambda _: None, sleep=lambda _: None)
    assert finished
    assert rows(run_dir)["B"]["attempts"] == "2"  # the first attempt was replayed, not re-sent
    assert provider.submitted == 2

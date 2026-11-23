"""Batch mode for the experiment runner: the same agent loop, with the model calls sent through Batch APIs.

Rounds: round 1 sends every request's first attempt (one batch per provider); each later round sends only the
retries (the problem fed back, exactly as in real time). Graded rows are written as each request finishes.

Batches can take hours, so everything is resumable. ``batch_state.json`` in the run folder holds the
outstanding batch ids and the model calls of every unfinished request. On resume, each unfinished request is
rebuilt by replaying its calls through the same checks (deterministic database reads, no API cost), and an
outstanding batch is collected rather than sent again. Stop at any time with Ctrl+C.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agent.assistant import Assistant, RequestRun
from agent.grounding import build_system_prompt
from agent.pricing import load_pricing
from agent.providers import ProviderResult, Usage, get_provider
from agent.providers.base import BatchRequest
from db.connection import connect_eval
from evals.grading import Grader
from evals.run import (
    Item,
    _history,
    append_rows,
    applicable,
    cell_id,
    estimate_request_cost,
    load_manifest,
    result_row,
)

STATE_FILE = "batch_state.json"
POLL_SECONDS = 30


def call_to_json(call: ProviderResult) -> dict[str, Any]:
    return asdict(call)


def call_from_json(data: dict[str, Any]) -> ProviderResult:
    return ProviderResult(**{**data, "usage": Usage(**data["usage"])})


class BatchState:
    """What survives between invocations: unfinished requests' calls and outstanding batches."""

    def __init__(self, path: Path) -> None:
        self.path = path
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.calls: dict[str, list[dict[str, Any]]] = data.get("calls", {})  # item key -> calls so far
        self.outstanding: list[dict[str, Any]] = data.get("outstanding", [])  # provider, batch_id, ids
        self.counter: int = data.get("counter", 0)

    def save(self) -> None:
        data = {"calls": self.calls, "outstanding": self.outstanding, "counter": self.counter}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        tmp.replace(self.path)  # never leave a half-written state file

    def next_id(self) -> str:
        self.counter += 1
        return f"req{self.counter:06d}"


def run_batch(
    run_dir: Path,
    todo: list[Item],
    max_cost: float | None,
    out: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    poll_seconds: float = POLL_SECONDS,
) -> tuple[float, bool]:
    """Run the items through the Batch APIs. Returns (USD spent in this invocation, finished)."""
    run_id = load_manifest(run_dir)["run_id"]
    state = BatchState(run_dir / STATE_FILE)
    spent, calls_made = 0.0, 0

    with Grader() as grader, connect_eval("agent_reader") as reader:
        assistants: dict[str, Assistant] = {}
        runs: dict[str, tuple[Item, RequestRun]] = {}

        def assistant_for(item: Item) -> Assistant:
            cid = cell_id(item.cell)
            if cid not in assistants:
                assistants[cid] = Assistant(item.cell, conn=reader)
            return assistants[cid]

        def finish(key: str) -> None:
            item, run = runs.pop(key)
            result = assistant_for(item).finish(run)
            append_rows(run_dir, [result_row(run_id, "batch", item, result, grader.grade(item.question, result))])
            state.calls.pop(key, None)

        # Start (or rebuild) a run for every item still to do
        for item in todo:
            reason = applicable(item.cell)
            if reason:
                append_rows(run_dir, [result_row(run_id, "batch", item, None, None, "not_applicable", reason)])
                continue
            run = assistant_for(item).start(item.question.request)
            for data in state.calls.get(item.key, []):
                run.record(call_from_json(data))  # replay: same checks, no API call
            runs[item.key] = (item, run)
            if run.done:  # every call was in already; it just wasn't written out
                finish(item.key)
        state.save()

        round_no = 0
        while runs:
            round_no += 1
            if not state.outstanding:
                pending = [(key, item, run) for key, (item, run) in runs.items() if not run.done]
                predicted = _predict(pending, spent, calls_made)
                if max_cost is not None and spent + predicted > max_cost:
                    out(f"Stopped at the --max-cost limit: the next round (~${predicted:.4f}) would take "
                        f"spending past ${max_cost} (spent ${spent:.4f}).")
                    return spent, False
                state.outstanding = _submit(pending, assistant_for, state)
                state.save()
                out(f"Round {round_no}: submitted {len(pending)} requests in {len(state.outstanding)} batch(es)")

            for batch in list(state.outstanding):
                provider = get_provider(batch["provider"])
                _wait(provider, batch["batch_id"], out, sleep, poll_seconds)
                requests = [_request_stub(cid, runs[key][0]) for cid, key in batch["ids"].items() if key in runs]
                results = provider.batch_results(batch["batch_id"], requests)
                for custom_id, key in batch["ids"].items():
                    if key not in runs:
                        continue
                    item, run = runs[key]
                    got = results.get(custom_id, "no result returned")
                    if isinstance(got, str):  # this request failed at the API: record it, retry on resume
                        append_rows(run_dir, [result_row(run_id, "batch", item, None, None, "api_error", got)])
                        runs.pop(key)
                        state.calls.pop(key, None)
                        continue
                    run.record(got)
                    spent += got.cost["total_cost"] if got.cost else 0.0
                    calls_made += 1
                    state.calls.setdefault(key, []).append(call_to_json(got))
                    if run.done:
                        finish(key)
                state.outstanding.remove(batch)
                state.save()
    return spent, True


def _predict(pending: list[tuple[str, Item, RequestRun]], spent: float, calls_made: int) -> float:
    """Expected cost of sending these requests: the average so far, or the up-front estimate."""
    if calls_made:
        return len(pending) * spent / calls_made
    history = _history()
    prompt_chars = {g: len(build_system_prompt(g)) for g in {item.cell.grounding for _, item, _ in pending}}
    total = 0.0
    for _, item, _ in pending:
        each, _ = estimate_request_cost(item.cell, history, prompt_chars)
        total += each * load_pricing()[item.cell.provider]["batch_discount"]
    return total


def _submit(pending, assistant_for, state: BatchState) -> list[dict[str, Any]]:
    by_provider: dict[str, list[tuple[str, BatchRequest]]] = {}
    for key, item, run in pending:
        s = item.cell
        request = BatchRequest(
            custom_id=state.next_id(), model=s.model, system=assistant_for(item).system_prompt, user=run.user,
            reasoning=s.reasoning, max_tokens=s.max_tokens, cache=s.cache,
        )
        by_provider.setdefault(s.provider, []).append((key, request))
    outstanding = []
    for provider_name, entries in by_provider.items():
        batch_id = get_provider(provider_name).submit_batch([r for _, r in entries])
        outstanding.append({"provider": provider_name, "batch_id": batch_id,
                            "ids": {r.custom_id: key for key, r in entries}})
    return outstanding


def _request_stub(custom_id: str, item: Item) -> BatchRequest:
    """What batch_results needs to cost a result: the model and settings (not the prompt)."""
    s = item.cell
    return BatchRequest(custom_id, s.model, "", "", reasoning=s.reasoning, max_tokens=s.max_tokens, cache=s.cache)


def _wait(provider, batch_id: str, out, sleep, poll_seconds: float) -> None:
    last = None
    while True:
        status = provider.batch_status(batch_id)
        summary = f"{provider.name} batch {batch_id}: {status.state}, {status.succeeded} done, " \
                  f"{status.failed} failed, {status.pending} pending"
        if summary != last:
            out(summary)
            last = summary
        if status.done:
            return
        sleep(poll_seconds)

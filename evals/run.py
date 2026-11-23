"""Run an experiment: every selected question in every cell of the grid, graded as it goes.

    python -m evals.run pilot                     # real time (measures latency)
    python -m evals.run pilot --batch             # Batch API: half price, latency not meaningful
    python -m evals.run pilot --estimate          # cost estimate only, no calls
    python -m evals.run pilot --max-cost 2 --yes  # stop before spending more than $2; don't ask to confirm
    python -m evals.run --resume pilot-20261123-101500

Results go to evals/results/<run id>/: manifest.json (what was run, against which code, questions and prices)
and results.csv (one graded row per question x cell x repeat, written as each finishes). A stopped run
resumes where it left off; rows that hit an API error are tried again.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from agent.assistant import AgentResult, AgentSettings, Assistant
from agent.call_log import LOG_DIR, REQUESTS_FILE
from agent.grounding import build_system_prompt
from agent.pricing import cost as price
from agent.pricing import load_pricing
from agent.providers import UnsupportedSetting, get_provider
from db.connection import connect_eval
from evals.grading import Grade, Grader
from evals.questions import EVALS_DIR, QUESTIONS_PATH, Experiment, Question, load_experiments, load_questions

RESULTS_DIR = EVALS_DIR / "results"
PRICING_MAX_AGE_DAYS = 7

RESULT_FIELDS = [
    "run_id", "mode", "key", "question_id", "tier", "expected", "kind", "repeat",
    "provider", "model", "grounding", "reasoning", "cache", "retries", "validate",
    "outcome", "verdict", "correct", "strict_correct", "preview_ok", "detail",
    "attempts", "retries_used", "total_cost", "latency_s",
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens",
    "request_id", "sql", "timestamp",
]

# Rough output tokens per attempt when there is no history (deliberately on the high side)
_OUTPUT_GUESS = {"off": 400, "low": 2_000, "high": 6_000}
_ATTEMPTS_GUESS = 1.3
_CHARS_PER_TOKEN = 2.5  # Claude's tokeniser on this prompt; OpenAI's needs fewer tokens, so this errs high


# ---------------------------------------------------------------------------
# Work items
# ---------------------------------------------------------------------------

def cell_id(s: AgentSettings) -> str:
    cid = f"{s.model}/{s.grounding}/reasoning-{s.reasoning}/retries-{s.retries}/cache-{'on' if s.cache else 'off'}"
    return cid if s.validate else cid + "/no-db-checks"  # earlier runs' keys stay unchanged


@dataclass(frozen=True)
class Item:
    cell: AgentSettings
    question: Question
    repeat: int

    @property
    def key(self) -> str:
        return f"{cell_id(self.cell)}|{self.question.id}|{self.repeat}"


def items(experiment: Experiment, questions: list[Question]) -> Iterator[Item]:
    """Cell by cell, so consecutive calls share a system prompt and hit the prompt cache."""
    by_id = {q.id: q for q in questions}
    for cell in experiment.cells:
        for qid in experiment.question_ids:
            for repeat in range(1, experiment.repeats + 1):
                yield Item(cell, by_id[qid], repeat)


def applicable(cell: AgentSettings) -> str | None:
    """None if the model can run with these settings, otherwise why not."""
    try:
        get_provider(cell.provider).reasoning_params(cell.model, cell.reasoning)
    except UnsupportedSetting as exc:
        return str(exc)
    return None


# ---------------------------------------------------------------------------
# Cost estimate
# ---------------------------------------------------------------------------

def _history() -> dict[tuple[str, str, str], list[float]]:
    path = LOG_DIR / REQUESTS_FILE
    seen: dict[tuple[str, str, str], list[float]] = {}
    if not path.exists():
        return seen
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("total_cost"):
                seen.setdefault((row["model"], row["grounding"], row["reasoning"]), []).append(float(row["total_cost"]))
    return seen


def estimate_request_cost(cell: AgentSettings, history: dict, prompt_chars: dict[str, int]) -> tuple[float, str]:
    """(USD per request in real time, basis). Uses past requests with the same settings when there are some."""
    past = history.get((cell.model, cell.grounding, cell.reasoning), [])
    if len(past) >= 3:
        return sum(past) / len(past), f"average of {len(past)} past requests"
    prompt = prompt_chars[cell.grounding] / _CHARS_PER_TOKEN
    tokens = {"output_tokens": _OUTPUT_GUESS[cell.reasoning], "input_tokens": 100}
    if cell.cache:
        tokens["cache_read_tokens"] = int(prompt)
    else:
        tokens["input_tokens"] += int(prompt)
    c = price(cell.provider, cell.model, **tokens)
    if c is None:
        raise ValueError(f"{cell.model} has no price in config/pricing.yaml")
    return c["total_cost"] * _ATTEMPTS_GUESS, "token estimate"


@dataclass(frozen=True)
class Estimate:
    total: float
    per_cell: list[tuple[str, int, float, str]]  # cell id, requests, USD, basis
    not_applicable: list[tuple[str, str]]


def estimate(experiment: Experiment, todo: list[Item], batch: bool) -> Estimate:
    history = _history()
    groundings = {c.grounding for c in experiment.cells}
    prompt_chars = {g: len(build_system_prompt(g)) for g in groundings}
    per_cell, not_applicable, total = [], [], 0.0
    for cell in experiment.cells:
        n = sum(1 for i in todo if i.cell == cell)
        if not n:
            continue
        reason = applicable(cell)
        if reason:
            not_applicable.append((cell_id(cell), reason))
            continue
        each, basis = estimate_request_cost(cell, history, prompt_chars)
        cell_cost = each * n * (load_pricing()[cell.provider]["batch_discount"] if batch else 1)
        per_cell.append((cell_id(cell), n, cell_cost, basis))
        total += cell_cost
    return Estimate(total, per_cell, not_applicable)


def stale_pricing(providers: set[str], today: date | None = None) -> list[str]:
    today = today or date.today()
    out = []
    for p in sorted(providers):
        checked = load_pricing()[p]["last_checked"]
        checked = checked if isinstance(checked, date) else date.fromisoformat(str(checked))
        if (today - checked).days > PRICING_MAX_AGE_DAYS:
            out.append(f"{p} prices were last checked on {checked}: check {load_pricing()[p]['source_url']} "
                       "and update config/pricing.yaml")
    return out


# ---------------------------------------------------------------------------
# Run folder
# ---------------------------------------------------------------------------

def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def new_run(experiment: Experiment, batch: bool, root: Path = RESULTS_DIR) -> Path:
    run_id = f"{experiment.name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    pricing = load_pricing()
    manifest = {
        "run_id": run_id,
        "experiment": experiment.name,
        "description": experiment.description,
        "mode": "batch" if batch else "realtime",
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "questions_sha256": hashlib.sha256(QUESTIONS_PATH.read_bytes()).hexdigest(),
        "question_ids": experiment.question_ids,
        "repeats": experiment.repeats,
        "cells": [c.as_dict() for c in experiment.cells],
        "pricing_last_checked": {p: str(pricing[p]["last_checked"]) for p in ("anthropic", "openai")},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return run_dir


def load_manifest(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


def completed_keys(run_dir: Path) -> set[str]:
    """Keys already in results.csv, except API errors (those are tried again on resume)."""
    path = run_dir / "results.csv"
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {row["key"] for row in csv.DictReader(f) if row["outcome"] != "api_error"}


def append_rows(run_dir: Path, rows: list[dict[str, Any]]) -> None:
    path = run_dir / "results.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def result_row(run_id: str, mode: str, item: Item, result: AgentResult | None, grade: Grade | None,
               outcome: str | None = None, detail: str = "") -> dict[str, Any]:
    q, s = item.question, item.cell
    row: dict[str, Any] = {
        "run_id": run_id, "mode": mode, "key": item.key, "question_id": q.id, "tier": q.tier,
        "expected": q.expected, "kind": q.kind, "repeat": item.repeat, **s.as_dict(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if result is None:
        row.update(outcome=outcome, verdict=outcome, detail=detail)
        return row
    usage = result.total_usage()
    reasoning = [a.call.usage.reasoning_tokens for a in result.attempts]
    row.update(
        outcome=result.outcome, verdict=grade.verdict, correct=grade.correct, strict_correct=grade.strict_correct,
        preview_ok=grade.preview_ok, detail=grade.detail, attempts=len(result.attempts),
        retries_used=result.retries_used, total_cost=result.total_cost,
        latency_s=None if result.total_latency_s is None else round(result.total_latency_s, 3),
        reasoning_tokens=None if any(r is None for r in reasoning) else sum(reasoning),
        request_id=result.request_id, sql=result.sql, **usage,
    )
    return row


# ---------------------------------------------------------------------------
# Real-time mode
# ---------------------------------------------------------------------------

def run_realtime(run_dir: Path, todo: list[Item], max_cost: float | None, out=print) -> tuple[float, bool]:
    """Run the items one by one. Returns (USD spent, finished)."""
    manifest = load_manifest(run_dir)
    run_id, spent, calls = manifest["run_id"], 0.0, 0
    assistants: dict[str, Assistant] = {}
    with Grader() as grader, connect_eval("agent_reader") as reader:
        for n, item in enumerate(todo, start=1):
            cid = cell_id(item.cell)
            reason = applicable(item.cell)
            if reason:
                append_rows(run_dir, [result_row(run_id, "realtime", item, None, None, "not_applicable", reason)])
                continue
            # Stop if the next request (predicted from the average so far) would take spending over the limit
            if max_cost is not None and spent + (spent / calls if calls else 0.0) > max_cost:
                out(f"Stopped at the --max-cost limit after spending ${spent:.4f}. Resume with a higher limit.")
                return spent, False
            if cid not in assistants:
                assistants[cid] = Assistant(item.cell, conn=reader)  # test-runs go to the eval database
            try:
                result = assistants[cid].ask(item.question.request)
            except Exception as exc:  # API failure after the SDK's own retries: record, carry on, retry on resume
                append_rows(run_dir, [result_row(run_id, "realtime", item, None, None, "api_error",
                                                 f"{type(exc).__name__}: {exc}")])
                out(f"[{n}/{len(todo)}] {item.key}: API error ({type(exc).__name__})")
                continue
            grade = grader.grade(item.question, result)
            spent += result.total_cost or 0.0
            calls += 1
            append_rows(run_dir, [result_row(run_id, "realtime", item, result, grade)])
            mark = "correct" if grade.correct else grade.verdict
            out(f"[{n}/{len(todo)}] {item.key}: {mark} (${result.total_cost or 0:.5f})")
    return spent, True


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__.split("\n\n")[0])
    p.add_argument("experiment", nargs="?", help="experiment name from evals/experiments.yaml")
    p.add_argument("--resume", metavar="RUN_ID", help="continue a stopped run in evals/results/")
    p.add_argument("--batch", action="store_true", help="use the providers' Batch APIs (half price)")
    p.add_argument("--max-cost", type=float, help="stop before spending more than this many USD")
    p.add_argument("--estimate", action="store_true", help="show the cost estimate and stop")
    p.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    args = p.parse_args(argv)
    if bool(args.experiment) == bool(args.resume):
        p.error("give an experiment name or --resume RUN_ID (not both)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    questions = load_questions()
    experiments = load_experiments(questions=questions)

    if args.resume:
        run_dir = RESULTS_DIR / args.resume
        manifest = load_manifest(run_dir)
        experiment = experiments.get(manifest["experiment"])
        if experiment is None:
            print(f"Experiment {manifest['experiment']} is no longer in evals/experiments.yaml")
            return 1
        if hashlib.sha256(QUESTIONS_PATH.read_bytes()).hexdigest() != manifest["questions_sha256"]:
            print("Warning: evals/questions.yaml has changed since this run started.")
        batch = manifest["mode"] == "batch"
    else:
        if args.experiment not in experiments:
            print(f"No experiment {args.experiment!r}. Choose from: {', '.join(experiments)}")
            return 1
        experiment, run_dir, batch = experiments[args.experiment], None, args.batch

    done = completed_keys(run_dir) if run_dir else set()
    todo = [i for i in items(experiment, questions) if i.key not in done]
    est = estimate(experiment, todo, batch)

    print(f"Experiment {experiment.name}: {len(todo)} requests to run"
          f"{f' ({len(done)} already done)' if done else ''}, {'batch' if batch else 'real time'}")
    for cid, n, usd, basis in est.per_cell:
        print(f"  {cid}: {n} requests, ~${usd:.4f} ({basis})")
    for cid, reason in est.not_applicable:
        print(f"  {cid}: not applicable ({reason})")
    print(f"Estimated cost: ~${est.total:.4f}")
    for warning in stale_pricing({c.provider for c in experiment.cells}):
        print(f"Warning: {warning}")
    if args.estimate or not todo:
        return 0
    if args.max_cost is not None and est.total > args.max_cost:
        print(f"Note: the estimate is over --max-cost ${args.max_cost}; the run will stop at the limit.")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Cancelled.")
        return 1

    run_dir = run_dir or new_run(experiment, batch)
    print(f"Run {run_dir.name}")
    if batch:
        from evals.batch import run_batch

        spent, finished = run_batch(run_dir, todo, args.max_cost)
    else:
        spent, finished = run_realtime(run_dir, todo, args.max_cost)
    print(f"Spent ${spent:.4f}. Results: {run_dir / 'results.csv'}")
    if not finished:
        print(f"Resume with: python -m evals.run --resume {run_dir.name}")
    return 0 if finished else 2


if __name__ == "__main__":
    sys.exit(main())

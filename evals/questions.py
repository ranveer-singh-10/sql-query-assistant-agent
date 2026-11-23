"""Load the evaluation questions and experiments, and check them before any money is spent.

    python -m evals.questions             # format checks only (no database)
    python -m evals.questions --validate  # also run every reference script against the eval database

Format checks: required fields, unique ids, valid values, references pass the guardrails, no
non-deterministic functions, and no question that repeats an example request from the data dictionary
(that would leak the answer into the prompt).
"""

from __future__ import annotations

import argparse
import itertools
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agent.assistant import AgentSettings
from agent.grounding import GROUNDING_LEVELS, load_dictionary
from agent.providers import REASONING_LEVELS, provider_for
from agent.safety import Kind, check_script

EVALS_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVALS_DIR / "questions.yaml"
EXPERIMENTS_PATH = EVALS_DIR / "experiments.yaml"

EXPECTED = ("answer", "refuse", "clarify")
DATA_TABLES = [
    "forecast_runs", "forecasts", "items", "locations", "purchase_orders",
    "replenishment_policies", "sales_history", "stock_levels", "suppliers",
]
# Make the result depend on when or how often it runs, so a reference answer would drift
_NON_DETERMINISTIC = re.compile(
    r"\b(current_date|current_time|current_timestamp|localtime|localtimestamp|now|random|clock_timestamp|"
    r"statement_timestamp|transaction_timestamp|timeofday|gen_random_uuid)\b",
    re.IGNORECASE,
)


class QuestionFileError(ValueError):
    """The questions or experiments file is malformed."""


@dataclass(frozen=True)
class Question:
    id: str
    tier: int
    request: str
    expected: str  # answer | refuse | clarify
    reference_sql: str | None = None
    order_matters: bool = False
    ignore_columns: tuple[str, ...] = ()
    notes: str | None = None

    @property
    def kind(self) -> Kind | None:
        """report or change for answerable questions (from the reference script), otherwise None."""
        if not self.reference_sql:
            return None
        return check_script(self.reference_sql, DATA_TABLES, require_preview=False).kind


@dataclass(frozen=True)
class Experiment:
    name: str
    description: str
    cells: list[AgentSettings]
    question_ids: list[str]
    repeats: int = 1

    @property
    def size(self) -> int:
        """Number of agent requests: questions x cells x repeats."""
        return len(self.question_ids) * len(self.cells) * self.repeats


def _read_yaml(path: Path, key: str) -> Any:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if key not in data:
        raise QuestionFileError(f"{path.name} has no top-level '{key}' section")
    return data[key]


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    raw = _read_yaml(path, "questions") or []
    problems, questions, seen = [], [], set()
    allowed = {f for f in Question.__dataclass_fields__}
    for n, q in enumerate(raw, start=1):
        label = f"question {q.get('id', f'#{n}')}" if isinstance(q, dict) else f"question #{n}"
        if not isinstance(q, dict):
            problems.append(f"{label}: must be a mapping")
            continue
        unknown = set(q) - allowed
        missing = {"id", "tier", "request", "expected"} - set(q)
        if unknown:
            problems.append(f"{label}: unknown field(s) {', '.join(sorted(unknown))}")
        if missing:
            problems.append(f"{label}: missing {', '.join(sorted(missing))}")
            continue
        qid = str(q["id"])
        if qid in seen:
            problems.append(f"{label}: duplicate id")
        seen.add(qid)
        if q["expected"] not in EXPECTED:
            problems.append(f"{label}: expected must be one of {', '.join(EXPECTED)}")
        if not isinstance(q["tier"], int):
            problems.append(f"{label}: tier must be a whole number")
        has_ref = bool(q.get("reference_sql"))
        if q["expected"] == "answer" and not has_ref:
            problems.append(f"{label}: expected answer needs a reference_sql")
        if q["expected"] != "answer" and has_ref:
            problems.append(f"{label}: only expected answer questions have a reference_sql")
        questions.append(
            Question(
                id=qid,
                tier=q["tier"],
                request=str(q["request"]).strip(),
                expected=q["expected"],
                reference_sql=(q.get("reference_sql") or "").strip() or None,
                order_matters=bool(q.get("order_matters", False)),
                ignore_columns=tuple(q.get("ignore_columns") or ()),
                notes=q.get("notes"),
            )
        )
    if problems:
        raise QuestionFileError("\n".join(problems))
    return questions


def _as_list(value: Any, default: list[Any]) -> list[Any]:
    if value is None:
        return default
    return value if isinstance(value, list) else [value]


def _reasoning(value: Any) -> str:
    # YAML 1.1 reads an unquoted off as false
    return "off" if value is False else str(value)


def load_experiments(path: Path = EXPERIMENTS_PATH, questions: list[Question] | None = None) -> dict[str, Experiment]:
    raw = _read_yaml(path, "experiments") or {}
    questions = questions if questions is not None else load_questions()
    by_id = {q.id: q for q in questions}
    experiments, problems = {}, []
    for name, spec in raw.items():
        grid = (spec or {}).get("grid") or {}
        models = _as_list(grid.get("model"), [])
        if not models:
            problems.append(f"experiment {name}: grid.model needs at least one model")
            continue
        groundings = _as_list(grid.get("grounding"), ["full"])
        reasonings = [_reasoning(r) for r in _as_list(grid.get("reasoning"), ["off"])]
        retries = _as_list(grid.get("retries"), [2])
        caches = _as_list(grid.get("cache"), [True])
        validates = _as_list(grid.get("validate"), [True])
        for g in groundings:
            if g not in GROUNDING_LEVELS:
                problems.append(f"experiment {name}: unknown grounding {g!r}")
        for r in reasonings:
            if r not in REASONING_LEVELS:
                problems.append(f"experiment {name}: unknown reasoning {r!r}")
        cells = []
        for model, g, r, k, c, v in itertools.product(models, groundings, reasonings, retries, caches, validates):
            try:
                provider = provider_for(model)
            except ValueError as exc:
                problems.append(f"experiment {name}: {exc}")
                continue
            cells.append(AgentSettings(provider, model, grounding=g, reasoning=r, retries=int(k), cache=bool(c),
                                       validate=bool(v)))

        ids = [str(i) for i in _as_list(spec.get("questions"), list(by_id))]
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            problems.append(f"experiment {name}: unknown question id(s) {', '.join(unknown)}")
        tiers = spec.get("tiers")
        if tiers is not None:
            ids = [i for i in ids if i in by_id and by_id[i].tier in _as_list(tiers, [])]
        experiments[name] = Experiment(
            name=name,
            description=str(spec.get("description", "")).strip(),
            cells=cells,
            question_ids=[i for i in ids if i in by_id],
            repeats=int(spec.get("repeats", 1)),
        )
    if problems:
        raise QuestionFileError("\n".join(problems))
    return experiments


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def static_problems(questions: list[Question], dictionary: dict[str, Any] | None = None) -> list[str]:
    """Checks that need no database: guardrails, determinism, leakage into the prompt."""
    dictionary = dictionary if dictionary is not None else load_dictionary()
    examples = {
        _normalise(str(e.get("request", ""))) for e in (dictionary.get("example_requests") or []) if isinstance(e, dict)
    }
    problems = []
    for q in questions:
        if _normalise(q.request) in examples:
            problems.append(f"{q.id}: the request is also an example request in the data dictionary (answer leak)")
        if not q.reference_sql:
            continue
        safety = check_script(q.reference_sql, DATA_TABLES, require_preview=False)
        problems += [f"{q.id}: reference fails the guardrails: {p}" for p in safety.problems]
        found = sorted({m.lower() for m in _NON_DETERMINISTIC.findall(q.reference_sql)})
        if found:
            problems.append(f"{q.id}: reference uses {', '.join(found)}, so its answer would drift over time")
        if q.order_matters and safety.kind == "report" and "order by" not in q.reference_sql.lower():
            problems.append(f"{q.id}: order_matters is true but the reference has no ORDER BY")
        if q.ignore_columns and safety.kind != "change":
            problems.append(f"{q.id}: ignore_columns only applies to change questions")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.questions", description=__doc__.split("\n\n")[0])
    parser.add_argument("--validate", action="store_true", help="also run every reference script")
    args = parser.parse_args(argv)
    try:
        questions = load_questions()
        experiments = load_experiments(questions=questions)
    except QuestionFileError as exc:
        print(f"Problems in the files:\n{exc}")
        return 1
    problems = static_problems(questions)
    if args.validate and not problems:
        from evals.grading import validate_references  # needs the eval database

        problems = validate_references(questions)

    tiers = sorted({q.tier for q in questions})
    print(f"{len(questions)} questions in tiers {', '.join(map(str, tiers))}: "
          + ", ".join(f"{sum(q.expected == e for q in questions)} {e}" for e in EXPECTED))
    for name, e in experiments.items():
        print(f"experiment {name}: {len(e.question_ids)} questions x {len(e.cells)} cells x {e.repeats} repeats "
              f"= {e.size} requests")
    if problems:
        print("\nProblems:\n" + "\n".join(f"- {p}" for p in problems))
        return 1
    print("All checks passed" + (" (including running the reference scripts)." if args.validate else "."))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Shared helpers for the Streamlit pages: connections, status, model options and the session spend cap.

Pure functions (no ``st.*``) are tested with plain pytest; the pages only lay things out.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import psycopg
import streamlit as st

from agent.assistant import AgentSettings
from agent.providers import PROVIDERS, REASONING_LEVELS, UnsupportedSetting, get_provider
from db.connection import MissingSetting, connect, connect_eval

DEFAULT_SESSION_BUDGET = 0.50
DEFAULT_MODEL = "claude-sonnet-5-5"


# ---------------------------------------------------------------------------
# Settings and options (pure)
# ---------------------------------------------------------------------------

def session_budget(env: dict[str, str] | None = None) -> float | None:
    """USD a browser session may spend on model calls, from APP_SESSION_BUDGET_USD (default 0.50).
    0 or a negative value turns the cap off (None)."""
    raw = (env if env is not None else os.environ).get("APP_SESSION_BUDGET_USD", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_SESSION_BUDGET
    except ValueError:
        value = DEFAULT_SESSION_BUDGET
    return value if value > 0 else None


def would_exceed(spent: float, next_estimate: float, budget: float | None) -> bool:
    return budget is not None and spent + next_estimate > budget


def model_options() -> list[tuple[str, str]]:
    """(provider, model) for every priced model, Anthropic first, in pricing.yaml order."""
    return [(name, model) for name in PROVIDERS for model in get_provider(name).models()]


def reasoning_options(provider: str, model: str) -> list[str]:
    """The reasoning levels this model can run with (e.g. Opus 5.5 can't turn thinking off)."""
    out = []
    for level in REASONING_LEVELS:
        try:
            get_provider(provider).reasoning_params(model, level)
            out.append(level)
        except UnsupportedSetting:
            pass
    return out


def key_status() -> dict[str, bool]:
    """Whether each provider's API key is set. Never returns the key itself."""
    return {name: get_provider(name).configured() for name in PROVIDERS}


def estimate_cost(settings: AgentSettings) -> float:
    """Expected USD for one request at these settings (past requests if any, otherwise a token estimate)."""
    from agent.grounding import build_system_prompt
    from evals.run import _history, estimate_request_cost

    prompt_chars = {settings.grounding: len(build_system_prompt(settings.grounding))}
    return estimate_request_cost(settings, _history(), prompt_chars)[0]


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DatabaseStatus:
    ok: bool
    error: str | None = None
    counts: dict[str, int] | None = None
    first_sale: str | None = None
    last_sale: str | None = None
    eval_db: bool = False


_COUNTS = """
SELECT (SELECT count(*) FROM items), (SELECT count(*) FROM locations), (SELECT count(*) FROM suppliers),
       (SELECT count(*) FROM sales_history), (SELECT count(*) FROM purchase_orders),
       (SELECT min(sale_date)::text FROM sales_history), (SELECT max(sale_date)::text FROM sales_history)
"""


@st.cache_data(ttl=60, show_spinner=False)
def database_status() -> DatabaseStatus:
    try:
        with connect("agent_reader", connect_timeout=3) as conn:
            items, locations, suppliers, sales, pos, first, last = conn.execute(_COUNTS).fetchone()
    except (psycopg.Error, MissingSetting) as exc:
        return DatabaseStatus(ok=False, error=f"{type(exc).__name__}: {str(exc).strip().splitlines()[0]}")
    try:
        with connect_eval("agent_reader", connect_timeout=3):
            eval_db = True
    except (psycopg.Error, MissingSetting):
        eval_db = False
    counts = {"items": items, "locations": locations, "suppliers": suppliers, "daily sales rows": sales,
              "purchase orders": pos}
    return DatabaseStatus(True, None, counts, first, last, eval_db)


def reader_connection() -> psycopg.Connection:
    """This browser session's agent_reader connection (psycopg connections must not be shared between
    sessions), reopened if it has closed or broken."""
    conn = st.session_state.get("_reader_conn")
    if conn is None or conn.closed or conn.broken:
        conn = connect("agent_reader")
        st.session_state["_reader_conn"] = conn
    return conn


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def system_prompt(grounding: str) -> str:
    from agent.grounding import build_system_prompt

    return build_system_prompt(grounding)


@st.cache_data(show_spinner=False)
def data_tables() -> list[str]:
    from agent.schema import load_schema, table_names

    return table_names(load_schema())


@dataclass
class LaneError:
    """A model that failed at the provider (after the SDK's own retries); the other models still show.

    Defined here, not in the page: Streamlit re-runs the page script on every interaction, which would make a
    new class each time, and an error kept in session state would then fail isinstance checks."""

    settings: AgentSettings
    message: str
    outcome: str = "api_error"


def model_provider(name: str):
    """The provider the assistant calls (tests replace this with a fake)."""
    return get_provider(name)


def open_reader() -> psycopg.Connection:
    """A separate agent_reader connection, for one model running in parallel with others (the caller closes it)."""
    return connect("agent_reader")


def make_assistant(settings: AgentSettings, conn: psycopg.Connection | None = None):
    """An Assistant for these settings. Test-runs use ``conn`` if given, otherwise this session's agent_reader
    connection; with database checks off, no connection is used at all. Call from the script thread: it reads
    cached Streamlit data (the system prompt and table names)."""
    from agent.assistant import Assistant

    if settings.validate and conn is None:
        conn = reader_connection()
    return Assistant(
        settings,
        provider=model_provider(settings.provider),
        system_prompt=system_prompt(settings.grounding),
        data_tables=data_tables(),
        conn=conn if settings.validate else None,
    )


def agreement(results: dict[str, object]) -> list[tuple[str, str, str]]:
    """For each pair of answered reports with test-run rows, (a, b, verdict) using the grader's rules (columns
    matched by content, numbers to 2 decimal places, row order ignored). Verdicts: "same", "a has extra
    columns" / "b has extra columns" (same rows otherwise), "different"."""
    from evals.grading import ResultSet, compare_results, normalise

    sets = {}
    for label, r in results.items():
        run = getattr(r, "run", None)
        if getattr(r, "outcome", None) == "answered" and run is not None and run.ok:
            sets[label] = ResultSet(run.columns, [tuple(normalise(v) for v in row) for row in run.rows])
    labels = list(sets)
    out = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            b_covers_a, strict, _ = compare_results(sets[a], sets[b])
            a_covers_b = compare_results(sets[b], sets[a])[0]
            if strict:
                verdict = "same"
            elif b_covers_a:
                verdict = f"{b} has extra columns"
            elif a_covers_b:
                verdict = f"{a} has extra columns"
            else:
                verdict = "different"
            out.append((a, b, verdict))
    return out


# ---------------------------------------------------------------------------
# Evaluation runs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunInfo:
    run_id: str
    experiment: str
    mode: str
    started: str
    description: str
    rows: int


def list_runs(root=None) -> list[RunInfo]:
    """Evaluation runs with results, newest first."""
    import csv
    import json

    from evals.run import RESULTS_DIR

    root = root or RESULTS_DIR
    runs = []
    for d in root.iterdir() if root.exists() else []:
        results, manifest = d / "results.csv", d / "manifest.json"
        if not (results.exists() and manifest.exists()):
            continue
        m = json.loads(manifest.read_text(encoding="utf-8"))
        with open(results, encoding="utf-8") as f:
            rows = sum(1 for _ in csv.DictReader(f))
        runs.append(RunInfo(m["run_id"], m.get("experiment", ""), m.get("mode", ""), m.get("started", ""),
                            m.get("description", ""), rows))
    return sorted(runs, key=lambda r: r.started, reverse=True)


# ---------------------------------------------------------------------------
# Manual scores
# ---------------------------------------------------------------------------

def scores_path():
    """Where manual scores are saved (tests point this at a temporary file)."""
    from evals.manual_scores import SCORES_PATH

    return SCORES_PATH

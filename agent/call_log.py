"""Append every model call and every request to CSV files in ``logs/`` (gitignored).

Two files:
    agent_calls.csv     one row per model call (a request with retries makes several): tokens, cost, latency
    agent_requests.csv  one row per request: settings, outcome, attempts, total cost and latency, final script

The columns are fixed, so files from different runs can be concatenated with pandas.
"""

from __future__ import annotations

import csv
import threading
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.assistant import AgentResult

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
CALLS_FILE = "agent_calls.csv"
REQUESTS_FILE = "agent_requests.csv"

# Requests can run in parallel (the app compares models side by side); one writer at a time keeps rows whole
_WRITE_LOCK = threading.Lock()

SETTING_FIELDS = ["provider", "model", "grounding", "reasoning", "cache", "retries", "validate", "row_limit"]

CALL_FIELDS = [
    "request_id", "timestamp", "attempt", *SETTING_FIELDS, "reasoning_native",
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "cache_write_1h_tokens",
    "reasoning_tokens", "total_cost", "latency_s", "stop_reason", "response_id", "attempt_outcome", "problem",
]

REQUEST_FIELDS = [
    "request_id", "timestamp", *SETTING_FIELDS, "request", "outcome", "kind", "attempts", "retries_used",
    "total_cost", "total_latency_s", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
    "preview_count", "rows_returned", "sql", "problems",
]


def _header(path: Path) -> list[str] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return next(csv.reader(f), None)


def _append(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = _header(path)
    if header is not None and header != fields:
        # The columns changed (a new setting was added): keep the old file under a dated name, start a new one
        path.rename(path.with_name(f"{path.stem}-until-{datetime.now().strftime('%Y%m%d-%H%M%S')}{path.suffix}"))
        header = None
    new_file = header is None
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def call_rows(result: AgentResult) -> list[dict[str, Any]]:
    settings = result.settings.as_dict()
    rows = []
    for attempt in result.attempts:
        row = attempt.call.as_row()
        row.update(settings)  # the requested settings, e.g. reasoning level, win over the call's own copy
        row.update(
            request_id=result.request_id,
            timestamp=result.timestamp,
            attempt=attempt.number,
            attempt_outcome=attempt.outcome,
            problem=attempt.problem,
        )
        rows.append(row)
    return rows


def request_row(result: AgentResult) -> dict[str, Any]:
    usage = result.total_usage()
    return {
        **result.settings.as_dict(),
        "request_id": result.request_id,
        "timestamp": result.timestamp,
        "request": result.request,
        "outcome": result.outcome,
        "kind": result.kind,
        "attempts": len(result.attempts),
        "retries_used": result.retries_used,
        "total_cost": result.total_cost,
        "total_latency_s": None if result.total_latency_s is None else round(result.total_latency_s, 3),
        **usage,
        "preview_count": result.change.preview_count if result.change else None,
        "rows_returned": len(result.run.rows) if result.run and result.run.ok else None,
        "sql": result.sql,
        "problems": " | ".join(result.problems),
    }


def log_result(result: AgentResult, log_dir: Path = LOG_DIR) -> None:
    calls, request = call_rows(result), [request_row(result)]
    with _WRITE_LOCK:
        _append(log_dir / CALLS_FILE, CALL_FIELDS, calls)
        _append(log_dir / REQUESTS_FILE, REQUEST_FIELDS, request)

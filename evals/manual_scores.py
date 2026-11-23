"""Manual scores: the owner's own judgement of outputs from the SQL Query Assistant page.

Kept apart from the automatic evaluation: automatic grading compares against reference scripts for a fixed
question set; manual scores capture judgement on ad-hoc requests. Saved to ``evals/manual_scores.csv``
(committed, as evaluation evidence). The file is append-only: scoring an output again adds a row, and the latest
row for each request id counts.
"""

from __future__ import annotations

import csv
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from agent.assistant import AgentResult

SCORES_PATH = Path(__file__).resolve().parent / "manual_scores.csv"

SCORES = {"correct": "Correct", "partly_correct": "Partly correct", "wrong": "Wrong"}  # value -> label

SCORE_FIELDS = [
    "scored_at", "request_id", "request", "lane", "blind", "provider", "model", "grounding", "reasoning", "cache",
    "retries", "validate", "outcome", "kind", "sql", "total_cost", "latency_s", "score", "note",
]
SETTING_COLUMNS = ["provider", "model", "grounding", "reasoning", "retries", "cache", "validate"]

_LOCK = threading.Lock()


def save_score(
    result: AgentResult, score: str, note: str = "", *, lane: str | None = None, blind: bool = False,
    path: Path = SCORES_PATH,
) -> dict[str, Any]:
    """Append one score for one output and return the row written."""
    if score not in SCORES:
        raise ValueError(f"score must be one of {', '.join(SCORES)}, not {score!r}")
    s = result.settings
    row = {
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request_id": result.request_id,
        "request": result.request,
        "lane": lane or "",
        "blind": blind,
        "provider": s.provider, "model": s.model, "grounding": s.grounding, "reasoning": s.reasoning,
        "cache": s.cache, "retries": s.retries, "validate": s.validate,
        "outcome": result.outcome,
        "kind": result.kind or "",
        "sql": result.sql or "",
        "total_cost": result.total_cost,
        "latency_s": None if result.total_latency_s is None else round(result.total_latency_s, 3),
        "score": score,
        "note": note.strip(),
    }
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SCORE_FIELDS)
            if new:
                writer.writeheader()
            writer.writerow(row)
    return row


def load_scores(path: Path = SCORES_PATH) -> pd.DataFrame:
    """The latest score for each request id (an output scored twice counts once, with its newest score)."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=SCORE_FIELDS)
    df = pd.read_csv(path, dtype={"request_id": str, "note": str, "lane": str})
    df = df.sort_values("scored_at", kind="stable").drop_duplicates("request_id", keep="last")
    return df.reset_index(drop=True)


def latest_scores(path: Path = SCORES_PATH) -> dict[str, str]:
    """request id -> score value."""
    df = load_scores(path)
    return dict(zip(df["request_id"], df["score"]))


def _setting(row: pd.Series) -> str:
    checks = "on" if str(row["validate"]) in ("True", "true", "1") else "off"
    cache = "on" if str(row["cache"]) in ("True", "true", "1") else "off"
    return (f"{row['model']} · {row['grounding']} · reasoning {row['reasoning']} · retries {row['retries']} · "
            f"cache {cache} · db checks {checks}")


def summarise_scores(df: pd.DataFrame) -> pd.DataFrame:
    """One row per setting: counts by score, share correct with a 95% Wilson interval, cost per correct."""
    from evals.summarise import wilson

    if df.empty:
        return pd.DataFrame()
    rows = []
    for keys, g in df.groupby(SETTING_COLUMNS, dropna=False, sort=True):
        n = len(g)
        correct = int((g["score"] == "correct").sum())
        low, high = wilson(correct, n)
        total_cost = pd.to_numeric(g["total_cost"], errors="coerce").sum(min_count=1)
        rows.append({
            **dict(zip(SETTING_COLUMNS, keys)),
            "setting": _setting(g.iloc[0]),
            "scored": n,
            "correct": correct,
            "partly_correct": int((g["score"] == "partly_correct").sum()),
            "wrong": int((g["score"] == "wrong").sum()),
            "share_correct": correct / n,
            "ci_low": low,
            "ci_high": high,
            "cost_per_correct": total_cost / correct if correct else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["share_correct", "scored"], ascending=[False, False])

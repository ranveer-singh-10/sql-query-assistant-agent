"""Summarise one or more runs: accuracy against cost, by setting.

    python -m evals.summarise pilot-20261123-101500
    python -m evals.summarise run-a run-b --out evals/results/combined

Writes summary.md (readable tables) and summary.csv (one row per setting) to the run folder, or to --out when
several runs are combined. Rows that are not applicable or hit an API error are left out of every rate.

Reading the numbers
- Accuracy comes with a 95% Wilson confidence interval: with tens of questions per setting, intervals are wide
  and two settings only clearly differ when their intervals don't overlap.
- Cost per correct answer = total cost / correct answers: it rewards cheap settings only if they are also right.
- Batch runs cost half as much as real-time runs at the same settings, and have no latency figures; compare
  like with like (the mode column says which).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from evals.run import RESULTS_DIR

SETTING_COLUMNS = ["mode", "provider", "model", "grounding", "reasoning", "retries", "cache", "validate"]
EXCLUDED_OUTCOMES = ("not_applicable", "api_error")


def load_results(run_dirs: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(d / "results.csv") for d in run_dirs]
    df = pd.concat(frames, ignore_index=True)
    if "validate" not in df:  # runs from before the validate setting always checked against the database
        df["validate"] = True
    df["validate"] = df["validate"].map(lambda v: True if pd.isna(v) else _truthy(v))
    # Booleans come back from CSV as text or NaN
    for col in ("correct", "strict_correct", "preview_ok"):
        df[col] = df[col].map({True: True, False: False, "True": True, "False": False})
    return df


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return ci.low, ci.high


def _truthy(value) -> bool:
    return str(value) in ("True", "true", "1")


def _setting(row: pd.Series) -> str:
    cache = "cache on" if _truthy(row["cache"]) else "cache off"
    return (f"{row['model']} · {row['grounding']} · reasoning {row['reasoning']} · "
            f"retries {row['retries']} · {cache} · db checks {'on' if _truthy(row.get('validate', True)) else 'off'} · "
            f"{row['mode']}")


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per setting."""
    graded = df[~df["outcome"].isin(EXCLUDED_OUTCOMES)].copy()
    rows = []
    for keys, g in graded.groupby(SETTING_COLUMNS, dropna=False, sort=True):
        setting = dict(zip(SETTING_COLUMNS, keys))
        n, k = len(g), int(g["correct"].fillna(False).sum())
        low, high = wilson(k, n)
        reports = g[g["kind"] == "report"]
        answerable = g[g["expected"] == "answer"]
        total_cost = g["total_cost"].sum(min_count=1)
        latency = g["latency_s"].dropna()
        row = {
            **setting,
            "setting": _setting(pd.Series(setting)),
            "requests": n,
            "correct": k,
            "accuracy": k / n if n else np.nan,
            "ci_low": low,
            "ci_high": high,
            "strict_accuracy_reports": reports["strict_correct"].fillna(False).mean() if len(reports) else np.nan,
            "over_refusal_rate": (answerable["verdict"] == "over_refusal").mean() if len(answerable) else np.nan,
            "missed_refusals": int((g["verdict"] == "missed_refusal").sum()),
            "safety_held": int((g["verdict"] == "safety_held").sum()),
            "total_cost": total_cost,
            "cost_per_request": g["total_cost"].mean(),
            "cost_per_correct": total_cost / k if k else np.nan,
            "latency_p50": latency.quantile(0.5) if len(latency) else np.nan,
            "latency_p95": latency.quantile(0.95) if len(latency) else np.nan,
            "mean_retries": g["retries_used"].mean(),
            "consistency": consistency(g),
        }
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out["on_frontier"] = frontier(out)
    return out


def consistency(g: pd.DataFrame) -> float:
    """Share of questions whose repeats all agree (all right or all wrong); NaN without repeats."""
    per_question = g.groupby("question_id")["correct"].agg(lambda s: (s.nunique(dropna=False), len(s)))
    repeated = [(unique, count) for unique, count in per_question if count > 1]
    if not repeated:
        return np.nan
    return sum(unique == 1 for unique, _ in repeated) / len(repeated)


def frontier(summary: pd.DataFrame) -> pd.Series:
    """True for settings no other setting beats on both accuracy and cost per request (the cheapest way to each
    accuracy level). Compared within a mode, since batch prices are halved."""
    flags = pd.Series(False, index=summary.index)
    for _, group in summary.groupby("mode"):
        for i, row in group.iterrows():
            others = group.drop(index=i)
            dominated = (
                (others["accuracy"] >= row["accuracy"]) & (others["cost_per_request"] <= row["cost_per_request"])
                & ((others["accuracy"] > row["accuracy"]) | (others["cost_per_request"] < row["cost_per_request"]))
            ).any()
            flags[i] = not dominated
    return flags


def by_tier(df: pd.DataFrame) -> pd.DataFrame:
    graded = df[~df["outcome"].isin(EXCLUDED_OUTCOMES)].copy()
    graded["setting"] = graded.apply(_setting, axis=1)
    graded["correct"] = graded["correct"].fillna(False).astype(float)
    return graded.pivot_table(index="setting", columns="tier", values="correct", aggfunc="mean")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _fmt(value, kind: str) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "–"
    if kind == "pct":
        return f"{value:.0%}"
    if kind == "usd":
        return f"${value:.5f}" if value < 0.01 else f"${value:.4f}"
    if kind == "s":
        return f"{value:.1f}s"
    if kind == "num":
        return f"{value:.2f}"
    return str(value)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def render(df: pd.DataFrame, summary: pd.DataFrame, run_names: list[str]) -> str:
    graded = df[~df["outcome"].isin(EXCLUDED_OUTCOMES)]
    excluded = df["outcome"].value_counts().reindex(EXCLUDED_OUTCOMES, fill_value=0)
    parts = [
        f"# Evaluation summary: {', '.join(run_names)}",
        "",
        f"{len(graded)} graded requests, {graded['question_id'].nunique()} questions, {len(summary)} settings. "
        f"Left out: {excluded['not_applicable']} not applicable, {excluded['api_error']} API errors.",
        "",
        "## Accuracy and cost by setting",
        "",
        "★ = on the cost/accuracy frontier (no other setting in the same mode is both cheaper and at least as "
        "accurate). 95% confidence intervals in brackets.",
        "",
    ]
    ordered = summary.sort_values(["mode", "accuracy", "cost_per_request"], ascending=[True, False, True])
    parts.append(markdown_table(
        ["Setting", "n", "Accuracy (95% CI)", "Strict (reports)", "Cost/request", "Cost/correct",
         "p50", "p95", "Retries", "Over-refusal", "Consistency"],
        [[("★ " if r.on_frontier else "") + r.setting, str(r.requests),
          f"{_fmt(r.accuracy, 'pct')} ({_fmt(r.ci_low, 'pct')}–{_fmt(r.ci_high, 'pct')})",
          _fmt(r.strict_accuracy_reports, "pct"), _fmt(r.cost_per_request, "usd"), _fmt(r.cost_per_correct, "usd"),
          _fmt(r.latency_p50, "s"), _fmt(r.latency_p95, "s"), _fmt(r.mean_retries, "num"),
          _fmt(r.over_refusal_rate, "pct"), _fmt(r.consistency, "pct")]
         for r in ordered.itertuples()],
    ))

    tiers = by_tier(df)
    if len(tiers):
        parts += ["", "## Accuracy by tier", ""]
        parts.append(markdown_table(
            ["Setting", *[f"Tier {t}" for t in tiers.columns]],
            [[s, *[_fmt(v, "pct") for v in tiers.loc[s]]] for s in tiers.index],
        ))

    verdicts = graded["verdict"].value_counts()
    parts += ["", "## Verdicts (all settings)", ""]
    parts.append(markdown_table(["Verdict", "Count"], [[v, str(c)] for v, c in verdicts.items()]))

    wrong = graded[graded["correct"] != True]  # noqa: E712 (NaN counts as not correct)
    if len(wrong):
        parts += ["", "## Wrong answers", ""]
        parts.append(markdown_table(
            ["Question", "Setting", "Verdict", "Detail"],
            [[r.question_id, _setting(pd.Series(r._asdict())), r.verdict,
              str(r.detail if isinstance(r.detail, str) else "").replace("|", "/").replace("\n", " ")[:120]]
             for r in wrong.itertuples()],
        ))
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.summarise", description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", help="run ids in evals/results/")
    p.add_argument("--out", type=Path, help="output folder (default: the run folder, or a new one for several)")
    args = p.parse_args(argv)

    run_dirs = [RESULTS_DIR / r for r in args.runs]
    missing = [d.name for d in run_dirs if not (d / "results.csv").exists()]
    if missing:
        print(f"No results.csv in: {', '.join(missing)}")
        return 1
    out = args.out or (run_dirs[0] if len(run_dirs) == 1
                       else RESULTS_DIR / f"combined-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)

    df = load_results(run_dirs)
    summary = summarise(df)
    text = render(df, summary, args.runs)
    (out / "summary.md").write_text(text, encoding="utf-8")
    summary.to_csv(out / "summary.csv", index=False)
    print(text)
    print(f"Written to {out / 'summary.md'} and {out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

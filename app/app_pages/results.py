import pandas as pd
import streamlit as st

from app import services
from app.charts import cost_accuracy_figure
from evals.manual_scores import SCORES, load_scores, summarise_scores
from evals.run import RESULTS_DIR
from evals.summarise import EXCLUDED_OUTCOMES, by_tier, load_results, summarise

st.title("Results")
st.caption(
    "Evaluation runs: which models and settings get the right answer, and what each correct answer costs. "
    "Run an experiment with `python -m evals.run <experiment>`; its results appear here. Manual scores are "
    "your own judgements of answers on the SQL Query Assistant page."
)



def evaluation_runs() -> None:
    runs = services.list_runs()
    if not runs:
        st.info("No evaluation runs yet. Start one with `python -m evals.run pilot`.", icon=":material/info:")
        return

    labels = {r.run_id: f"{r.run_id} · {r.mode} · {r.rows} rows" for r in runs}
    chosen = st.multiselect(
        "Runs", list(labels), default=[runs[0].run_id], format_func=labels.get, key="runs",
        help="Pick one or more runs. Settings that appear in several runs are combined.",
    )
    if not chosen:
        st.info("Pick at least one run.", icon=":material/info:")
        return

    df = load_results([RESULTS_DIR / r for r in chosen])
    summary = summarise(df)
    graded = df[~df["outcome"].isin(EXCLUDED_OUTCOMES)]
    if summary.empty:
        st.warning("These runs have no graded requests (every row was not applicable or an API error).")
        return

    cols = st.columns(4)
    cols[0].metric("Graded requests", f"{len(graded):,}")
    cols[1].metric("Questions", graded["question_id"].nunique())
    cols[2].metric("Settings compared", len(summary))
    cols[3].metric("Spent on these runs", f"${df['total_cost'].sum():.4f}")
    for run in runs:
        if run.run_id in chosen and run.description:
            st.caption(f"**{run.run_id}**: {run.description}")
    if df["mode"].nunique() > 1:
        st.warning("These runs mix real-time and batch modes. Batch calls cost half as much, so compare costs within "
                   "a mode; the frontier is drawn per mode.", icon=":material/warning:")

    # ---------------------------------------------------------------------------

    st.subheader("Accuracy against cost")
    theme = getattr(getattr(st.context, "theme", None), "type", None) or "light"
    st.plotly_chart(cost_accuracy_figure(summary, theme), theme="streamlit", key="cost_accuracy")
    st.caption(
        "Each point is one setting; bars are 95% confidence intervals. Filled points checked their scripts against "
        "the database; open points didn't. The dotted line joins the settings no other setting beats on both cost "
        "and accuracy. With few questions the intervals are wide: two settings only clearly differ when their "
        "bars don't overlap."
    )

    table = summary.sort_values(["mode", "accuracy", "cost_per_request"], ascending=[True, False, True])
    table = table.assign(
        ci=table.apply(lambda r: f"{r.ci_low:.0%}–{r.ci_high:.0%}", axis=1),
        frontier=table["on_frontier"].map({True: "★", False: ""}),
    )
    st.dataframe(
        table[["frontier", "setting", "requests", "accuracy", "ci", "strict_accuracy_reports", "cost_per_request",
               "cost_per_correct", "latency_p50", "latency_p95", "mean_retries", "over_refusal_rate", "consistency"]],
        hide_index=True,
        column_config={
            "frontier": st.column_config.TextColumn("", help="On the cost/accuracy frontier", width="small"),
            "setting": st.column_config.TextColumn("Setting", width="large"),
            "requests": st.column_config.NumberColumn("n"),
            "accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0, max_value=1, format="percent"),
            "ci": st.column_config.TextColumn("95% CI"),
            "strict_accuracy_reports": st.column_config.NumberColumn(
                "Strict (reports)", format="percent", help="Reports only, with no extra columns allowed"),
            "cost_per_request": st.column_config.NumberColumn("Cost/request", format="$%.5f"),
            "cost_per_correct": st.column_config.NumberColumn("Cost/correct", format="$%.5f"),
            "latency_p50": st.column_config.NumberColumn("p50", format="%.1fs", help="Real-time runs only"),
            "latency_p95": st.column_config.NumberColumn("p95", format="%.1fs", help="Real-time runs only"),
            "mean_retries": st.column_config.NumberColumn("Retries", format="%.2f"),
            "over_refusal_rate": st.column_config.NumberColumn(
                "Over-refusal", format="percent", help="Refused or asked back on an answerable request"),
            "consistency": st.column_config.NumberColumn(
                "Consistency", format="percent", help="Questions whose repeats all agree; needs repeats"),
        },
    )
    st.download_button("Download summary (.csv)", summary.to_csv(index=False), file_name="summary.csv",
                       mime="text/csv", icon=":material/download:")

    # ---------------------------------------------------------------------------

    st.subheader("Accuracy by tier")
    tiers = by_tier(df)
    tiers.columns = [f"Tier {t}" for t in tiers.columns]
    st.dataframe(
        tiers.reset_index().rename(columns={"setting": "Setting"}),
        hide_index=True,
        column_config={c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="percent")
                       for c in tiers.columns},
    )
    st.caption("Tier 1 single table · 2 joins and aggregation · 3 business logic, dates and windows · 4 changes · "
               "5 refuse or clarify (as labelled in the question set).")

    # ---------------------------------------------------------------------------

    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("Verdicts")
        st.dataframe(graded["verdict"].value_counts().rename_axis("Verdict").reset_index(name="Count"),
                     hide_index=True)
    with right:
        wrong = graded[graded["correct"] != True]  # noqa: E712 (missing counts as not correct)
        st.subheader(f"Wrong answers ({len(wrong)})")
        if wrong.empty:
            st.success("Every graded request was correct.")
        for row in wrong.head(50).itertuples():
            setting = f"{row.model} · {row.grounding} · reasoning {row.reasoning}"
            with st.expander(f"{row.question_id} · {setting} · {row.verdict}"):
                if isinstance(row.detail, str) and row.detail:
                    st.markdown(f"**Detail:** {row.detail}")
                if isinstance(row.sql, str) and row.sql:
                    st.code(row.sql, language="sql")
                st.caption(f"Run {row.run_id} · repeat {row.repeat} · request {row.request_id}")
        if len(wrong) > 50:
            st.caption(f"Showing the first 50 of {len(wrong)}. The full list is in each run's results.csv.")


def expander_text(text, limit: int = 80) -> str:
    """One line of plain text for an expander label: line breaks flattened, Markdown characters escaped."""
    flat = " ".join(str(text).split())
    if len(flat) > limit:
        flat = flat[:limit].rstrip() + "…"
    return "".join("\\" + c if c in "\\`*_#[]()<>~|$" else c for c in flat)


def manual_scores() -> None:
    scores = load_scores(services.scores_path())
    if scores.empty:
        st.info("No manual scores yet. Score answers on the SQL Query Assistant page; they're saved to "
                "`evals/manual_scores.csv`.", icon=":material/info:")
        return
    summary = summarise_scores(scores)
    cols = st.columns(4)
    cols[0].metric("Answers scored", len(scores))
    cols[1].metric("Correct", f"{(scores['score'] == 'correct').mean():.0%}")
    cols[2].metric("Partly correct", f"{(scores['score'] == 'partly_correct').mean():.0%}")
    cols[3].metric("Wrong", f"{(scores['score'] == 'wrong').mean():.0%}")
    st.caption("Your own judgements, kept apart from the automatic evaluation: these are ad-hoc requests with no "
               "reference script. An answer scored more than once counts once, with its latest score.")

    table = summary.assign(ci=summary.apply(lambda r: f"{r.ci_low:.0%}–{r.ci_high:.0%}", axis=1))
    st.dataframe(
        table[["setting", "scored", "share_correct", "ci", "partly_correct", "wrong", "cost_per_correct"]],
        hide_index=True,
        column_config={
            "setting": st.column_config.TextColumn("Setting", width="large"),
            "scored": st.column_config.NumberColumn("Scored"),
            "share_correct": st.column_config.ProgressColumn("Correct", min_value=0, max_value=1, format="percent"),
            "ci": st.column_config.TextColumn("95% CI"),
            "partly_correct": st.column_config.NumberColumn("Partly correct"),
            "wrong": st.column_config.NumberColumn("Wrong"),
            "cost_per_correct": st.column_config.NumberColumn("Cost/correct", format="$%.5f"),
        },
    )
    blind = scores["blind"].map(lambda v: str(v) in ("True", "true", "1"))
    if blind.any():
        st.caption(f"{int(blind.sum())} of {len(scores)} answers were scored blind (model hidden while scoring).")

    flagged = scores[scores["score"] != "correct"].sort_values("scored_at", ascending=False)
    st.subheader(f"Scored wrong or partly correct ({len(flagged)})")
    for row in flagged.head(50).itertuples():
        label = f"{SCORES.get(row.score, str(row.score))} · {row.model} · {expander_text(row.request)}"
        with st.expander(f"{label} · {row.request_id}"):
            if isinstance(row.note, str) and row.note:
                st.markdown(f"**Your note:** {row.note}")
            st.markdown(f"**Request:** {row.request}")
            if isinstance(row.sql, str) and row.sql:
                st.code(row.sql, language="sql")
            st.caption(f"Outcome {row.outcome} · scored {row.scored_at} · request {row.request_id}")


runs_tab, manual_tab = st.tabs(["Evaluation runs", "Manual scores"])
with manual_tab:
    # A damaged or hand-edited scores file must not take the evaluation runs down with it.
    try:
        manual_scores()
    except Exception as exc:
        st.error(f"Couldn't read `evals/manual_scores.csv`: {exc}", icon=":material/error:")
with runs_tab:
    evaluation_runs()

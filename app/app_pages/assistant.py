import random
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import psycopg
import streamlit as st

from agent.assistant import AgentResult, AgentSettings
from agent.grounding import GROUNDING_LEVELS
from app import services
from app.services import LaneError
from db.connection import MissingSetting
from evals.manual_scores import SCORES, latest_scores, save_score

EXAMPLES = [
    "How many active items are there in each category?",
    "Which items are below their reorder point at each location?",
    "Show total units sold per month for item FAS-001 in 2025.",
    "Set the on-hand stock of item FAS-001 at the NTH location to 120.",
    "Raise the service level for Safety items at NTH to 0.98 from 1 February 2026.",
]
PROVIDER_NAMES = {"anthropic": "Anthropic", "openai": "OpenAI"}
HEADINGS = {
    "answered": ("success", "Answered"),
    "clarified": ("info", "The assistant needs more information"),
    "refused": ("warning", "Refused"),
    "format_error": ("error", "Failed: the reply couldn't be read"),
    "unsafe": ("error", "Failed: the script didn't pass the guardrails"),
    "run_error": ("error", "Failed: the script had errors"),
}
LETTERS = "ABC"
LANE_DEFAULTS = ["claude-sonnet-5-5", "gpt-6.1-terra", "claude-haiku-5-5"]


st.session_state.setdefault("spent", 0.0)
st.session_state.setdefault("history", [])  # newest first: {"request", "lanes": {letter: result}, "blind", "order"}
if "scores" not in st.session_state:  # request id -> score value, including scores saved in earlier sessions
    st.session_state.scores = latest_scores(services.scores_path())


def use_example():
    if st.session_state.example:
        st.session_state.request = st.session_state.example


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

options = services.model_options()
labels = [f"{model} ({PROVIDER_NAMES.get(p, p)})" for p, model in options]
keys = services.key_status()


def lane_settings(i: int) -> AgentSettings:
    default = next((k for k, (_, m) in enumerate(options) if m == LANE_DEFAULTS[i]), 0)
    choice = st.selectbox("Model", labels, index=default, key=f"model_{i}")
    provider, model = options[labels.index(choice)]
    levels = services.reasoning_options(provider, model)
    reasoning = st.selectbox(
        "Reasoning", levels, index=levels.index("off") if "off" in levels else 0, key=f"reasoning_{i}",
        help="Off, low or high on a scale shared by both providers. Some models can't turn reasoning off.",
    )
    grounding = st.selectbox(
        "Grounding", GROUNDING_LEVELS, index=GROUNDING_LEVELS.index("full"), key=f"grounding_{i}",
        help="How much the model is told: the schema only, plus table descriptions, or plus business "
             "definitions, join paths and examples.",
    )
    retries = st.number_input("Retries", min_value=0, max_value=3, value=2, key=f"retries_{i}",
                              help="How many times a problem is fed back to the model. 0 turns retries off.")
    cache = st.toggle("Prompt caching", value=True, key=f"cache_{i}",
                      help="Caches the system prompt on Anthropic. OpenAI caches repeated prompts automatically.")
    validate = st.toggle(
        "Check scripts against the database", value=True, key=f"validate_{i}",
        help="On: reports are test-run, changes are compiled and their preview count is run, and errors are fed "
             "back for a retry. Off: the script is generated and checked by the guardrails only; nothing touches "
             "the database.",
    )
    return AgentSettings(provider=provider, model=model, grounding=grounding, reasoning=reasoning,
                         cache=cache, retries=int(retries), validate=validate)


with st.sidebar:
    st.header("Settings")
    n_lanes = st.radio(
        "Models to compare", [1, 2, 3], horizontal=True, key="lanes",
        help="Run the same request on up to three models at once and see the answers side by side. The same "
             "model can be used more than once, for example with different settings or to check consistency.",
    )
    lanes: dict[str, AgentSettings] = {}
    for i in range(n_lanes):
        if n_lanes == 1:
            lanes[LETTERS[i]] = lane_settings(i)
        else:
            with st.expander(f"Model {LETTERS[i]}", expanded=True):
                lanes[LETTERS[i]] = lane_settings(i)
    blind = False
    if n_lanes > 1:
        blind = st.toggle(
            "Hide model names until scored", value=False, key="blind",
            help="Blind scoring: the answers are shown in a random order as Answer 1, 2, 3, with model names, "
                 "costs and the comparison hidden until you've scored every answer.",
        )
    st.divider()
    budget = services.session_budget()
    spent = st.session_state.spent
    st.metric("Spent this session", f"${spent:.4f}",
              help="Total cost of model calls in this browser session, from config/pricing.yaml.")
    if budget is not None:
        st.progress(min(spent / budget, 1.0), text=f"Limit ${budget:.2f}")

# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

st.title("SQL Query Assistant")
st.caption(
    "Ask for a report or a bulk change in plain English. Reports are test-run and the first rows shown. "
    "Change scripts are never run: you get a preview and the change wrapped in a transaction that rolls back."
    + (f" Comparing {n_lanes} models side by side." if n_lanes > 1 else "")
)
st.pills("Examples", EXAMPLES, key="example", on_change=use_example, label_visibility="collapsed")

with st.form("ask"):
    request = st.text_area("Request", key="request", height=90,
                           placeholder="e.g. Which suppliers have the most overdue purchase orders?")
    button = "Generate script" if n_lanes == 1 else f"Compare {n_lanes} models"
    submitted = st.form_submit_button(button, type="primary", icon=":material/play_arrow:")


def check_ready(text: str) -> float | None:
    """Problems that stop the request before any call; returns the estimated total cost if it can go ahead."""
    if not text.strip():
        st.warning("Type a request first.")
        return None
    missing = sorted({PROVIDER_NAMES.get(s.provider, s.provider) for s in lanes.values() if not keys.get(s.provider)})
    if missing:
        st.error(f"There's no API key for {', '.join(missing)}. Add it to `.env`, or choose other models.")
        return None
    try:
        estimate = sum(services.estimate_cost(s) for s in lanes.values())
    except (psycopg.Error, MissingSetting) as exc:
        st.error(f"Can't reach the database, which the assistant needs for the schema. "
                 f"Start it with `docker compose up -d`.\n\n{exc}")
        return None
    if services.would_exceed(st.session_state.spent, estimate, budget):
        st.error(f"This request (about ${estimate:.4f}) would take this session past its ${budget:.2f} limit. "
                 "Raise `APP_SESSION_BUDGET_USD` in `.env` and restart the app to continue.")
        return None
    return estimate


def run_single(text: str, settings: AgentSettings) -> AgentResult | LaneError:
    """One model, with live progress per attempt."""
    assistant = services.make_assistant(settings)
    run = assistant.start(text)
    with st.status(f"Asking {settings.model}…", expanded=True) as status:
        try:
            while not run.done:
                n = len(run.result.attempts) + 1
                st.write(f"Attempt {n}: asking {settings.model}" + (" with the problem fed back" if n > 1 else ""))
                run.record(assistant.provider.complete(
                    settings.model, assistant.system_prompt, run.user, reasoning=settings.reasoning,
                    max_tokens=settings.max_tokens, cache=settings.cache,
                ))
                last = run.result.attempts[-1]
                st.write(f"Attempt {n}: " + ("ok" if last.problem is None else last.problem.splitlines()[0]))
        except Exception as exc:  # the provider failed after the SDK's own retries
            status.update(label="The model provider returned an error", state="error")
            return LaneError(settings, f"{type(exc).__name__}: {exc}")
        result = assistant.finish(run)
        failed = result.outcome in ("format_error", "unsafe", "run_error")
        status.update(label=HEADINGS[result.outcome][1], state="error" if failed else "complete", expanded=False)
    return result


def run_parallel(text: str) -> dict[str, AgentResult | LaneError]:
    """Every model at once, each in its own thread with its own database connection."""
    conns, out = [], {}
    try:
        assistants = {}
        for letter, s in lanes.items():  # built here: they read cached Streamlit data
            conn = services.open_reader() if s.validate else None
            if conn is not None:
                conns.append(conn)
            assistants[letter] = services.make_assistant(s, conn=conn)
        with st.status(f"Asking {len(lanes)} models at the same time…", expanded=True) as status:
            with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
                futures = {pool.submit(a.ask, text): letter for letter, a in assistants.items()}
                for future in as_completed(futures):
                    letter = futures[future]
                    model = lanes[letter].model
                    try:
                        out[letter] = future.result()
                        done = HEADINGS[out[letter].outcome][1].lower()
                    except Exception as exc:  # one provider failing doesn't stop the others
                        out[letter] = LaneError(lanes[letter], f"{type(exc).__name__}: {exc}")
                        done = "the model provider returned an error"
                    # Blind scoring: don't say which model finished, or in what order
                    st.write(f"{len(out)} of {len(lanes)} answers finished" if blind else f"{letter} · {model}: {done}")
            status.update(label=f"{len(lanes)} models finished", state="complete", expanded=False)
    finally:
        for conn in conns:
            conn.close()
    return {letter: out[letter] for letter in lanes}  # in lane order, not finishing order


if submitted:
    if check_ready(request) is not None:
        try:
            if n_lanes == 1:
                results = {"A": run_single(request, lanes["A"])}
            else:
                results = run_parallel(request)
        except (psycopg.Error, MissingSetting) as exc:
            st.error(f"Can't reach the database. Start it with `docker compose up -d`.\n\n{exc}")
            results = None
        if results:
            st.session_state.spent += sum(getattr(r, "total_cost", None) or 0.0 for r in results.values())
            order = list(results)
            if blind and len(results) > 1:
                random.shuffle(order)
            st.session_state.history.insert(
                0, {"request": request, "lanes": results, "blind": blind and len(results) > 1, "order": order})
            st.rerun()  # refresh the spend shown in the sidebar

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def settings_line(s: AgentSettings) -> str:
    return (f"grounding {s.grounding} · reasoning {s.reasoning} · retries {s.retries} · "
            f"cache {'on' if s.cache else 'off'} · database checks {'on' if s.validate else 'off'}")


def score_form(result: AgentResult, lane: str, blind: bool) -> None:
    """Your own judgement of this output, saved to evals/manual_scores.csv. Scoring again replaces it."""
    rid = result.request_id
    current = st.session_state.scores.get(rid)
    with st.form(f"score-form-{rid}"):
        choice = st.radio(
            "Your score" if current is None else f"Your score (saved: {SCORES[current]})",
            list(SCORES), format_func=SCORES.get, horizontal=True, key=f"score-{rid}",
            index=None if current is None else list(SCORES).index(current),
        )
        note = st.text_input("Note (optional)", key=f"note-{rid}",
                             placeholder="e.g. should use the current policy view")
        if st.form_submit_button("Save score" if current is None else "Update score", icon=":material/rate_review:"):
            if choice is None:
                st.warning("Choose a score first.")
            else:
                save_score(result, choice, note or "", lane=lane, blind=blind, path=services.scores_path())
                st.session_state.scores[rid] = choice
                st.rerun()


def show(result: AgentResult | LaneError, key: str, *, blind: bool = False, hide_details: bool = False) -> None:
    if isinstance(result, LaneError):
        st.error(f"The model provider returned an error.\n\n{result.message}")
        return
    kind, heading = HEADINGS[result.outcome]
    getattr(st, kind)(heading)
    if result.explanation:
        st.markdown(result.explanation)
    if result.assumptions:
        st.markdown("**Assumptions**\n" + "\n".join(f"- {a}" for a in result.assumptions))

    if result.change:
        change = result.change
        st.warning(
            f"Not run. This change would modify **{change.target_table}**. Run it yourself: as written it rolls "
            "back, so check the row count, then swap ROLLBACK for COMMIT to keep it.",
            icon=":material/block:",
        )
        if change.preview_count is None:
            st.metric("Rows affected", "Not checked",
                      help="Database checks were off, so the preview wasn't run. It's the first statement below.")
        else:
            st.metric("Rows affected (preview)", f"{change.preview_count:,}")
        st.code(change.script, language="sql")
        st.download_button("Download .sql", change.script, file_name=f"change-{result.request_id}.sql",
                           mime="text/plain", icon=":material/download:", key=f"dl-{key}-{result.request_id}")
    elif result.sql:
        st.code(result.sql, language="sql")
        if result.run is not None and result.run.ok:
            run = result.run
            st.dataframe(pd.DataFrame(run.rows, columns=run.columns), hide_index=True)
            note = f"First {len(run.rows)} rows; there are more. " if run.truncated else f"{len(run.rows)} rows. "
            st.caption(f"{note}Test-run as the read-only role in {run.elapsed_s:.2f}s.")
        elif result.outcome == "answered":
            st.info("Not test-run: database checks are off.", icon=":material/info:")

    if result.problems:
        st.markdown("**Problem**")
        st.code("\n".join(result.problems), language=None)

    score_form(result, key, blind)
    if hide_details:
        return

    with st.expander("Run details"):
        usage = result.total_usage()
        cost = f"${result.total_cost:.5f}" if result.total_cost is not None else "unknown"
        cols = st.columns(2)
        cols[0].metric("Cost", cost)
        cols[1].metric("Model time", f"{result.total_latency_s:.1f}s" if result.total_latency_s else "–")
        cols = st.columns(2)
        cols[0].metric("Attempts", len(result.attempts))
        cols[1].metric("Cached input tokens", f"{usage['cache_read_tokens']:,}")
        st.caption(f"Request {result.request_id} (logged to logs/)")
        st.dataframe(
            pd.DataFrame([{
                "Attempt": a.number,
                "Outcome": a.outcome,
                "Problem fed back": (a.problem or "").replace("\n", " "),
                "Cost (USD)": a.call.cost["total_cost"] if a.call.cost else None,
                "Seconds": a.call.latency_s,
                "Input": a.call.usage.input_tokens,
                "Cached": a.call.usage.cache_read_tokens,
                "Output": a.call.usage.output_tokens,
            } for a in result.attempts]),
            hide_index=True,
        )


def comparison_table(results: dict[str, AgentResult | LaneError]) -> pd.DataFrame:
    rows = []
    for letter, r in results.items():
        s = r.settings
        row = {"Model": f"{letter} · {s.model}", "Settings": settings_line(s)}
        if isinstance(r, LaneError):
            row.update({"Outcome": "provider error"})
        else:
            usage = r.total_usage()
            row.update({
                "Outcome": HEADINGS[r.outcome][1],
                "Kind": r.kind or "–",
                "Rows / preview": (len(r.run.rows) if r.run is not None and r.run.ok
                                   else r.change.preview_count if r.change else None),
                "Cost (USD)": r.total_cost,
                "Model time (s)": r.total_latency_s,
                "Attempts": len(r.attempts),
                "Input tokens": usage["input_tokens"] + usage["cache_read_tokens"] + usage["cache_write_tokens"],
                "Output tokens": usage["output_tokens"],
            })
        rows.append(row)
    return pd.DataFrame(rows)


history = st.session_state.history
if history:
    entry = history[0]
    latest = entry["lanes"]
    blind_entry = entry.get("blind", False)
    order = entry.get("order", list(latest))
    all_scored = all(isinstance(r, LaneError) or r.request_id in st.session_state.scores for r in latest.values())
    hidden = blind_entry and not all_scored
    if len(latest) == 1:
        show(latest["A"], "A")
    else:
        if hidden:
            st.info("Blind scoring: the answers are in a random order, and model names, costs and the comparison "
                    "stay hidden until you've scored every answer.", icon=":material/visibility_off:")
        cols = st.columns(len(latest), gap="medium")
        for col, (position, letter) in zip(cols, enumerate(order, start=1)):
            r = latest[letter]
            with col:
                if hidden:
                    st.subheader(f"Answer {position}")
                else:
                    prefix = f"Answer {position} · " if blind_entry else ""
                    st.subheader(f"{prefix}{letter} · {r.settings.model}")
                    st.caption(settings_line(r.settings))
                show(r, letter, blind=blind_entry, hide_details=hidden)
    if len(latest) > 1 and not hidden:
        st.subheader("Side by side")
        st.dataframe(comparison_table(latest), hide_index=True,
                     column_config={"Cost (USD)": st.column_config.NumberColumn(format="$%.5f"),
                                    "Model time (s)": st.column_config.NumberColumn(format="%.1f")})
        pairs = services.agreement(latest)
        if pairs:
            text = "; ".join(f"{a} and {b}: {verdict}" for a, b, verdict in pairs)
            truncated = any(getattr(getattr(r, "run", None), "truncated", False) for r in latest.values())
            st.info(
                f"**Do the reports agree?** {text}. Compared on the test-run rows (columns matched by content, "
                "numbers to 2 decimal places, row order ignored)."
                + (" Some results were cut off at the row limit, so only the rows shown were compared."
                   if truncated else ""),
                icon=":material/compare_arrows:",
            )
        st.caption("Token counts aren't comparable between providers (different tokenisers); compare cost.")

    if len(history) > 1:
        with st.expander(f"Earlier requests this session ({len(history) - 1})"):
            st.dataframe(
                pd.DataFrame([{
                    "Request": h["request"],
                    "Models": ", ".join(f"{k} · {r.settings.model}" for k, r in h["lanes"].items()),
                    "Outcomes": ", ".join(f"{k}: {r.outcome}" for k, r in h["lanes"].items()),
                    "Your scores": ", ".join(
                        f"{k}: {SCORES[st.session_state.scores[r.request_id]]}" for k, r in h["lanes"].items()
                        if not isinstance(r, LaneError) and r.request_id in st.session_state.scores) or "–",
                    "Cost (USD)": sum(getattr(r, "total_cost", None) or 0.0 for r in h["lanes"].values()),
                } for h in history[1:]]),
                hide_index=True,
            )

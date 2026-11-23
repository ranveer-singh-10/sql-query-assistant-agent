import pandas as pd
import psycopg
import streamlit as st

from agent.assistant import AgentResult, AgentSettings
from agent.grounding import GROUNDING_LEVELS
from app import services
from db.connection import MissingSetting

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

st.session_state.setdefault("spent", 0.0)
st.session_state.setdefault("history", [])


def use_example():
    if st.session_state.example:
        st.session_state.request = st.session_state.example


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

options = services.model_options()
labels = [f"{model} ({PROVIDER_NAMES.get(p, p)})" for p, model in options]
default = next(i for i, (_, m) in enumerate(options) if m == services.DEFAULT_MODEL)
keys = services.key_status()

with st.sidebar:
    st.header("Settings")
    choice = st.selectbox("Model", labels, index=default, key="model")
    provider, model = options[labels.index(choice)]
    levels = services.reasoning_options(provider, model)
    reasoning = st.selectbox(
        "Reasoning", levels, index=levels.index("off") if "off" in levels else 0, key="reasoning",
        help="Off, low or high on a scale shared by both providers. Some models can't turn reasoning off.",
    )
    grounding = st.selectbox(
        "Grounding", GROUNDING_LEVELS, index=GROUNDING_LEVELS.index("full"), key="grounding",
        help="How much the model is told: the schema only, plus table descriptions, or plus business "
             "definitions, join paths and examples.",
    )
    retries = st.number_input("Retries", min_value=0, max_value=3, value=2, key="retries",
                              help="How many times a problem is fed back to the model. 0 turns retries off.")
    cache = st.toggle("Prompt caching", value=True, key="cache",
                      help="Caches the system prompt on Anthropic. OpenAI caches repeated prompts automatically.")
    validate = st.toggle(
        "Check scripts against the database", value=True, key="validate",
        help="On: reports are test-run, changes are compiled and their preview count is run, and errors are fed "
             "back for a retry. Off: the script is generated and checked by the guardrails only; nothing touches "
             "the database.",
    )
    st.divider()
    budget = services.session_budget()
    spent = st.session_state.spent
    st.metric("Spent this session", f"${spent:.4f}",
              help="Total cost of model calls in this browser session, from config/pricing.yaml.")
    if budget is not None:
        st.progress(min(spent / budget, 1.0), text=f"Limit ${budget:.2f}")

settings = AgentSettings(provider=provider, model=model, grounding=grounding, reasoning=reasoning,
                         cache=cache, retries=int(retries), validate=validate)

# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

st.title("SQL Query Assistant")
st.caption(
    "Ask for a report or a bulk change in plain English. Reports are test-run and the first rows shown. "
    "Change scripts are never run: you get a preview and the change wrapped in a transaction that rolls back."
)
st.pills("Examples", EXAMPLES, key="example", on_change=use_example, label_visibility="collapsed")

with st.form("ask"):
    request = st.text_area("Request", key="request", height=90,
                           placeholder="e.g. Which suppliers have the most overdue purchase orders?")
    submitted = st.form_submit_button("Generate script", type="primary", icon=":material/play_arrow:")


def run_request(text: str) -> AgentResult | None:
    if not text.strip():
        st.warning("Type a request first.")
        return None
    if not keys.get(provider):
        st.error(f"There's no API key for {PROVIDER_NAMES.get(provider, provider)}. Add it to `.env`, "
                 "or choose a model from the other provider.")
        return None
    try:
        estimate = services.estimate_cost(settings)
        assistant = services.make_assistant(settings)
    except (psycopg.Error, MissingSetting) as exc:
        st.error(f"Can't reach the database, which the assistant needs for the schema. "
                 f"Start it with `docker compose up -d`.\n\n{exc}")
        return None
    if services.would_exceed(st.session_state.spent, estimate, budget):
        st.error(f"This request (about ${estimate:.4f}) would take this session past its ${budget:.2f} limit. "
                 "Raise `APP_SESSION_BUDGET_USD` in `.env` and restart the app to continue.")
        return None

    run = assistant.start(text)
    with st.status(f"Asking {model}…", expanded=True) as status:
        try:
            while not run.done:
                n = len(run.result.attempts) + 1
                st.write(f"Attempt {n}: asking {model}" + (" with the problem fed back" if n > 1 else ""))
                run.record(assistant.provider.complete(
                    model, assistant.system_prompt, run.user, reasoning=reasoning,
                    max_tokens=settings.max_tokens, cache=cache,
                ))
                last = run.result.attempts[-1]
                st.write(f"Attempt {n}: " + ("ok" if last.problem is None else last.problem.splitlines()[0]))
        except Exception as exc:  # the provider failed after the SDK's own retries
            status.update(label="The model provider returned an error", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            return None
        result = assistant.finish(run)
        failed = result.outcome in ("format_error", "unsafe", "run_error")
        status.update(label=HEADINGS[result.outcome][1], state="error" if failed else "complete", expanded=False)
    st.session_state.spent += result.total_cost or 0.0
    st.session_state.history.insert(0, result)
    return result


if submitted:
    if run_request(request):
        st.rerun()  # refresh the spend shown in the sidebar

# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


def show(result: AgentResult) -> None:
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
                           mime="text/plain", icon=":material/download:", key=f"dl-{result.request_id}")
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

    with st.expander("Run details"):
        s = result.settings
        usage = result.total_usage()
        cost = f"${result.total_cost:.5f}" if result.total_cost is not None else "unknown"
        cols = st.columns(4)
        cols[0].metric("Cost", cost)
        cols[1].metric("Model time", f"{result.total_latency_s:.1f}s" if result.total_latency_s else "–")
        cols[2].metric("Attempts", len(result.attempts))
        cols[3].metric("Cached input tokens", f"{usage['cache_read_tokens']:,}")
        st.caption(
            f"{s.model} · grounding {s.grounding} · reasoning {s.reasoning} · cache {'on' if s.cache else 'off'} · "
            f"database checks {'on' if s.validate else 'off'} · request {result.request_id} (logged to logs/)"
        )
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


history = st.session_state.history
if history:
    show(history[0])
    if len(history) > 1:
        with st.expander(f"Earlier requests this session ({len(history) - 1})"):
            st.dataframe(
                pd.DataFrame([{
                    "Request": r.request, "Outcome": r.outcome, "Model": r.settings.model,
                    "Cost (USD)": r.total_cost,
                } for r in history[1:]]),
                hide_index=True,
            )

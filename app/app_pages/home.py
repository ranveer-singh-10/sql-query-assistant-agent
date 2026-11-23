import streamlit as st

from app.services import database_status, key_status, session_budget

st.title("SQL Query Assistant")
st.caption(
    "Turns plain-English requests into checked PostgreSQL scripts for a synthetic inventory database, "
    "and measures accuracy against cost across Claude and OpenAI models."
)

status = database_status()
keys = key_status()

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Database")
    if status.ok:
        st.success("Connected to the inventory database.", icon=":material/check_circle:")
        cols = st.columns(3)
        for i, (label, value) in enumerate(status.counts.items()):
            cols[i % 3].metric(label.capitalize(), f"{value:,}")
        st.caption(f"Daily sales from {status.first_sale} to {status.last_sale}. All data is synthetic.")
        if not status.eval_db:
            st.info(
                "The evaluation database isn't set up, so evaluation runs can't be graded. "
                "Build it with `python db/seed.py --database inventory_eval`.",
                icon=":material/info:",
            )
    else:
        st.error(
            "Can't reach the database. Start it with `docker compose up -d`, then build it with "
            f"`python db/seed.py`.\n\n{status.error}",
            icon=":material/error:",
        )

with right:
    st.subheader("Model providers")
    for provider, configured in keys.items():
        name = {"anthropic": "Anthropic (Claude)", "openai": "OpenAI"}.get(provider, provider)
        if configured:
            st.markdown(f":material/check_circle: **{name}**: API key configured")
        else:
            st.markdown(f":material/cancel: **{name}**: no API key. Add it to `.env` to use these models.")
    budget = session_budget()
    spent = st.session_state.get("spent", 0.0)
    if budget is None:
        st.caption(f"Spent this session: ${spent:.4f}. No session spending limit is set.")
    else:
        st.caption(f"Spent this session: ${spent:.4f} of the ${budget:.2f} limit (`APP_SESSION_BUDGET_USD`).")

st.divider()
st.subheader("Where to start")
a, b = st.columns(2, gap="large")
with a:
    st.page_link("app_pages/assistant.py", label="SQL Query Assistant", icon=":material/chat:")
    st.caption(
        "Ask for a report or a bulk change. Reports are test-run and the first rows shown; change scripts are "
        "never run and come wrapped in a transaction that rolls back."
    )
with b:
    st.page_link("app_pages/results.py", label="Results", icon=":material/insights:")
    st.caption("Evaluation runs: which models and settings get the right answer, and what each correct answer costs.")

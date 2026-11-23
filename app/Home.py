"""Streamlit entry point:  streamlit run app/Home.py

Sets up navigation and runs the chosen page from app/app_pages/. (Pages live in app_pages/, not pages/:
the old pages/ folder triggers Streamlit's automatic page discovery, which conflicts with st.navigation.)
"""

import sys
from pathlib import Path

import streamlit as st

# Streamlit puts only this file's folder on the import path; the project root holds agent/, db/ and evals/
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="SQL Query Assistant", page_icon=":material/database:", layout="wide")

PAGES = Path(__file__).resolve().parent / "app_pages"
page = st.navigation(
    [
        st.Page(
            PAGES / "home.py",
            title="Home",
            icon=":material/home:",
            default=True,
            help="What the app does, whether the database and model providers are ready, and where to start.",
        ),
        st.Page(
            PAGES / "assistant.py",
            title="SQL Query Assistant",
            icon=":material/chat:",
            help=(
                "Ask for a report or a bulk change in plain English and get a checked PostgreSQL script. "
                "Change scripts are never run."
            ),
        ),
        st.Page(
            PAGES / "results.py",
            title="Results",
            icon=":material/insights:",
            help="Evaluation runs: accuracy against cost by model and setting, with every wrong answer.",
        ),
    ],
    position="top",
)
page.run()

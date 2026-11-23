"""The Streamlit app: service functions with pytest, pages with AppTest. No API calls."""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from app import services

ENTRY = "../app/Home.py"  # relative to this file


# ---------- Services (pure) ----------


@pytest.mark.parametrize(
    "env, expected",
    [({}, 0.50), ({"APP_SESSION_BUDGET_USD": "2"}, 2.0), ({"APP_SESSION_BUDGET_USD": "0"}, None),
     ({"APP_SESSION_BUDGET_USD": "lots"}, 0.50)],
)
def test_session_budget(env, expected):
    assert services.session_budget(env) == expected


def test_would_exceed():
    assert services.would_exceed(0.49, 0.02, 0.50)
    assert not services.would_exceed(0.10, 0.02, 0.50)
    assert not services.would_exceed(100, 1, None)


def test_model_options_and_reasoning():
    options = services.model_options()
    assert ("anthropic", "claude-sonnet-5-5") in options and ("openai", "gpt-6-luna") in options
    assert options[0][0] == "anthropic"
    assert services.reasoning_options("anthropic", "claude-opus-5-5") == ["low", "high"]  # thinking always on
    assert services.reasoning_options("anthropic", "claude-haiku-4-5") == ["off"]
    assert services.reasoning_options("openai", "gpt-6-luna") == ["off", "low", "high"]


def test_key_status_never_returns_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    status = services.key_status()
    assert status["openai"] is True
    assert "sk-secret" not in repr(status)


# ---------- Pages ----------


def test_home_page_renders():
    at = AppTest.from_file(ENTRY, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "SQL Query Assistant"
    text = " ".join(m.value for m in at.markdown)
    assert "API key" in text


def test_home_shows_database_counts_when_running():
    status = services.database_status()
    if not status.ok:
        pytest.skip("database not running")
    at = AppTest.from_file(ENTRY, default_timeout=30).run()
    labels = [m.label for m in at.metric]
    assert "Items" in labels and "Daily sales rows" in labels


@pytest.mark.parametrize("page", ["app_pages/assistant.py", "app_pages/results.py"])
def test_other_pages_open(page):
    at = AppTest.from_file(ENTRY, default_timeout=30).run()
    at.switch_page(page).run()
    assert not at.exception

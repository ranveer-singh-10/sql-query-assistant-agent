"""The SQL Query Assistant page with AppTest: a scripted fake provider and stubbed database calls."""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

import agent.assistant as assistant_module
from agent.providers import ProviderResult, Usage
from agent.runner import RunResult
from app import services

ENTRY = "../app/Home.py"
PAGE = "app_pages/assistant.py"

REPORT = ("<action>answer</action><sql>SELECT code FROM locations</sql>"
          "<explanation>Lists location codes.</explanation><assumptions>- All locations.</assumptions>")
BAD = "<action>answer</action><sql>SELECT cod FROM locations</sql>"
CHANGE = ("<action>answer</action><sql>UPDATE stock_levels SET on_hand_qty = 120 WHERE item_id = 1</sql>"
          "<preview_sql>SELECT count(*) FROM stock_levels WHERE item_id = 1</preview_sql>"
          "<explanation>Sets item 1 to 120.</explanation>")


class FakeProvider:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def complete(self, model, system, user, *, reasoning, max_tokens, cache):
        self.calls += 1
        return ProviderResult(
            provider="anthropic", model=model, text=self.replies.pop(0), stop_reason="end_turn",
            usage=Usage(input_tokens=20, output_tokens=30, cache_read_tokens=5000), cost={"total_cost": 0.002},
            latency_s=0.8, response_id="r", reasoning=reasoning, reasoning_native={}, cache=cache,
        )


@pytest.fixture
def fake(monkeypatch):
    """Patch everything that would reach a model or the database."""
    state = {"provider": None, "db_calls": [], "compiled": []}

    def use(*replies):
        state["provider"] = FakeProvider(replies)
        return state

    monkeypatch.setattr(services, "model_provider", lambda name: state["provider"])
    monkeypatch.setattr(services, "key_status", lambda: {"anthropic": True, "openai": True})
    monkeypatch.setattr(services, "system_prompt", lambda grounding: "SYSTEM")
    monkeypatch.setattr(services, "data_tables", lambda: ["locations", "stock_levels", "items"])
    monkeypatch.setattr(services, "estimate_cost", lambda settings: 0.002)
    monkeypatch.setattr(services, "reader_connection", lambda: None)
    monkeypatch.setattr(services, "session_budget", lambda: 0.50)

    def run_report(sql, *, limit, conn):
        state["db_calls"].append(sql)
        if "cod " in sql:
            return RunResult(ok=False, error='column "cod" does not exist', sqlstate="42703")
        return RunResult(ok=True, columns=["code"], rows=[("MID",), ("NTH",), ("STH",)], elapsed_s=0.01)

    def run_count(sql, *, conn):
        state["db_calls"].append(sql)
        return 3, RunResult(ok=True, columns=["count"], rows=[(3,)])

    def check_compiles(sql, *, conn):
        state["compiled"].append(sql)  # PREPARE only: parsed, never executed
        return RunResult(ok=True)

    monkeypatch.setattr(assistant_module, "run_report", run_report)
    monkeypatch.setattr(assistant_module, "run_count", run_count)
    monkeypatch.setattr(assistant_module, "check_compiles", check_compiles)
    monkeypatch.setattr(assistant_module.call_log, "log_result", lambda result, log_dir: None)
    return use


def open_page():
    at = AppTest.from_file(ENTRY, default_timeout=30).run()
    at.switch_page(PAGE).run()
    assert not at.exception
    return at


def ask(at, text, validate=True):
    if not validate:
        at.toggle(key="validate").set_value(False).run()
    at.text_area(key="request").input(text)
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at


def all_text(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.code] + [e.value for e in at.error]
    parts += [s.value for s in at.success] + [w.value for w in at.warning] + [i.value for i in at.info]
    return "\n".join(str(p) for p in parts)


def test_report_with_a_retry_shows_rows_and_spend(fake):
    state = fake(BAD, REPORT)
    at = ask(open_page(), "List location codes")
    assert state["provider"].calls == 2
    assert at.success[0].value == "Answered"
    text = all_text(at)
    assert "SELECT code FROM locations" in text and "Lists location codes." in text and "All locations." in text
    assert any(df.value.shape == (3, 1) for df in at.dataframe)  # the test-run rows
    assert at.session_state.spent == pytest.approx(0.004)  # both attempts counted


def test_change_is_shown_wrapped_and_not_run(fake):
    state = fake(CHANGE)
    at = ask(open_page(), "Set item 1 to 120")
    text = all_text(at)
    assert "Not run." in text and "ROLLBACK;" in text and "-- COMMIT;" in text
    change_sql = "UPDATE stock_levels SET on_hand_qty = 120 WHERE item_id = 1"
    assert change_sql in state["compiled"] and change_sql not in state["db_calls"]  # compiled, never run
    assert any(m.label == "Rows affected (preview)" and m.value == "3" for m in at.metric)


def test_database_checks_off(fake):
    state = fake(BAD)
    at = ask(open_page(), "List location codes", validate=False)
    assert state["provider"].calls == 1  # no test-run, so nothing to feed back
    assert state["db_calls"] == [] and state["compiled"] == []
    assert "Not test-run: database checks are off." in all_text(at)


def test_change_with_checks_off_shows_unchecked_preview(fake):
    fake(CHANGE)
    at = ask(open_page(), "Set item 1 to 120", validate=False)
    assert any(m.label == "Rows affected" and m.value == "Not checked" for m in at.metric)
    assert "run this first" in all_text(at)


def test_spend_limit_blocks_before_calling(fake, monkeypatch):
    state = fake(REPORT)
    monkeypatch.setattr(services, "session_budget", lambda: 0.001)
    at = ask(open_page(), "List location codes")
    assert state["provider"].calls == 0
    assert "past its $0.00 limit" in at.error[0].value or "limit" in at.error[0].value


def test_missing_api_key(fake, monkeypatch):
    state = fake(REPORT)
    monkeypatch.setattr(services, "key_status", lambda: {"anthropic": False, "openai": True})
    at = ask(open_page(), "List location codes")
    assert state["provider"].calls == 0
    assert "no API key for Anthropic" in at.error[0].value


def test_empty_request(fake):
    state = fake(REPORT)
    at = ask(open_page(), "   ")
    assert state["provider"].calls == 0 and "Type a request first." in at.warning[0].value


def test_reasoning_options_follow_the_model(fake):
    at = open_page()
    at.selectbox(key="model").select("claude-opus-5-5 (Anthropic)").run()
    assert at.selectbox(key="reasoning").options == ["low", "high"]

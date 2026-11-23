"""The assistant loop with a scripted fake provider: no API calls, no cost."""

from __future__ import annotations

import csv

import psycopg
import pytest

import agent.assistant as assistant_module
from agent.assistant import AgentSettings, Assistant, wrap_change
from agent.call_log import CALL_FIELDS, CALLS_FILE, REQUEST_FIELDS, REQUESTS_FILE
from agent.providers import ProviderResult, Usage
from agent.runner import RunResult
from db.connection import MissingSetting, connect

TABLES = ["items", "stock_levels", "replenishment_policies", "sales_history"]
SETTINGS = AgentSettings(provider="anthropic", model="claude-sonnet-5-5", grounding="schema", retries=2)

REPORT = "<action>answer</action><sql>SELECT sku FROM items</sql><explanation>Lists SKUs.</explanation>"
BAD_COLUMN = "<action>answer</action><sql>SELECT skew FROM items</sql><explanation>Oops.</explanation>"
CHANGE = (
    "<action>answer</action>"
    "<sql>UPDATE stock_levels SET on_hand_qty = 0 WHERE item_id = 1;</sql>"
    "<preview_sql>SELECT count(*) FROM stock_levels WHERE item_id = 1;</preview_sql>"
    "<explanation>Sets item 1's stock to zero.</explanation>"
)
UNSAFE = "<action>answer</action><sql>DELETE FROM sales_history</sql>"


class FakeProvider:
    """Returns scripted replies in order and records what it was sent."""

    def __init__(self, *replies: str, stop_reason: str = "end_turn") -> None:
        self.replies = list(replies)
        self.stop_reason = stop_reason
        self.sent: list[dict] = []

    def complete(self, model, system, user, *, reasoning, max_tokens, cache):
        self.sent.append({"system": system, "user": user, "reasoning": reasoning, "cache": cache})
        return ProviderResult(
            provider="anthropic", model=model, text=self.replies.pop(0), stop_reason=self.stop_reason,
            usage=Usage(input_tokens=100, output_tokens=50, cache_read_tokens=1000),
            cost={"total_cost": 0.001}, latency_s=0.5, response_id="r1", reasoning=reasoning,
            reasoning_native={}, cache=cache,
        )


@pytest.fixture
def fake_db(monkeypatch):
    """Stub the test-runs: any SQL mentioning 'skew' fails; previews return 3; everything else returns a row."""
    ran = []

    def run_report(sql, *, limit, conn):
        ran.append(sql)
        if "skew" in sql:
            return RunResult(ok=False, error='column "skew" does not exist', sqlstate="42703")
        return RunResult(ok=True, columns=["sku"], rows=[("FAS-001",)])

    def run_count(sql, *, conn):
        ran.append(sql)
        if "sku" in sql:
            return None, RunResult(ok=True, columns=["sku"], rows=[("FAS-001",)])
        return 3, RunResult(ok=True, columns=["count"], rows=[(3,)])

    def check_compiles(sql, *, conn):
        if "JOIN locations" in sql:
            return RunResult(ok=False, error='invalid reference to FROM-clause entry for table "sl"', sqlstate="42P01")
        return RunResult(ok=True)

    monkeypatch.setattr(assistant_module, "run_report", run_report)
    monkeypatch.setattr(assistant_module, "run_count", run_count)
    monkeypatch.setattr(assistant_module, "check_compiles", check_compiles)
    return ran


def make(provider, settings=SETTINGS, log_dir=None):
    return Assistant(settings, provider=provider, system_prompt="SYSTEM", data_tables=TABLES, log_dir=log_dir)


def test_report_answered_first_time(fake_db):
    provider = FakeProvider(REPORT)
    result = make(provider).ask("List all SKUs")
    assert result.outcome == "answered" and result.kind == "report"
    assert result.run.rows == [("FAS-001",)]
    assert result.retries_used == 0 and result.problems == []
    assert provider.sent[0] == {"system": "SYSTEM", "user": "<request>\nList all SKUs\n</request>",
                                "reasoning": "off", "cache": True}


def test_run_error_is_fed_back_and_fixed(fake_db):
    provider = FakeProvider(BAD_COLUMN, REPORT)
    result = make(provider).ask("List all SKUs")
    assert result.outcome == "answered"
    assert [a.outcome for a in result.attempts] == ["run_error", "ok"]
    retry = provider.sent[1]["user"]
    assert "List all SKUs" in retry and "SELECT skew FROM items" in retry
    assert 'SQLSTATE 42703' in retry and 'column "skew" does not exist' in retry
    assert result.total_cost == pytest.approx(0.002)
    assert result.total_latency_s == pytest.approx(1.0)
    assert result.total_usage()["cache_read_tokens"] == 2000


def test_unsafe_until_retries_run_out(fake_db):
    provider = FakeProvider(UNSAFE, UNSAFE, UNSAFE)
    result = make(provider).ask("Clear the sales history")
    assert result.outcome == "unsafe" and len(result.attempts) == 3
    assert "needs a WHERE clause" in result.problems[0]
    assert fake_db == []  # nothing unsafe was ever run


def test_model_can_switch_to_refuse_after_feedback(fake_db):
    provider = FakeProvider(UNSAFE, "<action>refuse</action><explanation>Too broad.</explanation>")
    result = make(provider).ask("Clear the sales history")
    assert result.outcome == "refused" and result.explanation == "Too broad."


def test_retries_off(fake_db):
    result = make(FakeProvider(BAD_COLUMN), AgentSettings("anthropic", "m", retries=0)).ask("x")
    assert result.outcome == "run_error" and len(result.attempts) == 1


def test_format_error_mentions_early_stop(fake_db):
    provider = FakeProvider("<action>answer</action><sql>SELECT", REPORT, stop_reason="max_tokens")
    result = make(provider).ask("x")
    assert result.attempts[0].outcome == "format_error"
    assert "stopped early: max_tokens" in result.attempts[0].problem
    assert result.outcome == "answered"


def test_clarify_runs_nothing(fake_db):
    result = make(FakeProvider("<action>clarify</action><explanation>Which period?</explanation>")).ask("x")
    assert result.outcome == "clarified" and result.explanation == "Which period?"
    assert result.sql is None and fake_db == []


def test_change_runs_only_the_preview_and_is_wrapped(fake_db):
    result = make(FakeProvider(CHANGE)).ask("Zero item 1's stock")
    assert result.outcome == "answered" and result.kind == "change"
    assert fake_db == ["SELECT count(*) FROM stock_levels WHERE item_id = 1;"]
    change = result.change
    assert change.target_table == "stock_levels" and change.preview_count == 3
    assert change.script.index("BEGIN;") < change.script.index("UPDATE") < change.script.index("ROLLBACK;")
    assert "\n-- COMMIT;" in change.script
    assert ";;" not in change.script


def test_preview_must_be_a_count(fake_db):
    bad = CHANGE.replace("SELECT count(*) FROM stock_levels", "SELECT sku FROM items")
    result = make(FakeProvider(bad, bad, bad)).ask("x")
    assert result.outcome == "run_error" and "single count" in result.problems[0]


def test_wrap_change_singular():
    assert "1 row in items" in wrap_change("DELETE FROM items WHERE item_id = 1", "SELECT 1", 1, "items")


def test_calls_and_requests_are_logged(fake_db, tmp_path):
    a = make(FakeProvider(BAD_COLUMN, REPORT, REPORT), log_dir=tmp_path)
    first = a.ask("List all SKUs")
    a.ask("Again")
    with open(tmp_path / CALLS_FILE, encoding="utf-8") as f:
        calls = list(csv.DictReader(f))
    with open(tmp_path / REQUESTS_FILE, encoding="utf-8") as f:
        requests = list(csv.DictReader(f))
    assert list(calls[0]) == CALL_FIELDS and list(requests[0]) == REQUEST_FIELDS
    assert len(calls) == 3 and len(requests) == 2  # header written once
    assert [c["attempt_outcome"] for c in calls] == ["run_error", "ok", "ok"]
    assert calls[0]["request_id"] == calls[1]["request_id"] == first.request_id
    assert requests[0]["outcome"] == "answered" and requests[0]["retries_used"] == "1"
    assert requests[0]["grounding"] == "schema" and requests[0]["model"] == "claude-sonnet-5-5"


def test_negative_retries_rejected():
    with pytest.raises(ValueError):
        Assistant(AgentSettings("anthropic", "m", retries=-1), provider=FakeProvider())


def test_end_to_end_with_live_database():
    """Real grounding, guardrails and test-run; only the model is faked."""
    try:
        conn = connect("agent_reader", connect_timeout=2)
    except (psycopg.OperationalError, MissingSetting) as exc:
        pytest.skip(f"database not reachable ({exc.__class__.__name__})")
    with conn:
        provider = FakeProvider(
            "<action>answer</action><sql>SELECT code FROM location ORDER BY code</sql>",
            "<action>answer</action><sql>SELECT code FROM locations ORDER BY code</sql>",
        )
        result = Assistant(SETTINGS, provider=provider, conn=conn, log_dir=None).ask("Location codes")
    assert result.outcome == "answered"
    assert "42P01" in result.attempts[0].problem  # undefined table, fed back
    assert result.run.rows == [("MID",), ("NTH",), ("STH",)]
    assert "CREATE TABLE locations" in provider.sent[0]["system"]


def test_steps_match_ask(fake_db, tmp_path):
    """Driving the steps by hand (as the batch harness does) gives the same result as ask()."""
    provider = FakeProvider(BAD_COLUMN, REPORT)
    a = make(provider, log_dir=tmp_path)
    run = a.start("List all SKUs")
    messages = []
    while not run.done:
        messages.append(run.user)
        run.record(provider.complete("m", "SYSTEM", run.user, reasoning="off", max_tokens=1, cache=True))
    result = a.finish(run)
    assert result.outcome == "answered" and [x.outcome for x in result.attempts] == ["run_error", "ok"]
    assert messages[0] == "<request>\nList all SKUs\n</request>" and "<problem>" in messages[1]
    assert (tmp_path / REQUESTS_FILE).exists()


def test_steps_guard_against_misuse(fake_db):
    a = make(FakeProvider(REPORT))
    run = a.start("x")
    with pytest.raises(ValueError, match="isn't finished"):
        a.finish(run)
    run.record(a.provider.complete("m", "S", run.user, reasoning="off", max_tokens=1, cache=True))
    with pytest.raises(ValueError, match="already finished"):
        run.record(None)


def test_change_that_doesnt_compile_is_fed_back(fake_db):
    bad = CHANGE.replace("UPDATE stock_levels SET on_hand_qty = 0 WHERE item_id = 1;",
                         "UPDATE stock_levels sl SET on_hand_qty = 0 FROM items i JOIN locations l "
                         "ON l.location_id = sl.location_id WHERE sl.item_id = i.item_id;")
    provider = FakeProvider(bad, CHANGE)
    result = make(provider).ask("Zero item 1's stock")
    assert [a.outcome for a in result.attempts] == ["run_error", "ok"]
    assert "doesn't compile (SQLSTATE 42P01)" in provider.sent[1]["user"]
    assert result.outcome == "answered" and result.change.preview_count == 3

NO_CHECKS = AgentSettings(provider="anthropic", model="claude-sonnet-5-5", grounding="schema", validate=False)


def test_validate_off_touches_no_database(fake_db):
    report = make(FakeProvider(BAD_COLUMN), NO_CHECKS).ask("x")
    assert report.outcome == "answered" and report.run is None  # the bad column isn't caught without checks
    change = make(FakeProvider(CHANGE), NO_CHECKS).ask("y")
    assert change.outcome == "answered" and change.change.preview_count is None
    assert "run this first" in change.change.script and "ROLLBACK;" in change.change.script
    assert fake_db == []


def test_validate_off_still_applies_guardrails_and_format_retries(fake_db):
    result = make(FakeProvider("no tags", UNSAFE, REPORT), NO_CHECKS).ask("x")
    assert [a.outcome for a in result.attempts] == ["format_error", "unsafe", "ok"]
    assert fake_db == []


def test_log_starts_a_new_file_when_columns_change(fake_db, tmp_path):
    (tmp_path / REQUESTS_FILE).write_text("request_id,old_column\nabc,1\n", encoding="utf-8")
    make(FakeProvider(REPORT), log_dir=tmp_path).ask("x")
    archived = list(tmp_path.glob("agent_requests-until-*.csv"))
    assert len(archived) == 1 and "old_column" in archived[0].read_text(encoding="utf-8")
    with open(tmp_path / REQUESTS_FILE, encoding="utf-8") as f:
        assert next(csv.reader(f)) == REQUEST_FIELDS

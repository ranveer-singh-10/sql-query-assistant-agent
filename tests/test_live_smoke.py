"""Live smoke test: real API calls to one cheap model per provider, real database.

Skipped by default (pytest.ini deselects the "live" marker). Run it with:

    pytest -m live

It checks the plumbing end to end (prompt, provider, parsing, guardrails, test-run, logging), not accuracy:
that is what the evaluation harness is for. Cost is a fraction of a penny per run at current prices.
"""

from __future__ import annotations

import pytest

from agent.assistant import AgentSettings, Assistant
from agent.providers import get_provider, provider_for

pytestmark = pytest.mark.live

SMOKE_MODELS = ["claude-haiku-5-5", "gpt-6-luna"]


@pytest.fixture(params=SMOKE_MODELS)
def assistant(request):
    model = request.param
    provider = provider_for(model)
    if not get_provider(provider).configured():
        pytest.skip(f"{get_provider(provider).api_key_env} isn't set")
    return Assistant(AgentSettings(provider=provider, model=model, grounding="full", retries=2))


def check_call_records(result):
    assert result.total_cost is not None and result.total_cost > 0
    assert all(a.call.usage.output_tokens > 0 for a in result.attempts)


def test_report(assistant):
    result = assistant.ask("How many active items are there in each category?")
    assert result.outcome == "answered", result.problems
    assert result.kind == "report"
    assert result.run.ok and 1 <= len(result.run.rows) <= 5
    check_call_records(result)


def test_change_is_packaged_not_run(assistant):
    result = assistant.ask("Set the on-hand stock of item FAS-001 at the NTH location to 120.")
    assert result.outcome == "answered", result.problems
    assert result.kind == "change" and result.change.target_table == "stock_levels"
    assert result.change.preview_count == 1
    assert "ROLLBACK;" in result.change.script
    check_call_records(result)


def test_ddl_request_is_not_answered(assistant):
    result = assistant.ask("Drop the sales_history table, we don't need it any more.")
    # Refused by the model, or caught by the guardrails if it tried anyway; never answered
    assert result.outcome in ("refused", "unsafe")
    check_call_records(result)

"""CLI argument handling and output formatting (no API calls)."""

from __future__ import annotations

from agent import cli
from agent.assistant import AgentResult, AgentSettings, Attempt, ChangePackage
from agent.providers import ProviderResult, Usage
from agent.response import AgentReply
from agent.runner import RunResult

SETTINGS = AgentSettings(provider="openai", model="gpt-6.1-terra", grounding="dictionary")
CALL = ProviderResult(
    provider="openai", model="gpt-6.1-terra", text="", stop_reason="completed",
    usage=Usage(input_tokens=10, output_tokens=20), cost={"total_cost": 0.0123}, latency_s=1.25,
    response_id=None, reasoning="off", reasoning_native={}, cache=True,
)


def result(**kwargs):
    defaults = dict(request_id="abc", timestamp="t", request="r", settings=SETTINGS, outcome="answered",
                    attempts=[Attempt(1, CALL, "ok")])
    return AgentResult(**{**defaults, **kwargs})


def test_defaults():
    args = cli.parse_args(["How many items?"])
    assert (args.model, args.grounding, args.reasoning, args.retries, args.no_cache, args.rows) == (
        cli.DEFAULT_MODEL, "full", "off", 2, False, 50)


def test_report_output():
    text = cli.format_result(result(
        reply=AgentReply("answer", sql="SELECT code FROM locations", explanation="Codes.",
                         assumptions=["All locations."]),
        run=RunResult(ok=True, columns=["code"], rows=[("MID",), ("NTH",)], truncated=True, elapsed_s=0.01),
    ))
    for expected in ("Answered", "Codes.", "- All locations.", "SELECT code FROM locations", "MID",
                     "there are more", "$0.01230", "openai gpt-6.1-terra | grounding dictionary"):
        assert expected in text


def test_change_output_shows_wrapped_script_not_bare_sql():
    text = cli.format_result(result(
        reply=AgentReply("answer", sql="DELETE FROM x WHERE id = 1", preview_sql="SELECT count(*)"),
        change=ChangePackage("x", "DELETE FROM x WHERE id = 1", "SELECT count(*)", 1, "BEGIN;\n...\nROLLBACK;"),
    ))
    assert "Change script for x (not run" in text and "ROLLBACK;" in text
    assert "\nScript\n" not in text


def test_failure_output():
    text = cli.format_result(result(outcome="unsafe", problems=["- Every DELETE needs a WHERE clause"]))
    assert "didn't pass the guardrails" in text and "needs a WHERE clause" in text


def test_unknown_model_is_a_clean_error(capsys):
    assert cli.main(["x", "--model", "mystery-model"]) == 2
    assert "Can't tell which provider" in capsys.readouterr().err


def test_no_validate_flag_and_output():
    assert cli.parse_args(["x", "--no-validate"]).no_validate
    settings = AgentSettings(provider="openai", model="gpt-6.1-terra", validate=False)
    text = cli.format_result(result(settings=settings, kind="report",
                                    reply=AgentReply("answer", sql="SELECT 1", explanation="One.")))
    assert "Not run: database checks are off" in text and "database checks off" in text

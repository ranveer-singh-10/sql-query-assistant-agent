"""Try the agent from the terminal.

    python -m agent.cli "Which items are below their reorder point?"
    python -m agent.cli "..." --model gpt-6.1-terra --grounding dictionary --reasoning low --retries 0

Every run makes real API calls (it costs money) and is logged to logs/.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from agent.assistant import DEFAULT_RETRIES, AgentResult, AgentSettings, Assistant
from agent.grounding import GROUNDING_LEVELS
from agent.providers import PROVIDERS, REASONING_LEVELS, UnsupportedSetting, provider_for
from agent.runner import DEFAULT_ROW_LIMIT

DEFAULT_MODEL = "claude-sonnet-5-5"

_HEADINGS = {
    "answered": "Answered",
    "clarified": "The agent needs more information",
    "refused": "Refused",
    "format_error": "Failed: the reply couldn't be read",
    "unsafe": "Failed: the script didn't pass the guardrails",
    "run_error": "Failed: the script didn't run",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m agent.cli", description="Ask the SQL Query Assistant Agent.")
    p.add_argument("request", help="the request in plain English")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"model id (default {DEFAULT_MODEL})")
    p.add_argument("--provider", choices=list(PROVIDERS), help="default: worked out from the model")
    p.add_argument("--grounding", choices=GROUNDING_LEVELS, default="full")
    p.add_argument("--reasoning", choices=REASONING_LEVELS, default="off")
    p.add_argument("--retries", type=int, default=DEFAULT_RETRIES, help="0 turns retries off")
    p.add_argument("--no-cache", action="store_true", help="turn prompt caching off (Anthropic only)")
    p.add_argument("--no-validate", action="store_true",
                   help="don't check scripts against the database (no test-run, compile check or preview count)")
    p.add_argument("--rows", type=int, default=DEFAULT_ROW_LIMIT, help="test-run row limit")
    return p.parse_args(argv)


def _section(title: str, body: str) -> str:
    return f"\n{title}\n{'-' * len(title)}\n{body.rstrip()}\n"


def format_result(result: AgentResult) -> str:
    out = [f"\n{_HEADINGS[result.outcome]}"]
    if result.explanation:
        out.append(_section("Explanation" if result.outcome == "answered" else "Message", result.explanation))
    if result.assumptions:
        out.append(_section("Assumptions", "\n".join(f"- {a}" for a in result.assumptions)))

    if result.change:
        out.append(_section(
            f"Change script for {result.change.target_table} (not run; rolls back as written)",
            result.change.script,
        ))
    elif result.sql:
        out.append(_section("Script", result.sql))
    if result.outcome == "answered" and result.kind == "report" and result.run is None:
        out.append(_section("Test-run", "Not run: database checks are off (--no-validate)."))

    if result.run and result.run.ok:
        run = result.run
        table = pd.DataFrame(run.rows, columns=run.columns).to_string(index=False) if run.rows else "(no rows)"
        more = f"\n(first {len(run.rows)} rows shown; there are more)" if run.truncated else ""
        out.append(_section(f"Test-run result ({run.elapsed_s:.2f}s)", table + more))

    if result.problems:
        out.append(_section("Problem", "\n".join(result.problems)))

    s = result.settings
    cost = f"${result.total_cost:.5f}" if result.total_cost is not None else "unknown (model not in pricing.yaml)"
    usage = result.total_usage()
    out.append(_section(
        "Run details",
        f"{s.provider} {s.model} | grounding {s.grounding} | reasoning {s.reasoning} | "
        f"cache {'on' if s.cache else 'off'} | database checks {'on' if s.validate else 'off'}\n"
        f"attempts {len(result.attempts)} (retries used {result.retries_used} of {s.retries}) | "
        f"model time {result.total_latency_s:.1f}s | cost {cost}\n"
        f"tokens: input {usage['input_tokens']}, output {usage['output_tokens']}, "
        f"cache read {usage['cache_read_tokens']}, cache write {usage['cache_write_tokens']}\n"
        f"request id {result.request_id} (logged to logs/)",
    ))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        provider = args.provider or provider_for(args.model)
        settings = AgentSettings(
            provider=provider,
            model=args.model,
            grounding=args.grounding,
            reasoning=args.reasoning,
            cache=not args.no_cache,
            retries=args.retries,
            validate=not args.no_validate,
            row_limit=args.rows,
        )
        result = Assistant(settings).ask(args.request)
    except (UnsupportedSetting, ValueError, RuntimeError) as exc:
        print(f"Can't run: {exc}", file=sys.stderr)
        return 2
    print(format_result(result))
    return 0 if result.outcome in ("answered", "clarified", "refused") else 1


if __name__ == "__main__":
    sys.exit(main())

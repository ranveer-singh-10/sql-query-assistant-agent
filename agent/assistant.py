"""The SQL Query Assistant Agent: plain-English request in, checked PostgreSQL script out.

For each request:
    1. Ask the model (system prompt = instructions + grounding; user message = the request).
    2. Parse the tagged reply. The model may answer, ask for clarification or refuse.
    3. Answers go through the guardrails (``agent.safety``).
    4. Reporting scripts are test-run as agent_reader. Change scripts are never run: they are compiled with
       PREPARE (parse analysis only) to catch errors, their preview SELECT is run to get the row count, and
       code (not the model) wraps the change in BEGIN … ROLLBACK.
       With ``validate`` off, step 4 touches no database: reports aren't test-run, changes aren't compiled and
       the preview isn't run (it is shown for the user to run). The guardrails and the wrapper still apply.
    5. If 2–4 fail, the problem is fed back to the model and it tries again, up to ``retries`` times.

Every model call is kept in ``AgentResult.attempts`` and logged, so retries count in the cost.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import psycopg

from agent import call_log
from agent.grounding import GroundingLevel, build_system_prompt
from agent.providers import Provider, ProviderResult, Reasoning, get_provider
from agent.providers.base import DEFAULT_MAX_TOKENS
from agent.response import AgentReply, ReplyFormatError, parse_reply
from agent.runner import (
    DEFAULT_ROW_LIMIT,
    RunResult,
    check_compiles,
    run_count,
    run_report,
    strip_trailing_semicolons,
)
from agent.safety import Kind, check_script
from agent.schema import load_schema, table_names

Outcome = Literal["answered", "clarified", "refused", "format_error", "unsafe", "run_error"]
AttemptOutcome = Literal["ok", "clarify", "refuse", "format_error", "unsafe", "run_error"]

DEFAULT_RETRIES = 2

_FINAL_OUTCOME: dict[str, Outcome] = {
    "ok": "answered",
    "clarify": "clarified",
    "refuse": "refused",
    "format_error": "format_error",
    "unsafe": "unsafe",
    "run_error": "run_error",
}


@dataclass(frozen=True)
class AgentSettings:
    """One cell of the experiment grid (plus the row limit, which is fixed in practice)."""

    provider: str
    model: str
    grounding: GroundingLevel = "full"
    reasoning: Reasoning = "off"
    cache: bool = True
    retries: int = DEFAULT_RETRIES  # 0 turns retries off
    # Check scripts against the database (test-run reports; compile changes and run their preview). Off is
    # generation plus guardrails only, as a deployment that never runs generated SQL would be.
    validate: bool = True
    row_limit: int = DEFAULT_ROW_LIMIT
    max_tokens: int = DEFAULT_MAX_TOKENS

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("max_tokens")
        return d


@dataclass(frozen=True)
class Attempt:
    number: int  # 1 for the first call, 2 for the first retry, ...
    call: ProviderResult
    outcome: AttemptOutcome
    problem: str | None = None  # what was fed back to the model, if anything


@dataclass(frozen=True)
class ChangePackage:
    """A bulk change as shown to the user. Never executed by the app."""

    target_table: str
    change_sql: str
    preview_sql: str
    preview_count: int | None  # None when scripts aren't checked against the database
    script: str  # preview + change wrapped in BEGIN … ROLLBACK, with COMMIT commented out


@dataclass
class AgentResult:
    request_id: str
    timestamp: str
    request: str
    settings: AgentSettings
    outcome: Outcome
    kind: Kind | None = None
    reply: AgentReply | None = None
    run: RunResult | None = None  # the test-run of a reporting script
    change: ChangePackage | None = None
    problems: list[str] = field(default_factory=list)  # from the last attempt, if it failed
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def sql(self) -> str | None:
        return self.reply.sql if self.reply else None

    @property
    def explanation(self) -> str:
        return self.reply.explanation if self.reply else ""

    @property
    def assumptions(self) -> list[str]:
        return self.reply.assumptions if self.reply else []

    @property
    def retries_used(self) -> int:
        return max(len(self.attempts) - 1, 0)

    @property
    def total_cost(self) -> float | None:
        """USD across all attempts; None if any call's model has no price."""
        costs = [a.call.cost for a in self.attempts]
        if not costs or any(c is None for c in costs):
            return None
        return sum(c["total_cost"] for c in costs)

    @property
    def total_latency_s(self) -> float | None:
        """Model time across all attempts (excludes the test-runs); None for batch calls."""
        latencies = [a.call.latency_s for a in self.attempts]
        return None if any(x is None for x in latencies) else sum(latencies)

    def total_usage(self) -> dict[str, int]:
        keys = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
        return {k: sum(getattr(a.call.usage, k) for a in self.attempts) for k in keys}


def wrap_change(change_sql: str, preview_sql: str, preview_count: int | None, target_table: str) -> str:
    """The change as a script the user can run themselves; as written it rolls back and changes nothing."""
    change = strip_trailing_semicolons(change_sql)
    preview = strip_trailing_semicolons(preview_sql)
    if preview_count is None:
        heading = f"-- Preview: run this first to see how many rows in {target_table} will be changed (not checked)"
    else:
        rows = "row" if preview_count == 1 else "rows"
        heading = f"-- Preview: {preview_count} {rows} in {target_table} will be changed (checked when generated)"
    return (
        f"{heading}\n"
        f"{preview};\n"
        "\n"
        "BEGIN;\n"
        "\n"
        f"{change};\n"
        "\n"
        "-- Check the row count above matches the preview. To keep the change, run COMMIT instead of ROLLBACK.\n"
        "ROLLBACK;\n"
        "-- COMMIT;\n"
    )


def request_message(request: str) -> str:
    return f"<request>\n{request.strip()}\n</request>"


def retry_message(request: str, previous_reply: str, problem: str) -> str:
    """The user message for a retry: the request, the previous reply and what was wrong with it.

    Sent as one message (not a conversation) so both providers get exactly the same text.
    """
    return (
        f"{request_message(request)}\n\n"
        f"Your previous reply was:\n<previous_reply>\n{previous_reply.strip()}\n</previous_reply>\n\n"
        f"It had this problem:\n<problem>\n{problem.strip()}\n</problem>\n\n"
        "Reply again in the same format, fixing the problem. If the request can't be met safely, refuse."
    )


class Assistant:
    def __init__(
        self,
        settings: AgentSettings,
        *,
        provider: Provider | None = None,
        system_prompt: str | None = None,
        data_tables: list[str] | None = None,
        conn: psycopg.Connection | None = None,
        log_dir: Path | None = call_log.LOG_DIR,
    ) -> None:
        """Arguments left as None are built from settings and the live database.

        ``conn`` is an agent_reader connection to reuse for test-runs. ``log_dir=None`` turns logging off
        (tests only: every real call should be logged).
        """
        self.settings = settings
        if settings.retries < 0:
            raise ValueError("retries can't be negative")
        self.provider = provider or get_provider(settings.provider)
        self._system_prompt = system_prompt
        self._data_tables = data_tables
        self.conn = conn
        self.log_dir = log_dir

    @property
    def system_prompt(self) -> str:
        if self._system_prompt is None:
            self._system_prompt = build_system_prompt(self.settings.grounding)
        return self._system_prompt

    @property
    def data_tables(self) -> list[str]:
        if self._data_tables is None:
            self._data_tables = table_names(load_schema())
        return self._data_tables

    def ask(self, request: str) -> AgentResult:
        """Answer one request in real time: call the model until done, then log."""
        run = self.start(request)
        while not run.done:
            run.record(
                self.provider.complete(
                    self.settings.model,
                    self.system_prompt,
                    run.user,
                    reasoning=self.settings.reasoning,
                    max_tokens=self.settings.max_tokens,
                    cache=self.settings.cache,
                )
            )
        return self.finish(run)

    # The steps of ask(), for callers that make the model calls themselves (the batch harness sends every
    # pending run's next message in one batch, then records the replies).

    def start(self, request: str) -> RequestRun:
        return RequestRun(self, request)

    def finish(self, run: RequestRun) -> AgentResult:
        if not run.done:
            raise ValueError("the request isn't finished yet")
        if self.log_dir is not None:
            call_log.log_result(run.result, self.log_dir)
        return run.result

    def _handle(self, call: ProviderResult, result: AgentResult) -> tuple[AttemptOutcome, str | None]:
        """Check one reply and update ``result``. Returns the attempt outcome and the problem, if any."""
        result.kind, result.run, result.change = None, None, None
        try:
            reply = parse_reply(call.text)
        except ReplyFormatError as exc:
            result.reply = None
            note = f" (the reply stopped early: {call.stop_reason})" if call.stop_reason not in (
                "end_turn", "completed", "stop_sequence") else ""
            return "format_error", f"The reply couldn't be read{note}: {exc}"
        result.reply = reply

        if reply.action != "answer":
            return reply.action, None  # type: ignore[return-value]

        safety = check_script(reply.sql, self.data_tables, reply.preview_sql)
        result.kind = safety.kind
        if not safety.ok:
            return "unsafe", "\n".join(f"- {p}" for p in safety.problems)

        if safety.kind == "report":
            if not self.settings.validate:
                return "ok", None
            run = run_report(reply.sql, limit=self.settings.row_limit, conn=self.conn)
            result.run = run
            if not run.ok:
                return "run_error", f"The script failed when test-run (SQLSTATE {run.sqlstate}):\n{run.error}"
            return "ok", None

        # Change: never run. Check it compiles, run only the preview, then wrap it for the user
        if not self.settings.validate:
            result.change = ChangePackage(
                target_table=safety.target_table,
                change_sql=reply.sql,
                preview_sql=reply.preview_sql,
                preview_count=None,
                script=wrap_change(reply.sql, reply.preview_sql, None, safety.target_table),
            )
            return "ok", None
        compiled = check_compiles(reply.sql, conn=self.conn)
        if not compiled.ok:
            return "run_error", (
                f"The change script doesn't compile (SQLSTATE {compiled.sqlstate}):\n{compiled.error}"
            )
        count, preview_run = run_count(reply.preview_sql, conn=self.conn)
        if not preview_run.ok:
            return "run_error", (
                f"The preview SELECT failed when test-run (SQLSTATE {preview_run.sqlstate}):\n{preview_run.error}"
            )
        if count is None:
            return "run_error", "The preview must return a single row with a single count, e.g. SELECT count(*) …"
        result.change = ChangePackage(
            target_table=safety.target_table,
            change_sql=reply.sql,
            preview_sql=reply.preview_sql,
            preview_count=count,
            script=wrap_change(reply.sql, reply.preview_sql, count, safety.target_table),
        )
        return "ok", None


class RequestRun:
    """One request in progress: the next user message to send, and the attempts so far."""

    def __init__(self, assistant: Assistant, request: str) -> None:
        self.assistant = assistant
        self.result = AgentResult(
            request_id=uuid.uuid4().hex[:12],
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            request=request,
            settings=assistant.settings,
            outcome="format_error",
        )
        self.user = request_message(request)  # the next message to send while not done
        self.done = False

    def record(self, call: ProviderResult) -> None:
        """Check the model's reply to ``self.user``; then either finish or set up the retry message."""
        if self.done:
            raise ValueError("the request is already finished")
        result = self.result
        outcome, problem = self.assistant._handle(call, result)
        number = len(result.attempts) + 1
        result.attempts.append(Attempt(number, call, outcome, problem))
        result.outcome = _FINAL_OUTCOME[outcome]
        result.problems = [problem] if problem else []
        if problem is None or number > self.assistant.settings.retries:
            self.done = True
        else:
            self.user = retry_message(result.request, call.text, problem)

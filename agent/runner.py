"""Test-run a reporting script as ``agent_reader`` and return the first rows or the error.

Only scripts that passed ``agent.safety`` reach here, but this doesn't rely on that: ``agent_reader`` has SELECT
only, every session is read-only, and statements are cancelled after the role's 5 second timeout.

The script runs through a server-side cursor, so only ``limit + 1`` rows ever leave the database however big the
result is (the extra row tells us the result was cut off).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import psycopg
from sqlglot.dialects.postgres import Postgres
from sqlglot.tokens import TokenType

from db.connection import connect

DEFAULT_ROW_LIMIT = 50


@dataclass(frozen=True)
class RunResult:
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    truncated: bool = False  # more rows than the limit
    error: str | None = None  # the database's message, as fed back to the model on a retry
    sqlstate: str | None = None  # e.g. 42703 undefined column, 57014 cancelled by the timeout
    elapsed_s: float = 0.0


def strip_trailing_semicolons(sql: str) -> str:
    """The statement without trailing semicolons or comments, so it can go inside DECLARE … CURSOR FOR."""
    tokens = [t for t in Postgres().tokenize(sql) if t.token_type != TokenType.SEMICOLON]
    return sql[: tokens[-1].end + 1] if tokens else ""


def _error_text(exc: psycopg.Error) -> str:
    diag = exc.diag
    text = diag.message_primary or str(exc).strip()
    if diag.message_detail:
        text += f"\nDetail: {diag.message_detail}"
    if diag.message_hint:
        text += f"\nHint: {diag.message_hint}"
    return text


def run_report(sql: str, *, limit: int = DEFAULT_ROW_LIMIT, conn: psycopg.Connection | None = None) -> RunResult:
    """Run a SELECT as agent_reader in a read-only transaction that is always rolled back.

    Pass ``conn`` (an agent_reader connection) to reuse one; otherwise a connection is opened and closed here.
    """
    own_conn = conn is None
    if own_conn:
        conn = connect("agent_reader")
    start = time.perf_counter()
    try:
        conn.execute("SET TRANSACTION READ ONLY")  # first statement of the transaction psycopg opens
        with conn.cursor(name="agent_test_run") as cur:
            cur.execute(strip_trailing_semicolons(sql))
            rows = cur.fetchmany(limit + 1)
            columns = [d.name for d in cur.description or []]
        return RunResult(
            ok=True,
            columns=columns,
            rows=rows[:limit],
            truncated=len(rows) > limit,
            elapsed_s=time.perf_counter() - start,
        )
    except psycopg.Error as exc:
        return RunResult(
            ok=False, error=_error_text(exc), sqlstate=exc.sqlstate, elapsed_s=time.perf_counter() - start
        )
    finally:
        if not conn.closed:
            conn.rollback()
        if own_conn:
            conn.close()


def run_count(sql: str, *, conn: psycopg.Connection | None = None) -> tuple[int | None, RunResult]:
    """Run a preview ``SELECT count(*)`` and return the count, or None if it failed or isn't one number."""
    result = run_report(sql, limit=1, conn=conn)
    if result.ok and len(result.rows) == 1 and len(result.rows[0]) == 1 and isinstance(result.rows[0][0], int):
        return result.rows[0][0], result
    return None, result


def check_compiles(sql: str, *, conn: psycopg.Connection | None = None) -> RunResult:
    """Check a change script compiles without running it: PREPARE does PostgreSQL's full parse analysis (names,
    types, joins) but never executes or plans, so agent_reader can do it in a read-only transaction.

    Catches what the guardrails can't see (e.g. an unknown column, or an UPDATE … FROM whose JOIN refers to the
    target table). Doesn't catch errors that only happen when rows change, such as a constraint violation.
    """
    own_conn = conn is None
    if own_conn:
        conn = connect("agent_reader")
    start = time.perf_counter()
    try:
        conn.execute("SET TRANSACTION READ ONLY")  # first statement of the transaction psycopg opens
        conn.execute(f"PREPARE agent_change_check AS {strip_trailing_semicolons(sql)}")
        return RunResult(ok=True, elapsed_s=time.perf_counter() - start)
    except psycopg.Error as exc:
        return RunResult(
            ok=False, error=_error_text(exc), sqlstate=exc.sqlstate, elapsed_s=time.perf_counter() - start
        )
    finally:
        if not conn.closed:
            conn.rollback()
            # Prepared statements belong to the session and survive a rollback
            conn.execute("DEALLOCATE ALL")
            conn.commit()
        if own_conn:
            conn.close()

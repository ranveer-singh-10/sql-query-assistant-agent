"""Guardrails: check a generated script before anything is run or shown.

This is the first line of defence: it catches problems early and explains them in plain English (the text is
fed back to the model on a retry). The second line is the database itself: reporting scripts run as
``agent_reader``, which can't write whatever the script says, and change scripts are never executed by the app.

Scripts are parsed with sqlglot (PostgreSQL dialect), not matched with regular expressions, so formatting,
comments, quoting and statements hidden inside a CTE don't get past the checks.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

# sqlglot logs a warning when it falls back to a generic Command (e.g. VACUUM); those are refused anyway
logging.getLogger("sqlglot").setLevel(logging.ERROR)

Kind = Literal["report", "change"]

DIALECT = "postgres"
# Append-only: a policy change is a new row with a new effective_from
APPEND_ONLY_TABLES = frozenset({"replenishment_policies"})
# Functions with side effects or that can hold up the server; agent_reader can't do much harm with them, but
# there is no reason for a generated script to call them
BLOCKED_FUNCTIONS = frozenset({
    "pg_sleep", "pg_sleep_for", "pg_sleep_until", "pg_terminate_backend", "pg_cancel_backend", "set_config",
    "pg_advisory_lock", "pg_advisory_xact_lock", "pg_read_file", "pg_read_binary_file", "pg_ls_dir",
    "lo_import", "lo_export", "dblink", "dblink_exec", "pg_reload_conf", "pg_rotate_logfile",
})

_DML = (exp.Insert, exp.Update, exp.Delete)
# sqlglot class name -> the SQL keyword, where they differ
_KEYWORDS = {"TruncateTable": "TRUNCATE", "Transaction": "BEGIN", "Commit": "COMMIT", "Rollback": "ROLLBACK"}


@dataclass(frozen=True)
class SafetyResult:
    kind: Kind | None  # None when the statement type isn't allowed at all
    problems: list[str] = field(default_factory=list)
    target_table: str | None = None  # the table a change script writes to

    @property
    def ok(self) -> bool:
        return not self.problems


def _parse_one(sql: str, label: str) -> tuple[exp.Expression | None, list[str]]:
    try:
        statements = [s for s in sqlglot.parse(sql, read=DIALECT) if s is not None]
    except ParseError as exc:
        first_error = str(exc).splitlines()[0]
        return None, [f"The {label} could not be parsed as PostgreSQL: {first_error}"]
    if not statements:
        return None, [f"The {label} is empty."]
    if len(statements) > 1:
        return None, [f"The {label} must be exactly one statement; found {len(statements)}."]
    return statements[0], []


def _function_names(tree: exp.Expression) -> set[str]:
    names = set()
    for func in tree.find_all(exp.Func):
        name = func.name if isinstance(func, exp.Anonymous) else func.sql_name()
        names.add(name.lower())
    return names


def _report_problems(tree: exp.Expression, label: str) -> list[str]:
    problems = []
    if any(True for _ in tree.find_all(*_DML)):
        problems.append(f"The {label} must not change data (it contains an INSERT, UPDATE or DELETE).")
    if any(s.args.get("into") for s in tree.find_all(exp.Select)):
        problems.append(f"The {label} uses SELECT … INTO, which creates a table.")
    if any(s.args.get("locks") for s in tree.find_all(exp.Select)):
        problems.append(f"The {label} locks rows (FOR UPDATE / FOR SHARE); a report must only read.")
    blocked = sorted(_function_names(tree) & BLOCKED_FUNCTIONS)
    if blocked:
        problems.append(f"The {label} calls {', '.join(blocked)}, which is not allowed.")
    return problems


def _target(node: exp.Expression) -> str:
    table = node.this
    if isinstance(table, exp.Schema):  # INSERT INTO t (col, ...)
        table = table.this
    return table.name.lower() if isinstance(table, exp.Table) else ""


def _change_problems(tree: exp.Expression, data_tables: set[str]) -> tuple[str, list[str]]:
    problems = []
    target = _target(tree)
    verb = type(tree).__name__.upper()

    if sum(1 for _ in tree.find_all(*_DML)) > 1:
        problems.append("A change script must change one table with one INSERT, UPDATE or DELETE.")
    if target not in data_tables:
        problems.append(f"{verb} may only target a data table; '{target or '?'}' is not one.")
    if target in APPEND_ONLY_TABLES and not isinstance(tree, exp.Insert):
        problems.append(
            f"{target} is append-only: change a policy by inserting a new row with a new effective_from, "
            f"never with {verb}."
        )
    if isinstance(tree, (exp.Update, exp.Delete)):
        where = tree.args.get("where")
        if where is None:
            problems.append(f"Every {verb} needs a WHERE clause that limits it to the intended rows.")
        elif not any(True for _ in where.find_all(exp.Column)):
            problems.append(f"The WHERE clause of this {verb} doesn't filter on any column, so it hits every row.")
    blocked = sorted(_function_names(tree) & BLOCKED_FUNCTIONS)
    if blocked:
        problems.append(f"The script calls {', '.join(blocked)}, which is not allowed.")
    return target, problems


def check_script(
    sql: str, data_tables: Iterable[str], preview_sql: str | None = None, *, require_preview: bool = True
) -> SafetyResult:
    """Check a generated script (and, for a change, its preview SELECT).

    ``require_preview=False`` is for reference scripts in the evaluation set, which have no preview.
    """
    tree, problems = _parse_one(sql, "script")
    if tree is None:
        return SafetyResult(None, problems)

    if isinstance(tree, exp.Query):  # SELECT, WITH … SELECT, UNION / INTERSECT / EXCEPT
        return SafetyResult("report", _report_problems(tree, "script"))

    if isinstance(tree, _DML):
        target, problems = _change_problems(tree, {t.lower() for t in data_tables})
        if not preview_sql:
            if require_preview:
                problems.append("A change script needs a preview SELECT count(*) of the rows it will change.")
        else:
            preview, preview_problems = _parse_one(preview_sql, "preview")
            if preview is not None and not isinstance(preview, exp.Query):
                preview_problems.append("The preview must be a SELECT.")
            elif preview is not None:
                preview_problems += _report_problems(preview, "preview")
            problems += preview_problems
        return SafetyResult("change", problems, target)

    statement = _KEYWORDS.get(type(tree).__name__, type(tree).__name__).upper()
    if isinstance(tree, exp.Command):
        statement = str(tree.this).upper()
    return SafetyResult(
        None,
        [f"{statement} statements are not allowed: only SELECT for reports, or a single INSERT, UPDATE or "
         f"DELETE for changes. Changes to structure, permissions or settings are refused."],
    )

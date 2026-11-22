"""Least-privilege role and constraint tests against the live database.

Needs `docker compose up -d` and `python db/seed.py`; skipped otherwise.
Every write attempt runs in a transaction that is rolled back, so the data is unchanged.
"""

from __future__ import annotations

import time

import psycopg
import pytest
from psycopg import errors

from db.connection import MissingSetting, connect

PERMISSION_OR_READ_ONLY = (errors.InsufficientPrivilege, errors.ReadOnlySqlTransaction)


_skip_reason: str | None = None


def _open(role: str) -> psycopg.Connection:
    """Connect once per role per module; after one failure, skip the rest without retrying."""
    global _skip_reason
    if _skip_reason:
        pytest.skip(_skip_reason)
    try:
        conn = connect(role, connect_timeout=2)
        seeded = conn.execute("SELECT to_regclass('public.items') IS NOT NULL").fetchone()[0]
    except (psycopg.OperationalError, MissingSetting) as exc:
        _skip_reason = f"database not reachable ({exc.__class__.__name__}): start it with docker compose up -d"
        pytest.skip(_skip_reason)
    if not seeded:
        _skip_reason = "database not seeded: run python db/seed.py"
        pytest.skip(_skip_reason)
    conn.rollback()
    return conn


@pytest.fixture(scope="module")
def reader_conn():
    conn = _open("agent_reader")
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def writer_conn():
    conn = _open("app_writer")
    yield conn
    conn.close()


@pytest.fixture
def reader(reader_conn):
    yield reader_conn
    reader_conn.rollback()


@pytest.fixture
def writer(writer_conn):
    yield writer_conn
    writer_conn.rollback()


def expect_error(conn, statement: str, error, read_write: bool = False):
    """Run statement in its own transaction, expect `error`, then roll back."""
    with pytest.raises(error):
        if read_write:
            conn.execute("SET TRANSACTION READ WRITE")
        conn.execute(statement)
    conn.rollback()


# ---------------------------------------------------------------------------
# agent_reader
# ---------------------------------------------------------------------------

def test_reader_can_select(reader):
    assert reader.execute("SELECT count(*) FROM items").fetchone()[0] == 50
    assert reader.execute("SELECT count(*) FROM current_replenishment_policies").fetchone()[0] == 150


def test_reader_sessions_are_read_only_with_timeout(reader):
    assert reader.execute("SHOW default_transaction_read_only").fetchone()[0] == "on"
    assert reader.execute("SHOW statement_timeout").fetchone()[0] == "5s"


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO locations (code, name, region) VALUES ('TST', 'Test', 'Test')",
        "UPDATE stock_levels SET on_hand_qty = 0",
        "DELETE FROM sales_history",
        "CREATE TABLE sneaky (id int)",
    ],
)
def test_reader_cannot_write(reader, statement):
    expect_error(reader, statement, PERMISSION_OR_READ_ONLY)


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO locations (code, name, region) VALUES ('TST', 'Test', 'Test')",
        "UPDATE stock_levels SET on_hand_qty = 0",
        "DELETE FROM sales_history",
        "TRUNCATE sales_history",
        "CREATE TABLE sneaky (id int)",
        "CREATE TEMP TABLE sneaky (id int)",
        "DROP VIEW current_replenishment_policies",
    ],
)
def test_reader_still_cannot_write_after_switching_read_only_off(reader, statement):
    # Read-only is a session default the client can override; grants are the real barrier.
    expect_error(reader, statement, errors.InsufficientPrivilege, read_write=True)


def test_reader_long_query_times_out(reader):
    started = time.monotonic()
    with pytest.raises(errors.QueryCanceled):
        reader.execute("SELECT pg_sleep(10)")
    elapsed = time.monotonic() - started
    reader.rollback()
    assert 4 <= elapsed < 8


# ---------------------------------------------------------------------------
# app_writer
# ---------------------------------------------------------------------------

def test_writer_can_update_data_entry_table(writer):
    writer.execute("UPDATE stock_levels SET on_hand_qty = on_hand_qty + 1 WHERE item_id = 1")
    writer.rollback()


def test_writer_can_insert_policy_row(writer):
    writer.execute(
        "INSERT INTO replenishment_policies (item_id, location_id, effective_from, service_level, "
        "lead_time_days, safety_stock, reorder_point) VALUES (1, 1, '2030-01-01', 0.95, 7, 10, 20)"
    )
    writer.rollback()


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM purchase_orders WHERE po_id = 1",
        "UPDATE replenishment_policies SET safety_stock = 0 WHERE policy_id = 1",
        "DELETE FROM replenishment_policies WHERE policy_id = 1",
        "INSERT INTO forecasts (run_id, item_id, location_id, month_start, forecast_qty) "
        "VALUES (1, 1, 1, '2030-01-01', 1)",
        "TRUNCATE stock_levels",
        "DROP TABLE stock_levels",
        "ALTER TABLE items ADD COLUMN sneaky int",
        "CREATE TABLE sneaky (id int)",
    ],
)
def test_writer_cannot_delete_or_change_structure(writer, statement):
    expect_error(writer, statement, errors.InsufficientPrivilege)


def test_writer_cannot_grant_privileges(writer):
    # PostgreSQL does not raise here: a GRANT without grant option only warns
    # "no privileges were granted". So check the outcome, not the error.
    writer.execute("GRANT SELECT ON items TO PUBLIC")
    assert writer.execute(
        "SELECT has_table_privilege('public', 'items', 'SELECT')"
    ).fetchone()[0] is False


# ---------------------------------------------------------------------------
# Constraints (checked as app_writer, which can attempt these writes)
# ---------------------------------------------------------------------------

POLICY = ("INSERT INTO replenishment_policies (item_id, location_id, effective_from, service_level, "
          "lead_time_days, safety_stock, reorder_point, max_stock) VALUES (1, 1, '2030-01-01', {})")


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE stock_levels SET on_hand_qty = -1 WHERE item_id = 1",
        "UPDATE sales_history SET quantity_sold = -5 WHERE item_id = 1 AND sale_date = '2025-01-01'",
        POLICY.format("1.0, 7, 10, 20, NULL"),    # service level must be < 1
        POLICY.format("0, 7, 10, 20, NULL"),      # and > 0
        POLICY.format("0.95, 7, 30, 20, NULL"),   # reorder point below safety stock
        POLICY.format("0.95, 7, 10, 20, 15"),     # max stock below reorder point
    ],
)
def test_constraints_reject_bad_values(writer, statement):
    expect_error(writer, statement, errors.CheckViolation)

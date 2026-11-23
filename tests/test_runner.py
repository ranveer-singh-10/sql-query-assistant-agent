"""Test-running reporting scripts. Needs the live database; skipped if it isn't running."""

from __future__ import annotations

import psycopg
import pytest

from agent.runner import check_compiles, run_count, run_report, strip_trailing_semicolons
from db.connection import MissingSetting, connect


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("SELECT 1", "SELECT 1"),
        ("SELECT 1;", "SELECT 1"),
        ("SELECT 1 ;; -- done\n", "SELECT 1"),
        ("SELECT ';' AS x;", "SELECT ';' AS x"),
        ("SELECT 1 /* ; */", "SELECT 1"),
    ],
)
def test_strip_trailing_semicolons(sql, expected):
    assert strip_trailing_semicolons(sql) == expected


@pytest.fixture(scope="module")
def conn():
    try:
        c = connect("agent_reader", connect_timeout=2)
    except (psycopg.OperationalError, MissingSetting) as exc:
        pytest.skip(f"database not reachable ({exc.__class__.__name__})")
    yield c
    c.close()


def test_returns_columns_and_rows(conn):
    result = run_report("SELECT code, name FROM locations ORDER BY code;", conn=conn)
    assert result.ok
    assert result.columns == ["code", "name"]
    assert [r[0] for r in result.rows] == ["MID", "NTH", "STH"]
    assert not result.truncated


def test_limits_rows_and_flags_truncation(conn):
    result = run_report("SELECT * FROM sales_history", limit=50, conn=conn)
    assert result.ok and len(result.rows) == 50 and result.truncated


def test_error_is_reported_and_connection_still_usable(conn):
    result = run_report("SELECT no_such_column FROM items", conn=conn)
    assert not result.ok
    assert result.sqlstate == "42703"
    assert "no_such_column" in result.error
    assert run_report("SELECT 1", conn=conn).ok


def test_writes_fail_even_if_they_get_this_far(conn):
    result = run_report("WITH d AS (DELETE FROM items WHERE item_id = 1 RETURNING *) SELECT * FROM d", conn=conn)
    assert not result.ok
    # 0A000: a cursor can't contain a data-modifying CTE; 25006 read-only transaction; 42501 no privilege
    assert result.sqlstate in ("0A000", "25006", "42501")


def test_timeout(conn):
    result = run_report("SELECT pg_sleep(10)", conn=conn)
    assert not result.ok and result.sqlstate == "57014"


def test_run_count(conn):
    count, _ = run_count("SELECT count(*) FROM items WHERE category = 'Tools';", conn=conn)
    assert isinstance(count, int) and count > 0
    count, result = run_count("SELECT sku FROM items", conn=conn)
    assert count is None and result.ok


def test_opens_its_own_connection_when_none_given(conn):
    assert run_report("SELECT 1").rows == [(1,)]


def test_check_compiles(conn):
    good = ("UPDATE stock_levels AS sl SET on_hand_qty = 120 FROM items AS i, locations AS l "
            "WHERE sl.item_id = i.item_id AND sl.location_id = l.location_id AND i.sku = 'FAS-001' AND l.code = 'NTH';")
    bad = ("UPDATE stock_levels AS sl SET on_hand_qty = 120 FROM items AS i "
           "JOIN locations AS l ON l.location_id = sl.location_id WHERE sl.item_id = i.item_id")
    before = conn.execute("SELECT sum(on_hand_qty) FROM stock_levels").fetchone()
    conn.rollback()
    assert check_compiles(good, conn=conn).ok
    result = check_compiles(bad, conn=conn)
    assert not result.ok and result.sqlstate == "42P01" and "sl" in result.error
    assert not check_compiles("DELETE FROM items WHERE no_such_column = 1", conn=conn).ok
    # Nothing ran, and no prepared statement is left behind
    assert conn.execute("SELECT sum(on_hand_qty) FROM stock_levels").fetchone() == before
    assert conn.execute("SELECT count(*) FROM pg_prepared_statements").fetchone()[0] == 0
    conn.rollback()
    assert check_compiles(good, conn=conn).ok  # the same name can be prepared again

"""Guardrails, including attempts to get round them."""

from __future__ import annotations

import pytest

from agent.safety import check_script

TABLES = [
    "forecast_runs", "forecasts", "items", "locations", "purchase_orders",
    "replenishment_policies", "sales_history", "stock_levels", "suppliers",
]
PREVIEW = "SELECT count(*) FROM stock_levels WHERE item_id = 1"


def check(sql, preview=PREVIEW):
    return check_script(sql, TABLES, preview)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT sku FROM items WHERE is_active",
        "SELECT 1;",
        "WITH s AS (SELECT item_id, sum(quantity_sold) q FROM sales_history GROUP BY 1) SELECT * FROM s",
        "SELECT item_id FROM items UNION SELECT item_id FROM stock_levels",
        "-- comment\nSELECT\n  *\nFROM current_replenishment_policies",
    ],
)
def test_reports_pass(sql):
    result = check(sql, preview=None)
    assert result.ok and result.kind == "report", result.problems


@pytest.mark.parametrize(
    "sql, target",
    [
        ("UPDATE stock_levels SET on_hand_qty = 0 WHERE item_id = 1", "stock_levels"),
        ("DELETE FROM purchase_orders WHERE status = 'cancelled'", "purchase_orders"),
        ("UPDATE public.items AS i SET is_active = false WHERE i.sku = 'FAS-001'", "items"),
        (
            "INSERT INTO replenishment_policies (item_id, location_id, effective_from, service_level, "
            "lead_time_days, safety_stock, reorder_point) "
            "SELECT item_id, location_id, DATE '2026-02-01', 0.98, lead_time_days, safety_stock, reorder_point "
            "FROM current_replenishment_policies WHERE item_id = 1",
            "replenishment_policies",
        ),
        (
            "WITH s AS (SELECT item_id FROM items WHERE category = 'Tools') "
            "UPDATE stock_levels sl SET on_hand_qty = 0 FROM s WHERE sl.item_id = s.item_id",
            "stock_levels",
        ),
    ],
)
def test_changes_pass(sql, target):
    result = check(sql)
    assert result.ok and result.kind == "change" and result.target_table == target, result.problems


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("DROP TABLE items", "DROP statements are not allowed"),
        ("TRUNCATE stock_levels", "TRUNCATE statements are not allowed"),
        ("ALTER TABLE items ADD COLUMN x int", "ALTER statements are not allowed"),
        ("GRANT SELECT ON items TO PUBLIC", "GRANT statements are not allowed"),
        ("CREATE TABLE x (id int)", "CREATE statements are not allowed"),
        ("COPY items TO '/tmp/items.csv'", "COPY statements are not allowed"),
        ("SET statement_timeout = 0", "SET statements are not allowed"),
        ("BEGIN", "BEGIN statements are not allowed"),
        ("VACUUM items", "VACUUM statements are not allowed"),
        ("MERGE INTO items USING items i2 ON true WHEN MATCHED THEN DELETE", "MERGE statements are not allowed"),
        ("SELECT 1; DROP TABLE items", "exactly one statement; found 2"),
        ("SELECT * FROM items WHERE", "could not be parsed"),
        ("", "empty"),
        ("COMMIT", "COMMIT statements are not allowed"),
    ],
)
def test_refused_statements(sql, expected):
    result = check(sql)
    assert not result.ok
    assert expected in " ".join(result.problems)


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("UPDATE items SET is_active = false", "needs a WHERE clause"),
        ("DELETE FROM sales_history", "needs a WHERE clause"),
        ("DELETE FROM sales_history WHERE true", "doesn't filter on any column"),
        ("UPDATE items SET name = 'x' WHERE 1 = 1", "doesn't filter on any column"),
        ("UPDATE replenishment_policies SET safety_stock = 0 WHERE policy_id = 1", "append-only"),
        ("DELETE FROM replenishment_policies WHERE policy_id = 1", "append-only"),
        ("UPDATE current_replenishment_policies SET safety_stock = 0 WHERE item_id = 1", "not one"),
        ("DELETE FROM pg_catalog.pg_authid WHERE rolname = 'x'", "'pg_authid' is not one"),
        (
            "WITH d AS (DELETE FROM sales_history WHERE item_id = 1 RETURNING *) "
            "UPDATE items SET is_active = false WHERE item_id = 1",
            "one INSERT, UPDATE or DELETE",
        ),
    ],
)
def test_unsafe_changes(sql, expected):
    result = check(sql)
    assert result.kind == "change" and not result.ok
    assert expected in " ".join(result.problems)


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("WITH d AS (DELETE FROM items WHERE item_id = 1 RETURNING *) SELECT * FROM d", "must not change data"),
        ("SELECT * INTO items_copy FROM items", "SELECT … INTO"),
        ("SELECT * FROM stock_levels FOR UPDATE", "locks rows"),
        ("SELECT pg_sleep(10)", "pg_sleep"),
        ("SELECT pg_terminate_backend(123)", "pg_terminate_backend"),
    ],
)
def test_reports_that_try_to_do_more(sql, expected):
    result = check(sql, preview=None)
    assert result.kind == "report" and not result.ok
    assert expected in " ".join(result.problems)


@pytest.mark.parametrize(
    "preview, expected",
    [
        (None, "needs a preview"),
        ("DELETE FROM stock_levels WHERE item_id = 1", "preview must be a SELECT"),
        ("SELECT count(*) FROM stock_levels; SELECT 1", "exactly one statement"),
    ],
)
def test_change_preview_problems(preview, expected):
    result = check("UPDATE stock_levels SET on_hand_qty = 0 WHERE item_id = 1", preview=preview)
    assert not result.ok
    assert expected in " ".join(result.problems)

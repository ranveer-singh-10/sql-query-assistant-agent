"""The evaluation database and the eval_runner role. Needs both databases; skipped otherwise.

Build the evaluation database with:  python db/seed.py --database inventory_eval
"""

from __future__ import annotations

import psycopg
import pytest
from psycopg import errors

from db.connection import MissingSetting, connect, connect_eval


@pytest.fixture(scope="module")
def runner():
    try:
        conn = connect_eval("eval_runner", connect_timeout=2)
    except (psycopg.OperationalError, MissingSetting) as exc:
        pytest.skip(f"evaluation database not reachable ({exc.__class__.__name__}): "
                    "run python db/seed.py --database inventory_eval")
    yield conn
    conn.close()


@pytest.fixture
def tx(runner):
    yield runner
    runner.rollback()


def test_same_data_as_main_database(runner):
    query = "SELECT md5(string_agg(t::text, '|' ORDER BY t::text)) FROM stock_levels t"
    with connect("agent_reader") as main:
        assert runner.execute(query).fetchone() == main.execute(query).fetchone()


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE stock_levels SET on_hand_qty = 0 WHERE item_id = 1",
        "DELETE FROM purchase_orders WHERE status = 'cancelled'",
        "INSERT INTO replenishment_policies (item_id, location_id, effective_from, service_level, "
        "lead_time_days, safety_stock, reorder_point) VALUES (1, 1, '2030-01-01', 0.95, 7, 10, 20)",
        "UPDATE replenishment_policies SET notes = 'x' WHERE policy_id = 1",
    ],
)
def test_runner_can_change_data(tx, statement):
    assert tx.execute(statement).rowcount > 0


@pytest.mark.parametrize(
    "statement",
    [
        "DROP TABLE stock_levels",
        "TRUNCATE stock_levels",
        "ALTER TABLE items ADD COLUMN x int",
        "CREATE TABLE sneaky (id int)",
    ],
)
def test_runner_cannot_change_structure(tx, statement):
    with pytest.raises(errors.InsufficientPrivilege):
        tx.execute(statement)


def test_runner_cannot_connect_to_main_database():
    with pytest.raises(psycopg.OperationalError, match="permission denied for database"):
        connect("eval_runner", connect_timeout=2)


def test_agent_reader_can_read_eval_database(runner):
    with connect_eval("agent_reader") as conn:
        assert conn.execute("SELECT count(*) FROM items").fetchone()[0] == 50
        with pytest.raises(errors.ReadOnlySqlTransaction):
            conn.execute("UPDATE items SET name = name WHERE item_id = 1")

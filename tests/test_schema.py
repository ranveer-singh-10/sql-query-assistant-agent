"""Schema reader against the live database; skipped if it isn't running."""

from __future__ import annotations

import psycopg
import pytest

from agent.grounding import build_system_prompt
from agent.schema import read_schema, render_schema, table_names
from db.connection import MissingSetting, connect


@pytest.fixture(scope="module")
def relations():
    try:
        with connect("agent_reader", connect_timeout=2) as conn:
            return read_schema(conn)
    except (psycopg.OperationalError, MissingSetting) as exc:
        pytest.skip(f"database not reachable ({exc.__class__.__name__})")


def test_reads_every_table_and_the_view(relations):
    assert table_names(relations) == [
        "forecast_runs", "forecasts", "items", "locations", "purchase_orders",
        "replenishment_policies", "sales_history", "stock_levels", "suppliers",
    ]
    assert relations[-1].name == "current_replenishment_policies"
    assert relations[-1].kind == "view"


def test_renders_identity_defaults_and_constraints(relations):
    text = render_schema(relations)
    assert "policy_id integer GENERATED ALWAYS AS IDENTITY NOT NULL" in text
    assert "created_by text NOT NULL DEFAULT CURRENT_USER" in text
    assert "FOREIGN KEY (supplier_id) REFERENCES suppliers(supplier_id)" in text
    assert "'cancelled'::text" in text  # check constraints tell the model the allowed status values


def test_rendering_is_stable(relations):
    assert render_schema(relations) == render_schema(list(relations))


def test_full_prompt_builds_from_live_schema(relations):
    text = build_system_prompt("full", schema_text=render_schema(relations))
    assert "CREATE TABLE sales_history" in text and "# Data dictionary" in text

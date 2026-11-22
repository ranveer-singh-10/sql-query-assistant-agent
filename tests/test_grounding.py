"""Grounding levels and the schema renderer. Offline: no database needed."""

from __future__ import annotations

import pytest

from agent.grounding import GROUNDING_LEVELS, build_system_prompt, dictionary_section, load_dictionary
from agent.schema import Column, Relation, render_schema, table_names

DICTIONARY = {
    "version": 0.1,
    "data_period": {"sales_history": "2023 to 2025"},
    "tables": {"items": {"description": "Products held in stock."}},
    "views": {"current_policies": {"description": "Policy in force today."}},
    "join_paths": ["a.x = b.x"],
    "business_definitions": {"stockout": "on_hand_qty = 0"},
    "example_requests": [],
}

RELATIONS = [
    Relation(
        "items",
        "table",
        [Column("item_id", "integer", True, identity=True), Column("name", "text", True)],
        ["PRIMARY KEY (item_id)"],
    ),
    Relation("stock", "table", [Column("qty", "integer", True, default="0")]),
    Relation("current_policies", "view", [Column("item_id", "integer", False)], definition="SELECT 1"),
]


def prompt(level):
    return build_system_prompt(level, schema_text="CREATE TABLE t ();", dictionary=DICTIONARY, instructions="RULES")


def test_schema_level_has_no_dictionary():
    p = prompt("schema")
    assert p.startswith("RULES")
    assert "CREATE TABLE t ();" in p
    assert "Data dictionary" not in p


def test_dictionary_level_has_descriptions_but_not_definitions():
    p = prompt("dictionary")
    assert "Products held in stock." in p
    assert "Policy in force today." in p
    assert "stockout" not in p
    assert "a.x = b.x" not in p


def test_full_level_adds_join_paths_and_definitions_and_skips_empty_sections():
    p = prompt("full")
    assert "a.x = b.x" in p
    assert "stockout: on_hand_qty = 0" in p
    assert "example_requests" not in p  # empty, so left out
    assert "version" not in p  # metadata is never included


def test_levels_grow_and_are_deterministic():
    sizes = [len(prompt(level)) for level in GROUNDING_LEVELS]
    assert sizes == sorted(sizes) and len(set(sizes)) == 3
    assert prompt("full") == prompt("full")


def test_unknown_level():
    with pytest.raises(ValueError):
        prompt("everything")


def test_real_dictionary_loads_and_renders():
    assert "sales_history" in dictionary_section(load_dictionary(), "dictionary")


def test_render_schema_tables_and_views():
    text = render_schema(RELATIONS)
    assert "item_id integer GENERATED ALWAYS AS IDENTITY NOT NULL" in text
    assert "qty integer NOT NULL DEFAULT 0" in text
    assert "    PRIMARY KEY (item_id)\n);" in text
    assert "-- Columns: item_id\nCREATE VIEW current_policies AS\nSELECT 1" in text
    assert table_names(RELATIONS) == ["items", "stock"]

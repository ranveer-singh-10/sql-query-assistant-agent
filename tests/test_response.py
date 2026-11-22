"""Parsing the model's tagged reply."""

from __future__ import annotations

import pytest

from agent.response import ReplyFormatError, parse_reply


def test_answer_with_all_sections():
    reply = parse_reply(
        """Sure.
<action>answer</action>
<sql>
SELECT sku FROM items WHERE is_active
</sql>
<explanation>Lists active items.</explanation>
<assumptions>
- Active means is_active is true.
* Discontinued items are excluded.
</assumptions>"""
    )
    assert reply.action == "answer"
    assert reply.sql == "SELECT sku FROM items WHERE is_active"
    assert reply.preview_sql is None
    assert reply.explanation == "Lists active items."
    assert reply.assumptions == ["Active means is_active is true.", "Discontinued items are excluded."]


def test_change_with_preview_and_code_fences():
    reply = parse_reply(
        "<action>Answer</action>\n<sql>\n```sql\nUPDATE stock_levels SET on_hand_qty = 0 WHERE item_id = 1\n```\n</sql>"
        "<preview_sql>```\nSELECT count(*) FROM stock_levels WHERE item_id = 1\n```</preview_sql>"
    )
    assert reply.sql == "UPDATE stock_levels SET on_hand_qty = 0 WHERE item_id = 1"
    assert reply.preview_sql == "SELECT count(*) FROM stock_levels WHERE item_id = 1"


@pytest.mark.parametrize("action", ["clarify", "refuse"])
def test_clarify_and_refuse_drop_any_sql(action):
    reply = parse_reply(f"<action>{action}</action><sql>DROP TABLE items</sql><explanation>Why.</explanation>")
    assert reply.action == action
    assert reply.sql is None
    assert reply.explanation == "Why."


def test_none_assumptions_are_ignored():
    assert parse_reply("<action>refuse</action><assumptions>None.</assumptions>").assumptions == []


def test_first_section_wins():
    assert parse_reply("<action>answer</action><sql>SELECT 1</sql><sql>SELECT 2</sql>").sql == "SELECT 1"


@pytest.mark.parametrize(
    "text, message",
    [
        ("SELECT 1", "no <action> section"),
        ("<action>maybe</action>", "'maybe'"),
        ("<action>answer</action><sql>  </sql>", "no <sql> section"),
    ],
)
def test_format_errors(text, message):
    with pytest.raises(ReplyFormatError, match=message):
        parse_reply(text)

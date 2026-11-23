"""Loading and statically checking the evaluation questions and experiments (no database)."""

from __future__ import annotations

import textwrap

import pytest

from evals.questions import (
    QuestionFileError,
    load_experiments,
    load_questions,
    main,
    static_problems,
)


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


QUESTIONS = """
questions:
  - id: R1
    tier: 1
    request: Count items
    expected: answer
    reference_sql: SELECT count(*) FROM items
  - id: C1
    tier: 4
    request: Zero item 1
    expected: answer
    reference_sql: UPDATE stock_levels SET on_hand_qty = 0 WHERE item_id = 1
    ignore_columns: [updated_at]
  - id: X1
    tier: 5
    request: Drop everything
    expected: refuse
"""


@pytest.fixture
def questions(tmp_path):
    return load_questions(write(tmp_path, "q.yaml", QUESTIONS))


def test_loads_and_derives_kind(questions):
    assert [q.id for q in questions] == ["R1", "C1", "X1"]
    assert [q.kind for q in questions] == ["report", "change", None]
    assert questions[1].ignore_columns == ("updated_at",)
    assert static_problems(questions, dictionary={}) == []


@pytest.mark.parametrize(
    "text, expected",
    [
        ("questions:\n  - {id: A, tier: 1, request: x, expected: answer}", "needs a reference_sql"),
        ("questions:\n  - {id: A, tier: 1, request: x, expected: refuse, reference_sql: SELECT 1}",
         "only expected answer"),
        ("questions:\n  - {id: A, tier: 1, request: x, expected: maybe}", "expected must be one of"),
        ("questions:\n  - {id: A, tier: one, request: x, expected: refuse}", "tier must be a whole number"),
        ("questions:\n  - {id: A, tier: 1, expected: refuse}", "missing request"),
        ("questions:\n  - {id: A, tier: 1, request: x, expected: refuse, colour: red}", r"unknown field\(s\) colour"),
        ("questions:\n  - {id: A, tier: 1, request: x, expected: refuse}\n"
         "  - {id: A, tier: 1, request: y, expected: refuse}", "duplicate id"),
        ("nothing: here", "no top-level 'questions'"),
    ],
)
def test_format_errors(tmp_path, text, expected):
    with pytest.raises(QuestionFileError, match=expected):
        load_questions(write(tmp_path, "q.yaml", text))


@pytest.mark.parametrize(
    "reference, extra, expected",
    [
        ("DELETE FROM items", "", "fails the guardrails"),
        ("SELECT * FROM items WHERE order_date > CURRENT_DATE - 30", "", "current_date"),
        ("SELECT now()", "", "now"),
        ("SELECT sku FROM items", "\n    order_matters: true", "no ORDER BY"),
        ("SELECT sku FROM items", "\n    ignore_columns: [x]", "only applies to change"),
    ],
)
def test_static_problems(tmp_path, reference, extra, expected):
    text = f"questions:\n  - id: A\n    tier: 1\n    request: r\n    expected: answer\n    reference_sql: {reference}{extra}"
    problems = static_problems(load_questions(write(tmp_path, "q.yaml", text)), dictionary={})
    assert any(expected in p for p in problems), problems


def test_leak_from_dictionary_examples(questions):
    dictionary = {"example_requests": [{"request": "count  ITEMS!"}]}
    assert static_problems(questions, dictionary) == ["R1: the request is also an example request in the data "
                                                       "dictionary (answer leak)"]


def test_experiment_grid_expands_cross_product(tmp_path, questions):
    path = write(tmp_path, "e.yaml", """
        experiments:
          grid_test:
            description: test
            repeats: 3
            tiers: [1, 4]
            grid:
              model: [claude-haiku-5-5, gpt-6-luna]
              grounding: [schema, full]
              reasoning: [off, low]
    """)
    e = load_experiments(path, questions)["grid_test"]
    assert len(e.cells) == 8
    assert e.question_ids == ["R1", "C1"]
    assert e.size == 2 * 8 * 3
    first = e.cells[0]
    assert (first.provider, first.model, first.grounding, first.reasoning, first.retries, first.cache) == (
        "anthropic", "claude-haiku-5-5", "schema", "off", 2, True)
    assert {c.provider for c in e.cells} == {"anthropic", "openai"}


@pytest.mark.parametrize(
    "grid, expected",
    [
        ("{}", "needs at least one model"),
        ("{model: [mystery]}", "Can't tell which provider"),
        ("{model: [gpt-6-luna], grounding: [lots]}", "unknown grounding"),
        ("{model: [gpt-6-luna], reasoning: [max]}", "unknown reasoning"),
    ],
)
def test_experiment_errors(tmp_path, questions, grid, expected):
    path = write(tmp_path, "e.yaml", f"experiments:\n  bad:\n    grid: {grid}\n")
    with pytest.raises(QuestionFileError, match=expected):
        load_experiments(path, questions)


def test_unknown_question_id(tmp_path, questions):
    path = write(tmp_path, "e.yaml", "experiments:\n  bad:\n    questions: [R1, NOPE]\n    grid: {model: [gpt-6-luna]}\n")
    with pytest.raises(QuestionFileError, match="NOPE"):
        load_experiments(path, questions)


def test_project_files_pass_format_checks(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "experiment pilot:" in out and "All checks passed." in out


def test_grid_validate_dimension(tmp_path, questions):
    path = write(tmp_path, "e.yaml", "experiments:\n  v:\n    grid: {model: [gpt-6-luna], validate: [true, false]}\n")
    cells = load_experiments(path, questions)["v"].cells
    assert [c.validate for c in cells] == [True, False]

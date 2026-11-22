"""Build the system prompt: instructions plus grounding, at one of three grounding levels.

Levels (an experiment setting):
    schema      the live schema only
    dictionary  + the data period and the table, column and view descriptions from the data dictionary
    full        + join paths, business definitions and example requests

The whole system prompt is the same for every request at a given level, and the request goes in the user
message. So the system prompt is a stable prefix that both providers can cache.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any, Literal, get_args

import yaml

from agent.schema import load_schema, render_schema

GroundingLevel = Literal["schema", "dictionary", "full"]
GROUNDING_LEVELS: tuple[str, ...] = get_args(GroundingLevel)

AGENT_DIR = Path(__file__).resolve().parent
DICTIONARY_PATH = AGENT_DIR / "data_dictionary.yaml"
SYSTEM_PROMPT_PATH = AGENT_DIR / "system_prompt.md"

# Data dictionary keys included at each level (cumulative), in the order they appear in the prompt
_LEVEL_KEYS: dict[str, tuple[str, ...]] = {
    "schema": (),
    "dictionary": ("data_period", "tables", "views"),
    "full": ("data_period", "tables", "views", "join_paths", "business_definitions", "example_requests"),
}


@cache
def load_dictionary(path: Path = DICTIONARY_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@cache
def load_instructions(path: Path = SYSTEM_PROMPT_PATH) -> str:
    return path.read_text(encoding="utf-8").strip()


def dictionary_section(dictionary: dict[str, Any], level: GroundingLevel) -> str | None:
    """The data dictionary entries for this level as YAML, or None if there are none."""
    selected = {key: dictionary[key] for key in _LEVEL_KEYS[level] if dictionary.get(key)}
    if not selected:
        return None
    return yaml.safe_dump(selected, sort_keys=False, allow_unicode=True, width=110).strip()


def build_system_prompt(
    level: GroundingLevel,
    *,
    schema_text: str | None = None,
    dictionary: dict[str, Any] | None = None,
    instructions: str | None = None,
) -> str:
    """The full system prompt. Arguments left as None are loaded (schema from the live database)."""
    if level not in GROUNDING_LEVELS:
        raise ValueError(f"grounding level must be one of {GROUNDING_LEVELS}, not {level!r}")
    if schema_text is None:
        schema_text = render_schema(load_schema())
    if dictionary is None:
        dictionary = load_dictionary()
    if instructions is None:
        instructions = load_instructions()

    parts = [instructions, f"# Database schema\n\n```sql\n{schema_text}\n```"]
    section = dictionary_section(dictionary, level)
    if section:
        parts.append(f"# Data dictionary\n\n```yaml\n{section}\n```")
    return "\n\n".join(parts) + "\n"

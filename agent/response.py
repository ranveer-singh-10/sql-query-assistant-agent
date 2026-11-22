"""Read the model's tagged reply into an ``AgentReply``.

The reply format (see ``agent/system_prompt.md``) is plain text with tagged sections, the same for both providers.
Provider-specific structured output would make the comparison less fair. The cost is that a reply can fail to
parse: that raises ``ReplyFormatError``, which the assistant feeds back as a retry and records as an outcome.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, get_args

Action = Literal["answer", "clarify", "refuse"]
ACTIONS: tuple[str, ...] = get_args(Action)

_SECTION = re.compile(r"<(action|sql|preview_sql|explanation|assumptions)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
# A whole section wrapped in a Markdown code fence, e.g. ```sql ... ```
_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```$", re.DOTALL)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


class ReplyFormatError(ValueError):
    """The reply doesn't follow the tagged format."""


@dataclass(frozen=True)
class AgentReply:
    action: Action
    sql: str | None = None
    preview_sql: str | None = None
    explanation: str = ""
    assumptions: list[str] = field(default_factory=list)


def _clean(text: str) -> str:
    text = text.strip()
    fenced = _FENCE.match(text)
    return fenced.group(1).strip() if fenced else text


def _assumptions(text: str) -> list[str]:
    items = [_BULLET.sub("", line).strip() for line in text.splitlines()]
    return [item for item in items if item and item.rstrip(".").lower() not in ("none", "n/a")]


def parse_reply(text: str) -> AgentReply:
    """Parse a reply; the first occurrence of each section wins."""
    sections: dict[str, str] = {}
    for match in _SECTION.finditer(text):
        sections.setdefault(match.group(1).lower(), _clean(match.group(2)))

    action = sections.get("action", "").strip().lower()
    if action not in ACTIONS:
        found = f"'{action}'" if action else "no <action> section"
        raise ReplyFormatError(f"Expected <action> to be one of {', '.join(ACTIONS)}, found {found}.")

    sql = sections.get("sql") or None
    if action == "answer" and not sql:
        raise ReplyFormatError("The action is answer but there is no <sql> section.")

    return AgentReply(
        action=action,  # type: ignore[arg-type]
        sql=sql if action == "answer" else None,
        preview_sql=(sections.get("preview_sql") or None) if action == "answer" else None,
        explanation=sections.get("explanation", ""),
        assumptions=_assumptions(sections.get("assumptions", "")),
    )

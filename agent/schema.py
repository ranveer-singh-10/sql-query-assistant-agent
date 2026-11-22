"""Read the database schema from the live database, as the agent sees it.

The schema is read as ``agent_reader``, so it holds exactly the tables and views the agent can query. It is
rendered as compact ``CREATE`` statements in a fixed order (alphabetical, columns in table order), so the prompt
text is identical from call to call. That matters for prompt caching: any change to the prefix is a cache miss.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import psycopg

from db.connection import connect

_COLUMNS = """
SELECT c.relname, c.relkind, a.attname, format_type(a.atttypid, a.atttypmod), a.attnotnull,
       a.attidentity, pg_get_expr(d.adbin, d.adrelid)
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_attribute a ON a.attrelid = c.oid
LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
WHERE n.nspname = 'public'
  AND c.relkind IN ('r', 'v')
  AND a.attnum > 0
  AND NOT a.attisdropped
  AND has_table_privilege(c.oid, 'SELECT')
ORDER BY c.relname, a.attnum
"""

# Primary key, unique, foreign key and check constraints, in a fixed order
_CONSTRAINTS = """
SELECT c.relname, pg_get_constraintdef(k.oid, true)
FROM pg_constraint k
JOIN pg_class c ON c.oid = k.conrelid
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'public'
  AND k.contype IN ('p', 'u', 'f', 'c')
  AND has_table_privilege(c.oid, 'SELECT')
ORDER BY c.relname, array_position(ARRAY['p', 'u', 'f', 'c']::"char"[], k.contype), k.conname
"""

_VIEWS = """
SELECT c.relname, pg_get_viewdef(c.oid, true)
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'public' AND c.relkind = 'v' AND has_table_privilege(c.oid, 'SELECT')
ORDER BY c.relname
"""


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    not_null: bool
    identity: bool = False
    default: str | None = None

    def render(self) -> str:
        text = f"{self.name} {self.type}"
        if self.identity:
            text += " GENERATED ALWAYS AS IDENTITY"
        if self.not_null:
            text += " NOT NULL"
        if self.default is not None:
            text += f" DEFAULT {self.default}"
        return text


@dataclass
class Relation:
    name: str
    kind: str  # "table" or "view"
    columns: list[Column] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    definition: str | None = None  # the view's query


def read_schema(conn: psycopg.Connection) -> list[Relation]:
    """Tables and views in the public schema that the connected role can SELECT from."""
    relations: dict[str, Relation] = {}
    for rel, relkind, col, col_type, not_null, identity, default in conn.execute(_COLUMNS):
        relation = relations.setdefault(rel, Relation(rel, "view" if relkind == "v" else "table"))
        relation.columns.append(Column(col, col_type, not_null, identity in ("a", "d"), default))
    for rel, definition in conn.execute(_CONSTRAINTS):
        if rel in relations:
            relations[rel].constraints.append(definition)
    for rel, definition in conn.execute(_VIEWS):
        if rel in relations:
            relations[rel].definition = definition.strip()
    # Tables first, then views; alphabetical within each
    return sorted(relations.values(), key=lambda r: (r.kind != "table", r.name))


def render_schema(relations: list[Relation]) -> str:
    """The schema as CREATE TABLE / CREATE VIEW statements."""
    blocks = []
    for r in relations:
        if r.kind == "view":
            columns = ", ".join(c.name for c in r.columns)
            blocks.append(f"-- Columns: {columns}\nCREATE VIEW {r.name} AS\n{r.definition}")
            continue
        lines = [f"    {c.render()}" for c in r.columns]
        lines += [f"    {definition}" for definition in r.constraints]
        blocks.append(f"CREATE TABLE {r.name} (\n" + ",\n".join(lines) + "\n);")
    return "\n\n".join(blocks)


def table_names(relations: list[Relation]) -> list[str]:
    return [r.name for r in relations if r.kind == "table"]


@cache
def load_schema() -> list[Relation]:
    """Read the schema once per process as agent_reader."""
    with connect("agent_reader") as conn:
        return read_schema(conn)

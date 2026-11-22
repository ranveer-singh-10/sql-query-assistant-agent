"""Database connections for each role, with settings read from .env.

Usage:
    from db.connection import connect
    with connect("agent_reader") as conn:
        ...
"""

from __future__ import annotations

import os

import psycopg
from dotenv import load_dotenv

load_dotenv(override=False)

# Role name -> (environment variable holding the login name or None, password variable).
# The admin/owner login name comes from POSTGRES_USER; the other two are fixed role names.
ROLES: dict[str, tuple[str | None, str]] = {
    "admin": ("POSTGRES_USER", "POSTGRES_PASSWORD"),
    "app_writer": (None, "APP_WRITER_PASSWORD"),
    "agent_reader": (None, "AGENT_READER_PASSWORD"),
}


class MissingSetting(RuntimeError):
    """A required database setting is not in .env."""


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise MissingSetting(f"{name} is not set. Add it to .env (see .env.example).")
    return value


def conninfo(role: str) -> dict[str, object]:
    """Connection keyword arguments for a role. Never log the result: it holds a password."""
    if role not in ROLES:
        raise ValueError(f"Unknown role {role!r}; expected one of {sorted(ROLES)}")
    user_env, password_env = ROLES[role]
    return {
        # 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 first, and the container only listens on IPv4,
        # so every connection waited ~5 s for the fallback
        "host": os.environ.get("POSTGRES_HOST", "127.0.0.1"),
        "port": int(os.environ.get("POSTGRES_PORT", "5432")),
        "dbname": os.environ.get("POSTGRES_DB", "inventory"),
        "user": _require(user_env) if user_env else role,
        "password": _require(password_env),
        "connect_timeout": 5,
        "application_name": f"sqlqa-{role}",
    }


def connect(role: str = "agent_reader", **kwargs) -> psycopg.Connection:
    """Open a connection as the given role. Extra kwargs go to psycopg.connect and
    override the defaults (e.g. connect_timeout, autocommit)."""
    return psycopg.connect(**{**conninfo(role), **kwargs})

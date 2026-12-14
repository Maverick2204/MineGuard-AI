"""Validate LLM-written SQL before it reaches the database.

Defence in depth: this guard (parse-level allow-list) + a read-only Postgres role with SELECT on
sensor tables only + a read-only session + a statement timeout.
"""

import re

import sqlglot
from sqlglot import exp

from app.db import READONLY_TABLES

# Anything that writes, changes schema/session/permissions, or is an unparsed raw command.
FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Into,
    exp.Lock,
    exp.Command,
    exp.Grant,
    exp.Copy,
    exp.Set,
    exp.Use,
    exp.Transaction,
    exp.Commit,
    exp.Pragma,
    exp.Kill,
)
# Server-side functions that read files, sleep, open connections or change settings.
FORBIDDEN_FUNC = re.compile(r"^(pg_|lo_|dblink|set_config|query_to_xml|current_setting)", re.I)
ALLOWED_TABLES = frozenset(READONLY_TABLES)


class UnsafeSQLError(ValueError):
    """The SQL is not a single, safe, read-only SELECT."""


def guard_sql(sql: str, max_rows: int) -> str:
    """Return a safe version of ``sql`` (with a LIMIT of at most ``max_rows``) or raise UnsafeSQLError."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQLError(f"could not parse SQL: {e}") from e
    if len(statements) != 1:
        raise UnsafeSQLError(f"exactly one statement is allowed, got {len(statements)}")
    tree = statements[0]
    if not isinstance(tree, exp.Select | exp.SetOperation):
        raise UnsafeSQLError(f"only SELECT queries are allowed, got {tree.key.upper()}")

    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeSQLError(f"forbidden operation: {node.key.upper()}")
        if isinstance(node, exp.Func):
            name = node.sql_name() if not isinstance(node, exp.Anonymous) else str(node.this)
            if FORBIDDEN_FUNC.match(name):
                raise UnsafeSQLError(f"forbidden function: {name}")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if name and name not in cte_names and name not in ALLOWED_TABLES:
            raise UnsafeSQLError(f"table not allowed: {name}; use one of {sorted(ALLOWED_TABLES)}")
        if table.db and table.db.lower() != "public":
            raise UnsafeSQLError(f"schema not allowed: {table.db}")

    limit = tree.args.get("limit")
    current = None
    if isinstance(limit, exp.Limit) and isinstance(limit.expression, exp.Literal):
        current = int(limit.expression.this) if limit.expression.is_int else None
    if current is None or current > max_rows:
        tree = tree.limit(max_rows)
    return tree.sql(dialect="postgres")

"""Database connections and idempotent schema / role setup."""

from pathlib import Path

import psycopg
from psycopg import sql

from app.config import get_settings

SCHEMA_FILE = Path(__file__).with_name("schema.sql")
# Tables the text-to-SQL role may read. Vector store and checkpoint tables are deliberately excluded.
READONLY_TABLES = ("nodes", "sensors", "shifts", "readings", "fault_events", "v_readings")


def connect(autocommit: bool = True) -> psycopg.Connection:
    """Open a connection as the owner role."""
    return psycopg.connect(get_settings().database_url, autocommit=autocommit)


def connect_readonly() -> psycopg.Connection:
    """Open a connection as the read-only role, inside a read-only session with a statement timeout."""
    s = get_settings()
    return psycopg.connect(
        s.readonly_database_url,
        autocommit=True,
        options=f"-c statement_timeout={int(s.sql_timeout_ms)} -c default_transaction_read_only=on",
    )


def setup_database() -> None:
    """Create the sensor schema and the read-only role (both idempotent)."""
    s = get_settings()
    with connect() as conn:
        conn.execute(SCHEMA_FILE.read_bytes())  # trusted local file
        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (s.readonly_db_user,)).fetchone()
        verb = sql.SQL("ALTER") if exists else sql.SQL("CREATE")
        conn.execute(
            sql.SQL("{} ROLE {} LOGIN PASSWORD {}").format(
                verb, sql.Identifier(s.readonly_db_user), sql.Literal(s.readonly_db_password)
            )
        )
        db = conn.info.dbname
        conn.execute(
            sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(db), sql.Identifier(s.readonly_db_user))
        )
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(s.readonly_db_user)))
        conn.execute(
            sql.SQL("GRANT SELECT ON {} TO {}").format(
                sql.SQL(", ").join(sql.Identifier(t) for t in READONLY_TABLES),
                sql.Identifier(s.readonly_db_user),
            )
        )

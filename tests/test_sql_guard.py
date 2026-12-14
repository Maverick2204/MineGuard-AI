import pytest

from app.tools.sql_guard import UnsafeSQLError, guard_sql


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO nodes VALUES (99, 'x')",
        "UPDATE readings SET value = 0",
        "DELETE FROM shifts",
        "DROP TABLE readings",
        "TRUNCATE readings",
        "ALTER TABLE nodes ADD COLUMN x int",
        "CREATE TABLE t (x int)",
        "GRANT ALL ON readings TO public",
        "COPY readings TO STDOUT",
        "SET statement_timeout = 0",
        "SELECT 1; DROP TABLE nodes",
        "SELECT * FROM nodes; SELECT * FROM shifts",
        "SELECT * INTO new_table FROM nodes",
        "SELECT * FROM nodes FOR UPDATE",
        "SELECT pg_sleep(10)",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT set_config('statement_timeout', '0', false)",
        "SELECT * FROM pg_shadow",
        "SELECT * FROM langchain_pg_embedding",
        "SELECT * FROM checkpoints",
        "SELECT * FROM information_schema.tables",
        "WITH x AS (DELETE FROM nodes RETURNING *) SELECT * FROM x",
        "this is not sql at all (",
    ],
)
def test_rejects_unsafe_sql(sql: str) -> None:
    with pytest.raises(UnsafeSQLError):
        guard_sql(sql, 100)


def test_adds_limit_when_missing() -> None:
    assert guard_sql("SELECT * FROM v_readings", 100).endswith("LIMIT 100")


def test_caps_large_limit_and_keeps_small_one() -> None:
    assert guard_sql("SELECT * FROM nodes LIMIT 100000", 100).endswith("LIMIT 100")
    assert guard_sql("SELECT * FROM nodes LIMIT 5", 100).endswith("LIMIT 5")


def test_allows_cte_union_and_aggregates() -> None:
    sql = guard_sql(
        "WITH s AS (SELECT shift_id FROM shifts WHERE node_id = 3) "
        "SELECT sensor, count(*) FROM v_readings WHERE shift_id IN (SELECT shift_id FROM s) GROUP BY 1",
        50,
    )
    assert "LIMIT 50" in sql
    assert guard_sql("SELECT node_id FROM nodes UNION SELECT node_id FROM shifts", 10).endswith("LIMIT 10")

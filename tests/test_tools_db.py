"""Tool tests against the ingested database (skipped when it is not available)."""

import json
from collections.abc import Callable

import psycopg
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api.main import app
from app.db import connect_readonly
from app.tools.forecast import forecast_crossing
from app.tools.regulations import search_regulations
from app.tools.sensor_db import extract_sql, query_sensor_db
from tests.conftest import FakeLLM

pytestmark = pytest.mark.usefixtures("require_db")


def _call(tool, args: dict):  # returns the ToolMessage (content + artifact)
    return tool.invoke({"type": "tool_call", "id": "1", "name": tool.name, "args": args})


def test_extract_sql_handles_fences_and_prefix() -> None:
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("SQL: SELECT 2") == "SELECT 2"


def test_query_sensor_db_runs_generated_sql(fake_llm: Callable[..., FakeLLM]) -> None:
    fake_llm(replies=[AIMessage("```sql\nSELECT count(*) AS n FROM shifts WHERE node_id = 7\n```")])
    msg = _call(query_sensor_db, {"question": "How many shifts did node 7 record?"})
    out = json.loads(msg.content)
    assert out["rows"] == [[25]]
    assert out["sql"].endswith("LIMIT 200")
    assert msg.artifact == [{"type": "sql", "sql": out["sql"], "row_count": 1}]


def test_query_sensor_db_self_corrects_after_rejection(fake_llm: Callable[..., FakeLLM]) -> None:
    llm = fake_llm(replies=[AIMessage("DELETE FROM shifts"), AIMessage("SELECT count(*) FROM nodes")])
    out = json.loads(_call(query_sensor_db, {"question": "How many nodes?"}).content)
    assert out["rows"] == [[10]]
    assert "only SELECT" in str(llm.calls[-1][-1].content)


def test_query_sensor_db_gives_up_after_two_failures(fake_llm: Callable[..., FakeLLM]) -> None:
    fake_llm(replies=[AIMessage("DROP TABLE nodes"), AIMessage("SELECT * FROM no_such_table")])
    out = json.loads(_call(query_sensor_db, {"question": "break things"}).content)
    assert "error" in out


def test_readonly_role_cannot_write_even_if_guard_is_bypassed() -> None:
    with connect_readonly() as conn, pytest.raises(psycopg.Error):
        conn.execute("DELETE FROM nodes")


def test_readonly_role_has_statement_timeout() -> None:
    with connect_readonly() as conn, pytest.raises(psycopg.errors.QueryCanceled):
        conn.execute("SELECT pg_sleep(30)")


def test_search_regulations_returns_doc_and_page() -> None:
    msg = _call(search_regulations, {"query": "minimum oxygen percentage carbon dioxide in mine air"})
    chunks = json.loads(msg.content)
    assert len(chunks) == 5
    assert any(c["source"] == "coal_mines_regulations_2017.pdf" and c["page"] == 86 for c in chunks)
    assert all(c["type"] == "document" for c in msg.artifact)


def test_forecast_on_methane_leak_shift() -> None:
    # shift 103 (node 4) is a methane leak; minute 200 is before/around the leak
    out = json.loads(_call(forecast_crossing, {"node_id": 4, "gas": "CH4", "shift_id": 103}).content)
    assert out["shift_id"] == 103 and out["gas"] == "CH4"
    assert out["status"] in {"will_cross", "not_expected", "already_exceeded", "insufficient_data"}


def test_forecast_rejects_bad_node() -> None:
    with pytest.raises(ValueError):
        forecast_crossing.invoke({"node_id": 42, "gas": "CH4"})


def test_series_endpoint_defaults_to_latest_shift() -> None:
    r = TestClient(app).get("/sensors/7/series", params={"gas": "CH4"})
    assert r.status_code == 200
    body = r.json()
    assert body["limit"] == 1.25 and len(body["points"]) == 480


def test_series_endpoint_validates_input() -> None:
    client = TestClient(app)
    assert client.get("/sensors/7/series", params={"gas": "XX"}).status_code == 422
    assert client.get("/sensors/99/series", params={"gas": "CH4"}).status_code == 404


def test_missing_and_invalid_readings_are_null_not_nan() -> None:
    with connect_readonly() as conn:
        nan, null = conn.execute(
            "SELECT count(*) FILTER (WHERE value = 'NaN'), count(*) FILTER (WHERE value IS NULL) FROM readings"
        ).fetchone()
    assert nan == 0 and null > 0

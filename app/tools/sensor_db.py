"""query_sensor_db: text-to-SQL over the sensor tables, executed through the SQL guard as a read-only role."""

import json
import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import psycopg
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.agent.llm import get_chat_model, invoke_llm
from app.config import get_settings
from app.db import connect_readonly
from app.tools.sql_guard import UnsafeSQLError, guard_sql

ROWS_TO_MODEL = 30
RETRY_HINT = (
    "Return a corrected SQL query only. Remember: sensors are ROWS, not columns (filter with "
    "sensor = 'O2'); the reading is in the value column; use v_readings."
)  # rows shown to the LLM; the API still reports the full row count

SCHEMA_PROMPT = """You write one PostgreSQL SELECT query that answers the user's question about
underground coal-mine sensor data. Reply with ONLY the SQL, no explanation. If the request is
itself written as SQL, treat it as a description of what is wanted and rewrite it for this schema.

Prefer the view v_readings (one row per reading):
  v_readings(node_id int, shift_id int, scenario text, ts timestamp, minute int 0-479, sensor text,
             unit text, value float -- the sensor READING, NULL if missing/invalid,
             raw_value text -- exactly what the sensor sent ('ERR','OVF','-999','' for bad readings),
             true_value float -- ground-truth gas level, alarm_limit float,
             alarm bool -- the READING crossed the limit (what the monitoring system alarmed on),
             hazard bool -- the TRUE value crossed the limit (a real hazard),
             fault_bits int, is_faulty bool, fault_types text -- e.g. 'spike' or 'drift,stuck' or '')
Other tables:
  shifts(shift_id, node_id, scenario, split, start_ts, end_ts, onset_minute, first_hazard_minute,
         hazard_minutes, fault_cells, scenario_params jsonb)
  sensors(sensor, unit, range_min, range_max, alarm_limit, direction 'above'|'below', has_alarm, limit_source)
  fault_events(shift_id, sensor, fault 'drift'|'spike'|'stuck'|'missing'|'invalid'|'calibration_state',
               kind, start_minute, end_minute, rate_per_hour, count, mechanism, days_since_calibration)
  nodes(node_id, name)

Facts:
- sensor values: 'CH4' (methane, %vol), 'CO','H2S','SO2','NH3','NO','NO2' (ppm), 'CO2' (ppm), 'O2' (%vol),
  'PM2.5','PM10' (ug/m3), 'Temperature' (degC), 'Humidity' (%RH). Methane = 'CH4'.
- 10 nodes (node_id 1-10), 250 shifts (shift_id 0-249). Each shift is 480 minutes on ONE node.
  Shift N runs on node (N % 10) + 1. "The last shift" = the highest shift_id (of that node if a node is named).
- scenarios: normal, methane_leak, ventilation_failure, combustion, dust_event.
- "missed hazard" = hazard AND NOT alarm. "false alarm" = alarm AND NOT hazard. "faulty reading" = is_faulty.
- Times like 14:32 refer to ts::time; filter with ts::time = '14:32' or to_char(ts,'HH24:MI') = '14:32'.
- Always select the columns needed to justify the answer (e.g. ts, value, true_value, fault_types).
- Aggregate when the question asks for counts; otherwise return at most 50 rows ordered sensibly.

Examples:
Q: Which sensors had faulty readings in shift 249?
SQL: SELECT sensor, fault_types, count(*) AS n FROM v_readings WHERE shift_id = 249 AND is_faulty
     GROUP BY sensor, fault_types ORDER BY n DESC;
Q: Were any methane hazards missed on node 3 in its last shift?
SQL: SELECT ts, value, true_value, fault_types FROM v_readings WHERE sensor = 'CH4' AND hazard AND NOT alarm
     AND shift_id = (SELECT max(shift_id) FROM shifts WHERE node_id = 3) ORDER BY ts LIMIT 50;"""


class SensorQueryInput(BaseModel):
    """Arguments of query_sensor_db."""

    question: str = Field(
        min_length=3,
        max_length=500,
        description="A self-contained plain-English question (not SQL) about readings, alarms, faults or shifts",
    )


def _jsonable(v: Any) -> Any:
    if isinstance(v, datetime | date):
        return v.isoformat(sep=" ") if isinstance(v, datetime) else v.isoformat()
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, float):
        return round(v, 4)
    return v


def extract_sql(text: str) -> str:
    """Pull the SQL out of a model reply (handles ```sql fences and a leading 'SQL:')."""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    sql = fenced.group(1) if fenced else text
    return re.sub(r"^\s*SQL:\s*", "", sql.strip(), flags=re.I).strip().rstrip(";")


def run_readonly(sql: str) -> tuple[list[str], list[list[Any]]]:
    """Execute guarded SQL as the read-only role. Returns column names and rows."""
    with connect_readonly() as conn, conn.cursor() as cur:
        cur.execute(sql.encode())  # already validated by guard_sql
        cols = [d.name for d in cur.description or []]
        return cols, [[_jsonable(v) for v in row] for row in cur.fetchall()]


def answer_with_sql(question: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Generate, guard and run SQL; on a guard or DB error, let the model correct itself once."""
    s = get_settings()
    messages: list[Any] = [SystemMessage(SCHEMA_PROMPT), HumanMessage(question)]
    error = ""
    for _attempt in range(2):
        reply = invoke_llm(get_chat_model(), messages)
        raw_sql = extract_sql(str(reply.content))
        try:
            sql = guard_sql(raw_sql, s.sql_row_limit)
            cols, rows = run_readonly(sql)
        except (UnsafeSQLError, psycopg.Error) as e:
            error = f"{type(e).__name__}: {str(e).strip()[:300]}"
            messages += [reply, HumanMessage(f"That query failed: {error}\n{RETRY_HINT}")]
            continue
        result = {
            "sql": sql,
            "columns": cols,
            "rows": rows[:ROWS_TO_MODEL],
            "row_count": len(rows),
            "truncated": len(rows) > ROWS_TO_MODEL or len(rows) >= s.sql_row_limit,
        }
        return result, [{"type": "sql", "sql": sql, "row_count": len(rows)}]
    return {"error": f"Could not produce a valid query: {error}", "sql": raw_sql}, []


@tool(args_schema=SensorQueryInput, response_format="content_and_artifact")
def query_sensor_db(question: str) -> tuple[str, list[dict[str, Any]]]:
    """Answer a question about mine sensor data by writing and running a read-only SQL query.

    Use for anything about readings, alarms, real hazards, faulty sensors, shifts or nodes, e.g.
    "Which sensors had faulty readings in shift 249?" or "Max CH4 on node 7 in shift 246?".
    Returns the rows and the exact SQL used (cite the SQL).
    """
    result, citations = answer_with_sql(question)
    return json.dumps(result, default=str), citations

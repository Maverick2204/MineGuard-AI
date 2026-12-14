"""forecast_crossing: fit a linear or exponential trend to recent valid readings and estimate time-to-limit."""

import json
import math
from datetime import timedelta
from typing import Any, Literal

import numpy as np
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.db import connect_readonly

ForecastGas = Literal["CH4", "CO", "CO2", "O2", "H2S", "SO2", "NH3", "NO", "NO2", "PM2.5", "PM10"]
MIN_POINTS = 10
HORIZON_MIN = 480  # do not extrapolate further than one shift


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def fit_forecast(t: np.ndarray, y: np.ndarray, limit: float, direction: str = "above") -> dict[str, Any]:
    """Fit linear and exponential trends to (t minutes, y values); predict when y crosses ``limit``.

    Returns the chosen model, slope, R², current fitted value, minutes until crossing (or None) and a
    plain-language confidence note. Pure function: no I/O, unit tested.
    """
    if len(t) < MIN_POINTS:
        return {
            "status": "insufficient_data",
            "points": len(t),
            "note": f"Need at least {MIN_POINTS} valid readings, got {len(t)}.",
        }
    t = t.astype(float)
    y = y.astype(float)
    t_now = float(t[-1])
    above = direction == "above"

    # Linear: y = slope*t + intercept. Exponential: y = exp(log_a + rate*t), fitted on log(y).
    slope, intercept = (float(v) for v in np.polyfit(t, y, 1))
    name, r2, trend = "linear", _r2(y, slope * t + intercept), slope
    current = slope * t_now + intercept
    cross_t = (limit - intercept) / slope if slope else math.inf
    if np.all(y > 0):
        rate, log_a = (float(v) for v in np.polyfit(t, np.log(y), 1))
        r2_exp = _r2(y, np.exp(log_a + rate * t))
        if r2_exp > r2:
            name, r2, trend = "exponential", r2_exp, rate
            current = math.exp(log_a + rate * t_now)
            cross_t = (math.log(limit) - log_a) / rate if rate else math.inf
    last = float(y[-1])

    eta: float | None
    if (last >= limit) if above else (last <= limit):
        status, eta = "already_exceeded", 0.0
    else:
        towards = trend > 0 if above else trend < 0
        eta = cross_t - t_now if towards else None
        status = "will_cross" if eta is not None and 0 <= eta <= HORIZON_MIN else "not_expected"
        if status == "not_expected":
            eta = None

    confidence = "high" if r2 >= 0.8 and len(t) >= 30 else "medium" if r2 >= 0.5 else "low"
    note = (
        f"{name} fit on {len(t)} readings, R²={r2:.2f} ({confidence} confidence). "
        "Extrapolation assumes the recent trend continues; a change in ventilation or a sensor "
        "fault would invalidate it."
    )
    per = "per minute" if name == "linear" else "relative growth rate per minute"
    return {
        "status": status,
        "model": name,
        "slope": round(trend, 6),
        "slope_unit": per,
        "r2": round(r2, 3),
        "confidence": confidence,
        "last_reading": round(last, 4),
        "fitted_now": round(current, 4),
        "limit": limit,
        "minutes_to_limit": None if eta is None else round(eta, 1),
        "points": len(t),
        "note": note,
    }


class ForecastInput(BaseModel):
    """Arguments of forecast_crossing."""

    node_id: int = Field(ge=1, le=10, description="Monitoring node 1-10")
    gas: ForecastGas = Field(description="Sensor code, e.g. CH4 or CO")
    shift_id: int | None = Field(
        default=None, ge=0, le=249, description="Shift to analyse; default = that node's most recent shift"
    )
    as_of_minute: int | None = Field(
        default=None, ge=0, le=479, description="Treat this minute of the shift as 'now'; default = end of shift"
    )
    window_minutes: int = Field(default=60, ge=10, le=480, description="How many recent minutes to fit")


def load_series(node_id: int, gas: str, shift_id: int | None, as_of: int | None, window: int) -> dict[str, Any]:
    """Recent non-faulty readings for one node/sensor, plus the sensor limit and shift start time."""
    with connect_readonly() as conn:
        shift = conn.execute(
            "SELECT shift_id, start_ts FROM shifts WHERE node_id = %s AND (%s::int IS NULL OR shift_id = %s) "
            "ORDER BY shift_id DESC LIMIT 1",
            (node_id, shift_id, shift_id),
        ).fetchone()
        if shift is None:
            return {}
        sensor = conn.execute("SELECT alarm_limit, direction, unit FROM sensors WHERE sensor = %s", (gas,)).fetchone()
        end = 479 if as_of is None else as_of
        window_rows = conn.execute(
            "SELECT minute, value, fault_bits FROM readings WHERE shift_id = %s AND sensor = %s "
            "AND minute BETWEEN %s AND %s ORDER BY minute",
            (shift[0], gas, end - window + 1, end),
        ).fetchall()
    # Labelled faulty/missing readings are excluded (in production a fault detector would flag them).
    rows = [(m, v) for m, v, bits in window_rows if v is not None and bits == 0]
    assert sensor is not None, f"unknown sensor {gas}"
    return {
        "shift_id": shift[0],
        "start_ts": shift[1],
        "limit": sensor[0],
        "direction": sensor[1],
        "unit": sensor[2],
        "end_minute": end,
        "rows": rows,
        "excluded": len(window_rows) - len(rows),
    }


@tool(args_schema=ForecastInput, response_format="content_and_artifact")
def forecast_crossing(
    node_id: int,
    gas: ForecastGas,
    shift_id: int | None = None,
    as_of_minute: int | None = None,
    window_minutes: int = 60,
) -> tuple[str, list[dict[str, Any]]]:
    """Estimate whether and when a gas on a node will cross its alarm limit, from the recent trend.

    Fits linear and exponential trends to the last `window_minutes` of valid (non-faulty) readings
    and returns minutes-to-limit, the predicted time, R² and a confidence note.
    """
    data = load_series(node_id, gas, shift_id, as_of_minute, window_minutes)
    if not data:
        return json.dumps({"error": f"no shift found for node {node_id}"}), []
    t = np.array([r[0] for r in data["rows"]])
    y = np.array([r[1] for r in data["rows"]])
    result = fit_forecast(t, y, data["limit"], data["direction"])
    start, end = data["start_ts"], data["end_minute"]
    if result.get("minutes_to_limit") is not None:
        result["predicted_crossing_ts"] = str(start + timedelta(minutes=end + result["minutes_to_limit"]))
    result |= {
        "node_id": node_id,
        "gas": gas,
        "unit": data["unit"],
        "shift_id": data["shift_id"],
        "as_of_ts": str(start + timedelta(minutes=end)),
        "window_minutes": window_minutes,
        "excluded_faulty_or_missing": data["excluded"],
    }
    citation = {
        "type": "series",
        "node_id": node_id,
        "sensor": gas,
        "shift_id": data["shift_id"],
        "from": str(start + timedelta(minutes=end - window_minutes + 1)),
        "to": str(start + timedelta(minutes=end)),
        "sql": f"SELECT minute, value FROM readings WHERE shift_id = {data['shift_id']} AND sensor = '{gas}' "
        f"AND minute BETWEEN {end - window_minutes + 1} AND {end} AND fault_bits = 0",
    }
    return json.dumps(result, default=str), [citation]

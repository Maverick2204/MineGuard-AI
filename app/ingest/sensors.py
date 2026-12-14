"""Load CoalMineSim benchmark CSVs into the normalised sensor tables.

Idempotent: everything is reloaded inside one transaction (TRUNCATE + COPY), and the load is
skipped when the database already holds exactly the rows the CSVs describe.

CoalMineSim has no notion of a physical node: each episode is one 8-hour shift recorded by one
sensor array. We assign episodes to 10 monitoring nodes round-robin (``node = episode % 10 + 1``)
so questions like "node 7, shift 16" are meaningful; shift_id keeps the CoalMineSim episode_id.
"""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.config import get_settings
from app.db import connect, setup_database

log = logging.getLogger(__name__)

N_NODES = 10
INVALID_TOKENS = {"", "ERR", "OVF", "-999"}


def node_for_episode(episode_id: int) -> int:
    """Round-robin mapping from CoalMineSim episode to monitoring node (1..10)."""
    return episode_id % N_NODES + 1


def parse_reading(raw: str) -> float | None:
    """Parse one raw sensor token; missing and invalid tokens (ERR, OVF, -999, blank) become None."""
    raw = raw.strip()
    if raw in INVALID_TOKENS:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def load_sensor_config(data_dir: Path) -> dict[str, dict[str, Any]]:
    """Sensor definitions (unit, range, limit, source): CoalMineSim's config/v2/features.json."""
    features: dict[str, dict[str, Any]] = json.loads((data_dir / "sensors.json").read_text())
    features.pop("_comment", None)
    return features


def build_readings(data_dir: Path, sensors: list[str]) -> pd.DataFrame:
    """Join noisy readings, true values, fault bits and hazard labels into long format."""
    keys = ["episode_id", "minute", "timestamp"]
    noisy = pd.read_csv(data_dir / "noisy.csv.gz", dtype={s: str for s in sensors}, keep_default_na=False)
    clean = pd.read_csv(data_dir / "clean.csv.gz")
    faults = pd.read_csv(data_dir / "faults.csv.gz")
    labels = pd.read_csv(data_dir / "labels.csv.gz", keep_default_na=False)

    def melt(df: pd.DataFrame, name: str) -> pd.DataFrame:
        return df.melt(id_vars=keys, value_vars=sensors, var_name="sensor", value_name=name)

    hazard_cols = {f"hazard_{s}": s for s in sensors if f"hazard_{s}" in labels}
    hz = labels[keys + list(hazard_cols)].rename(columns=hazard_cols)
    for s in sensors:  # sensors without an alarm (Humidity) never have a hazard
        hz[s] = hz[s].astype(str).eq("True") if s in hz else False

    out = melt(noisy, "raw_value")
    out["true_value"] = melt(clean, "v")["v"].to_numpy()
    out["fault_bits"] = melt(faults, "v")["v"].to_numpy()
    out["hazard"] = melt(hz, "v")["v"].to_numpy()
    # object dtype keeps None (-> SQL NULL); a float column would turn it into NaN
    out["value"] = pd.Series([parse_reading(x) for x in out["raw_value"]], index=out.index, dtype=object)
    return out


def _none_if_nan(v: Any) -> Any:
    return None if isinstance(v, float) and np.isnan(v) else v


def ingest_sensors(data_dir: Path | None = None, force: bool = False) -> dict[str, int]:
    """Create schema and load the benchmark. Returns row counts per table."""
    data_dir = data_dir or get_settings().data_dir
    setup_database()
    features = load_sensor_config(data_dir)
    sensors = list(features)
    episodes = pd.read_csv(data_dir / "episodes.csv.gz")
    expected_readings = len(episodes) * 480 * len(sensors)

    with connect(autocommit=False) as conn:
        have = conn.execute("SELECT count(*) FROM readings").fetchone()
        if not force and have and have[0] == expected_readings:
            log.info("sensor data already loaded (%d readings), skipping", have[0])
            return {"readings": have[0], "skipped": 1}

        readings = build_readings(data_dir, sensors)
        events = pd.read_csv(data_dir / "fault_events.csv.gz")
        starts = readings[readings["minute"] == 0].groupby("episode_id")["timestamp"].first()
        ends = readings.groupby("episode_id")["timestamp"].max()

        conn.execute("TRUNCATE readings, fault_events, shifts, sensors, nodes CASCADE")
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO nodes VALUES (%s, %s)",
                [(n, f"Node {n}") for n in range(1, N_NODES + 1)],
            )
            cur.executemany(
                "INSERT INTO sensors VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        s,
                        f["unit"],
                        f["range"][0],
                        f["range"][1],
                        f["limit"],
                        f["direction"],
                        f["alarm"],
                        f.get("hazard_metric"),
                        f["limit_source"],
                    )
                    for s, f in features.items()
                ],
            )
            cur.executemany(
                "INSERT INTO shifts VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        int(e["episode_id"]),
                        node_for_episode(int(e["episode_id"])),
                        e["scenario"],
                        e["split"],
                        starts[e["episode_id"]],
                        ends[e["episode_id"]],
                        _none_if_nan(e["onset_minute"]),
                        _none_if_nan(e["first_hazard_minute"]),
                        int(e["hazard_minutes"]),
                        int(e["fault_cells"]),
                        e["scenario_params"],  # already a JSON object string
                    )
                    for e in episodes.to_dict("records")
                ],
            )
            with cur.copy(
                "COPY readings (shift_id, minute, ts, sensor, raw_value, value, true_value, fault_bits, hazard)"
                " FROM STDIN"
            ) as copy:
                cols = [
                    "episode_id",
                    "minute",
                    "timestamp",
                    "sensor",
                    "raw_value",
                    "value",
                    "true_value",
                    "fault_bits",
                    "hazard",
                ]
                for row in readings[cols].itertuples(index=False, name=None):
                    copy.write_row(row)
            ev_cols = [
                "episode_id",
                "sensor",
                "fault",
                "kind",
                "start",
                "end",
                "rate_per_hour",
                "count",
                "mechanism",
                "days_since_calibration",
                "offset",
                "gain",
            ]
            cur.executemany(
                "INSERT INTO fault_events (shift_id, sensor, fault, kind, start_minute, end_minute,"
                " rate_per_hour, count, mechanism, days_since_calibration, calib_offset, calib_gain)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [tuple(_none_if_nan(v) for v in row) for row in events[ev_cols].itertuples(index=False)],
            )
        conn.execute("ANALYZE")
        conn.commit()

    counts = {
        "nodes": N_NODES,
        "sensors": len(sensors),
        "shifts": len(episodes),
        "readings": len(readings),
        "fault_events": len(events),
    }
    log.info("sensor ingestion done: %s", counts)
    return counts

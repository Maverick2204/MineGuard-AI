-- MineGuard AI sensor schema. Idempotent: safe to run on every start.
CREATE EXTENSION IF NOT EXISTS vector;

-- A monitoring node = one fixed sensor array (13 channels) in the mine.
CREATE TABLE IF NOT EXISTS nodes (
    node_id     smallint PRIMARY KEY,
    name        text NOT NULL
);

-- One sensor channel type with its alarm limit and the document the limit comes from.
CREATE TABLE IF NOT EXISTS sensors (
    sensor        text PRIMARY KEY,           -- 'CH4', 'CO', ... as in CoalMineSim
    unit          text NOT NULL,
    range_min     double precision NOT NULL,
    range_max     double precision NOT NULL,
    alarm_limit   double precision NOT NULL,
    direction     text NOT NULL CHECK (direction IN ('above', 'below')),
    has_alarm     boolean NOT NULL,
    hazard_metric text,                       -- 'wet_bulb' for Temperature, else NULL (raw reading)
    limit_source  text NOT NULL
);

-- One 8-hour shift recorded by one node (= one CoalMineSim episode).
CREATE TABLE IF NOT EXISTS shifts (
    shift_id            integer PRIMARY KEY,  -- = CoalMineSim episode_id
    node_id             smallint NOT NULL REFERENCES nodes,
    scenario            text NOT NULL,        -- normal | methane_leak | ventilation_failure | combustion | dust_event
    split               text NOT NULL,
    start_ts            timestamp NOT NULL,
    end_ts              timestamp NOT NULL,
    onset_minute        integer,              -- minute the hazard scenario starts (NULL for normal)
    first_hazard_minute integer,              -- first minute any TRUE value broke a limit
    hazard_minutes      integer NOT NULL,
    fault_cells         integer NOT NULL,     -- number of faulty readings in the shift
    scenario_params     jsonb NOT NULL
);

-- One reading per shift, minute and sensor (long format: easy to filter by sensor in SQL).
CREATE TABLE IF NOT EXISTS readings (
    shift_id    integer NOT NULL REFERENCES shifts,
    minute      smallint NOT NULL,
    ts          timestamp NOT NULL,
    sensor      text NOT NULL REFERENCES sensors,
    raw_value   text,                         -- exactly what the sensor sent: number, '', 'ERR', 'OVF', '-999'
    value       double precision,             -- parsed reading; NULL when missing or invalid
    true_value  double precision NOT NULL,    -- ground truth from the simulator
    fault_bits  smallint NOT NULL,            -- 1 drift, 2 spike, 4 stuck, 8 missing, 16 invalid
    hazard      boolean NOT NULL,             -- TRUE value broke this sensor's limit (ground truth)
    PRIMARY KEY (shift_id, sensor, minute)
);
CREATE INDEX IF NOT EXISTS readings_sensor_ts ON readings (sensor, ts);

-- Fault events injected by the simulator, plus each sensor's calibration state per shift.
CREATE TABLE IF NOT EXISTS fault_events (
    id                     serial PRIMARY KEY,
    shift_id               integer NOT NULL REFERENCES shifts,
    sensor                 text NOT NULL REFERENCES sensors,
    fault                  text NOT NULL,     -- drift | spike | stuck | missing | invalid | calibration_state
    kind                   text,              -- drift: 'gain' (sensitivity loss) or 'offset'
    start_minute           integer,
    end_minute             integer,
    rate_per_hour          double precision,
    count                  integer,
    mechanism              text,
    days_since_calibration double precision,
    calib_offset           double precision,
    calib_gain             double precision
);
CREATE INDEX IF NOT EXISTS fault_events_shift ON fault_events (shift_id, sensor);

-- Semantic layer for text-to-SQL: one row per reading with node, alarm and fault flags resolved.
CREATE OR REPLACE VIEW v_readings AS
SELECT s.node_id,
       r.shift_id,
       s.scenario,
       r.ts,
       r.minute,
       r.sensor,
       se.unit,
       r.value,
       r.raw_value,
       r.true_value,
       se.alarm_limit,
       -- alarm = what the monitoring system saw: the READING crossed the limit
       CASE WHEN NOT se.has_alarm OR se.hazard_metric IS NOT NULL OR r.value IS NULL THEN false
            WHEN se.direction = 'above' THEN r.value >= se.alarm_limit
            ELSE r.value <= se.alarm_limit END AS alarm,
       r.hazard,
       r.fault_bits,
       r.fault_bits <> 0 AS is_faulty,
       concat_ws(',',
           CASE WHEN r.fault_bits & 1 > 0 THEN 'drift' END,
           CASE WHEN r.fault_bits & 2 > 0 THEN 'spike' END,
           CASE WHEN r.fault_bits & 4 > 0 THEN 'stuck' END,
           CASE WHEN r.fault_bits & 8 > 0 THEN 'missing' END,
           CASE WHEN r.fault_bits & 16 > 0 THEN 'invalid' END) AS fault_types
FROM readings r
JOIN shifts s USING (shift_id)
JOIN sensors se USING (sensor);

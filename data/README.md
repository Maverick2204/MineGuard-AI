# Sensor data

Generated with [CoalMineSim](https://github.com/pravin-y-pawar/CoalMineSim) v2.5.0, default settings:

```bash
python generate_benchmark.py      # seed 42, 50 shifts x 5 scenarios, 480 one-minute steps
```

`manifest.json` records the exact settings. `sensors.json` is the simulator's `config/v2/features.json`
(units, ranges, alarm limits and their sources). The CSVs are gzipped; pandas reads them directly.
Generated benchmark data is licensed CC BY 4.0 by the CoalMineSim authors (P. Y. Pawar, N. Narang, K. R. Anupama).

| File | Rows | Content |
|---|---|---|
| `noisy.csv.gz` | 120,000 | sensor readings per shift-minute (numbers, blanks, `ERR`, `OVF`, `-999`) |
| `clean.csv.gz` | 120,000 | true values |
| `faults.csv.gz` | 120,000 | fault bits per reading: 1 drift, 2 spike, 4 stuck, 8 missing, 16 invalid |
| `labels.csv.gz` | 120,000 | hazard per minute and which limits the true values broke |
| `episodes.csv.gz` | 250 | one row per shift: scenario, onset, hazard minutes, parameters |
| `fault_events.csv.gz` | 10,163 | injected fault events and per-shift calibration state |

**Mapping to the mine model.** CoalMineSim has no physical node: each episode is one 8-hour shift
recorded by one 13-sensor array. Ingestion assigns episode `N` to node `N % 10 + 1`, giving 10 nodes
with 25 shifts each, and keeps `shift_id = episode_id`. Episodes are generated in scenario blocks
(0-49 normal, 50-99 ventilation failure, 100-149 methane leak, 150-199 combustion, 200-249 dust event),
so each node sees every scenario, and every node's most recent shifts are dust events.

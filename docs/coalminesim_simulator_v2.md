# Coal Mine Sensor Simulator — v2

v2 turns the simulator into a **labelled benchmark**: for every minute of every
episode you get the true air conditions, what faulty sensors would report,
exactly which faults were injected, and whether the mine was really in danger.

The original v1 code (`batch_generator.py`, `stream_to_csv.py`, `src/*.py`,
`config/*.json`) is untouched and still works. v2 lives in `src/v2/` and
`config/v2/`.

## Quick start

```bash
pip install -e ".[dev]"
python generate_benchmark.py                    # 250 episodes (5 scenarios x 50), ~10 s
python experiments/plot_examples.py             # example figures -> results/
python experiments/realism_check.py             # v1 vs v2 statistics -> results/
python -m pytest -q tests                       # 20 sanity checks
```

## How an episode is built

```
true value  = slowly varying ambient level     (mean-reverting random walk per sensor)
            + day/night cycle                  (temperature, humidity)
            + scenario effect after onset      (leak, fire, ventilation loss, dust)
            -> cross-sensor rules              (PM2.5 follows PM10, O2 diluted by CH4/CO2, ...)

sensor output = true value x (1 + gain error) + offset error + noise  (always on, not a "fault":
                datasheet accuracy + ageing since last calibration, 0-31 days)
              + drift (offset; for catalytic CH4: sensitivity loss = poisoning)
              + spike (one-minute jump)
              -> clipped to sensor range -> rounded to sensor resolution
              -> stuck (frozen value) -> missing (blank) -> invalid ("ERR", "-999", "OVF")
```

Each episode is an 8-hour shift by default. It is **normal until a random onset
(25-50% into the shift)**, then the scenario starts. Scenario strength is drawn
at random per episode from ranges in `config/v2/scenarios.json`, so no two
leaks look the same and some never reach the alarm limit.

## Output files (`data/benchmark/v2/`)

| File | One row per | What it holds |
|---|---|---|
| `clean.csv` | episode-minute | true values for 13 sensors |
| `noisy.csv` | episode-minute | sensor output (blank = missing, text = invalid) |
| `faults.csv` | episode-minute | fault bits per sensor: **1 drift, 2 spike, 4 stuck, 8 missing, 16 invalid**, 0 = clean. Bits add up (5 = drift + stuck) |
| `labels.csv` | episode-minute | `scenario_active`, `hazard` (true value beyond a limit), `sensors_over_limit`, `hazard_<sensor>` |
| `episodes.csv` | episode | scenario, onset, first hazard minute, **train/val/test split**, seed, drawn scenario parameters |
| `fault_events.csv` | fault event | sensor, type, start, end, drift rate |
| `manifest.json` | — | command, git commit, full config snapshot |

All tables share `episode_id`, `minute`, `timestamp`.

## Changing fault severity

```bash
python generate_benchmark.py --fault-scale 0   --out data/sweeps/none        # no faults
python generate_benchmark.py --fault-scale 2   --out data/sweeps/all_x2      # faults twice as often
python generate_benchmark.py --only-fault stuck --fault-scale 4 --out data/sweeps/stuck_x4
```

Two properties make these sweeps fair:

* **Same seed -> same true data**, whatever the fault settings. Every sweep is
  compared on identical underlying conditions.
* **Each sensor and fault type has its own random stream.** Turning one fault
  type on or off never moves the others, and raising `--fault-scale` *adds*
  spikes/invalid readings on top of the existing ones instead of reshuffling them.

`--fault-scale` multiplies how *often* each fault occurs. Fault *sizes* are set
in `config/v2/faults.json` as fractions of each sensor's alarm margin
(|limit − normal level|), so one setting means the same for methane and for CO.

## Live stream

```bash
python stream_v2.py --scenario random --interval 1.0 --with-truth
```

Replays episodes one row per tick into `data/stream/v2_stream.csv`; with
`--with-truth`, a matching `.truth.csv` holds the true values, fault bits and
hazard labels so a live pipeline can be scored afterwards.

## Config files (`config/v2/`)

| File | Set here |
|---|---|
| `features.json` | sensor range, alarm limit and direction (O2 alarms *below* 19%; temperature alarms on *wet-bulb* 33.5 °C), source of each limit, normal level, spread |
| `faults.json` | per sensor: noise/resolution, calibration accuracy, ageing drift (from datasheets); fault probabilities and sizes |
| `scenarios.json` | scenario strengths as `[low, high]` ranges drawn per episode |
| `correlations.json` | cross-sensor rules, O2 dilution |

Missing-data mechanisms: **MCAR** fixed probability; **MAR** more likely when
another sensor (e.g. Temperature) is far from normal; **MNAR** more likely when
the sensor's own true value is far from normal (e.g. near saturation).
"Far from normal" = distance from the normal level as a fraction of the alarm margin.

## Realism check against real data

Download a real recording (e.g. Mendeley *Methane — Underground Coal Mine Sensor
Dataset*) and run:

```bash
python experiments/realism_check.py --real methane_normal.csv --column MM263 \
       --resample-minutes 1 --match-resolution 0.1 --plot
```

Date/time split into year..second columns (Mendeley format) is read automatically.
It compares mean, spread, minute-to-minute correlation, roughness and share of
time over the limit for v1, v2 and the real data (`results/realism_CH4.csv`).

## Sources

Every limit and sensor parameter is traced in [docs/sources.md](docs/sources.md):
alarm limits from CMR 2017 Reg. 153 (CH4, O2, CO2, wet-bulb temperature),
NIOSH/OSHA (other gases) and India NAAQS 2009 (PM); sensor noise, accuracy and
drift from datasheets (Winsen ZC01, Alphasense, Senseair S8, Sensirion SPS30/SHT31).
Values with no published figure are marked ASSUMED there and in `faults.json`.

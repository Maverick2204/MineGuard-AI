# Sources for limits and sensor parameters

Every value in `config/v2/features.json` and `config/v2/faults.json` traces to a
row here. Values marked **ASSUMED** have no published figure; state them as
assumptions in the paper. Fault frequencies are covered by the severity sweeps.

## Alarm limits

| Sensor | Limit | Source | Notes |
|---|---|---|---|
| CH4 | 1.25 %vol | Coal Mines Regulations 2017, Reg. 153(2)(c) | ≤1.25% in any place; ≤0.75% in the general body of district return air. Reg. 166 sets detection/withdrawal practice |
| O2 | ≥19 %vol | CMR 2017, Reg. 153(2)(b) | |
| CO2 | 0.5 %vol (5000 ppm) | CMR 2017, Reg. 153(2)(b) | |
| Temperature | wet bulb 33.5 °C | CMR 2017, Reg. 153(2)(d) | Air speed ≥1 m/s required above 30.5 °C wet bulb. Wet bulb computed from T and RH (Stull 2011) |
| CO | 50 ppm | OSHA PEL TWA (NIOSH REL TWA 35 ppm, ceiling 200 ppm) | CMR 153(2)(b) gives no number for "other noxious gases" |
| H2S | 10 ppm | NIOSH REL ceiling (10 min) | OSHA PEL ceiling 20 ppm |
| SO2 | 2 ppm | NIOSH REL TWA (STEL 5 ppm) | OSHA PEL 5 ppm |
| NO | 25 ppm | NIOSH REL = OSHA PEL TWA | |
| NO2 | 5 ppm | OSHA PEL ceiling | Stricter alternative: NIOSH REL STEL 1 ppm. v1's 3 ppm matched neither |
| NH3 | 25 ppm | NIOSH REL TWA (STEL 35 ppm) | OSHA PEL 50 ppm |
| PM2.5 | 60 µg/m³ | India NAAQS 2009, 24-h | Ambient-air standard, not a mine rule |
| PM10 | 100 µg/m³ | India NAAQS 2009, 24-h | Ambient-air standard, not a mine rule |

Caveats for the paper:
* Using 8-h exposure limits (TWA) as minute-by-minute alarm thresholds is a
  conservative simplification; say so.
* For CO, H2S, SO2, NO, NO2 and NH3 the Indian regulation gives no number. If a
  DGMS circular gives one, it should replace the NIOSH/OSHA value.
* Indian mines regulate *respirable dust* (mg/m³), not PM2.5/PM10. Either keep
  the NAAQS values and state that, or replace PM with a respirable-dust channel.

## Sensor parameters (datasheets)

| Sensor | Device used as reference | Noise | Calibration error (accuracy) | Ageing | Response t90 |
|---|---|---|---|---|---|
| CH4 | Winsen ZC01 catalytic mine module | **ASSUMED** 0.02 %vol | ±0.1 %vol (alarm error, 0.5–1.0%) | zero drift ≤0.1 %vol/week | ≤20 s |
| CO | Alphasense CO-AF | 0.5 ppm RMS | **ASSUMED** ±1 ppm, ±5% gain | sensitivity drift <8% (period not stated; used as /year) | <25 s |
| CO2 | Senseair S8 (NDIR) | **ASSUMED** 10 ppm | ±40 ppm ±3% of reading | not quantified (none applied) | ≤30 s |
| O2 | Alphasense 2-year O2 cell | **ASSUMED** 0.03 %vol | **ASSUMED** ±0.1 %vol | <1% of signal per 3 months (~4%/year) | <15 s |
| H2S | Alphasense H2S-A4 | 5 ppb (2 sd); used 0.05 ppm | **ASSUMED** ±0.1 ppm, ±5% | zero <0.1 ppm/yr, sensitivity <20%/yr | <45 s |
| SO2 | Alphasense SO2-D4 | <0.2 ppm RMS | ±0.2 ppm zero, **ASSUMED** ±5% | zero <0.2 ppm/yr, sensitivity <6%/yr | <12 s |
| NO | Alphasense NO-B1 | <0.15 ppm RMS | **ASSUMED** ±0.5 ppm, ±5% | not determined (none applied) | <20 s |
| NO2 | Alphasense NO2-B1 | <0.02 ppm RMS | ±0.2 ppm zero, **ASSUMED** ±5% | zero <0.1 ppm/yr, sensitivity <2%/month | <60 s |
| NH3 | Alphasense NH3-AF | **ASSUMED** 0.5 ppm | **ASSUMED** ±1 ppm, ±5% | zero <2 ppm/yr, sensitivity <3%/yr | <150 s |
| PM2.5 | Sensirion SPS30 | **ASSUMED** 2 µg/m³ | ±10 µg/m³ (0–100) / ±10% | ±1.25 µg/m³/yr | 1 s sampling |
| PM10 | Sensirion SPS30 | **ASSUMED** 4 µg/m³ | ±25 µg/m³ (0–100) / ±25% | ±1.25 µg/m³/yr | 1 s sampling |
| Temperature | Sensirion SHT31 | 0.05 °C (repeatability) | ±0.3 °C | <0.03 °C/yr | — |
| Humidity | Sensirion SHT31 | 0.2 %RH (repeatability) | ±2 %RH | <0.25 %RH/yr | — |

* All response times are under one sampling interval (1 min) except NH3, so
  sensor lag is not modelled; say so in the paper.
* Calibration interval: an episode starts a random 0–31 days after the last
  calibration. 31 days is the US requirement for machine-mounted methane
  monitors (30 CFR 75.342); **ASSUMED** for all sensors.
* Calibration and ageing errors are always present and are *not* labelled as
  faults, like real sensors that are within spec. Their per-episode values are
  logged in `fault_events.csv` (`calibration_state`).

## Checked against real data

* Mendeley Data "Methane" (DOI 10.17632/yd7vw4c5mk.1): 7 complete days
  (2, 4, 6, 8, 10, 12, 13 Mar 2014), 1-Hz readings from 7 methane meters
  (MM211, MM252, MM256, MM261-MM264) and two temperature/humidity stations,
  averaged to 1-min values and split into 24-h windows.
  Run: `python experiments/realism_multiday.py convert <xlsx> data/real/mendeley_1min.csv`
  then `... compare data/real/mendeley_1min.csv`. Results: `results/realism_multiday_*.csv`,
  `results/fig_realism_CH4_24h.png`. (Real data is not redistributed in this repo.)
* Methane, median [10-90 %] over meter-days: level 0.16 [0-0.47] %vol, std 0.04,
  lag-1 0.94 [0.38-0.99]. Simulator readings (no fault events, 0.1 % resolution):
  0.29 [0.10-0.52], 0.07, 0.92. Within range.
* Real excursions above 1.25 %: 8 events, 1-2 min each, 1.3-11.9 %vol, one meter at a
  time with neighbours unaffected, meters visited in sequence during day shifts
  (4 Mar 08:47-10:29, 12 Mar 09:06-10:56, 13 Mar 10:37). Pattern consistent with
  calibration / bump tests (inference, not confirmed). 0.016 % of meter-minutes;
  simulator default faults give 0.07 % limit crossings in normal operation.
* Set from this comparison:
  * `samples_per_reading` = 60
  * CH4 `tau_minutes` = 120
  * Temperature: mean 26 degC, std 0.2, tau 1000 min, daily swing +/-0.15 degC
    (real: day range 0.1-0.9 degC, daily std 0.10 [0.06-0.22])
  * Humidity: mean 50 %RH, std 2, tau 480 min, daily swing +/-1.5 %RH
    (real: 40-64 %RH by station/day, daily std 1.4 [0.7-4.6])
  * Temperature/humidity spike and drift sizes reduced (real lag-1 >= 0.98)
* Air-velocity (AN*), pressure (BA*) and other channels not yet used.

## Fault events

| Fault | Setting | Source |
|---|---|---|
| CH4 drift (poisoning) | sensitivity loss 2–15 %/h during an event | Mechanism: catalytic sensors are poisoned by silicones/lead and inhibited by H2S (Honeywell Technical Note 144). Rate **ASSUMED** |
| Other drift | offset 5–25 % of alarm margin per hour, 1–6 h | **ASSUMED** |
| Spike, stuck, missing, invalid | see `faults.json` | **ASSUMED**; frequencies varied in sweeps |

## References

* Coal Mines Regulations, 2017 (G.S.R. 1449(E), 27 Nov 2017). Reg. 153 text: https://indiankanoon.org/doc/103528955/ ; Reg. 166: https://indiankanoon.org/doc/114611967/ ; Gazette PDF: https://labour.gov.in/sites/default/files/coal_mines_regulation.pdf
* NIOSH Pocket Guide to Chemical Hazards: CO https://www.cdc.gov/niosh/npg/npgd0105.html ; H2S npgd0337 ; SO2 npgd0575 ; NO npgd0448 ; NO2 npgd0454 ; NH3 npgd0028
* 30 CFR 75.342 (methane monitors, 31-day calibration): https://www.ecfr.gov/current/title-30/chapter-I/subchapter-O/part-75/subpart-D/section-75.342
* India NAAQS 2009 (CPCB notification, 18 Nov 2009): https://scclmines.com/env/docs/naaqs-2009.pdf
* Winsen ZC01: https://www.winsen-sensor.com/sensors/combustible-sensor/zc01.html
* Alphasense CO-AF: https://www.co2meter.com/products/0-500ppm-carbon-monoxide-sensor ; H2S-A4: https://pdf.directindustry.com/pdf/alphasense/h2s-a4/16860-592357.html ; SO2-D4: https://www.mikrocontroller.net/attachment/54312/SO2D4_.pdf ; NO-B1: https://pdf.directindustry.com/pdf/alphasense/no-b1-nitric-oxide-sensors/16860-48062.html ; NO2-B1: https://pdf.directindustry.com/pdf/alphasense/no2-b1-nitrogen-dioxide-sensors/16860-48060.html ; NH3-AF: https://www.co2meter.com/products/nh3-af-alphasense-ammonia-gas-sensor ; O2: https://pdf.directindustry.com/pdf/alphasense/oxygen-2-year-warranty-sensor/16860-31868.html
* Senseair S8: https://senseair.com/product/s8/
* Sensirion SPS30 datasheet: https://cdn.sparkfun.com/assets/4/e/e/f/8/Sensirion_PM_Sensors_Datasheet_SPS30.pdf
* Sensirion SHT3x datasheet: https://atta.szlcsc.com/upload/public/pdf/source/20161108/1478586540875.pdf
* Honeywell Technical Note 144, Handling LEL sensor poisons: https://automation.honeywell.com/content/dam/his-sandbox/products/gas-and-flame-detection/documents/Technical-Note-144_Handling-LEL-Sensor-Poisons_03-99.pdf
* R. Stull, "Wet-bulb temperature from relative humidity and air temperature," J. Appl. Meteor. Climatol., 50, 2267–2269, 2011.

Datasheet links point to third-party mirrors where the manufacturer page was
unavailable; cite the manufacturer datasheet (part number + revision) in the paper.

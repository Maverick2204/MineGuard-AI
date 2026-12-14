# Document corpus

Files in this folder are ingested by `python -m app.ingest docs` (PDF and Markdown; this file is skipped).

| File | What | Origin |
|---|---|---|
| `coal_mines_regulations_2017.pdf` | Coal Mines Regulations, 2017 (G.S.R. 1449(E), Gazette of India, 27 Nov 2017), 121 pages | DGMS, `dgms.gov.in/writereaddata/UploadFile/Coal Mines Regulation 2017.pdf` (archived copy of 21 Jun 2022 via the Internet Archive; the live link now returns 404) |
| `dgms_cmr2017_gazette_notifications_2018.pdf` | DGMS gazette notifications under CMR 2017 issued 1 Oct 2018 (bilingual; Hindi pages are filtered out during cleaning) | `dgms.gov.in/writereaddata/UploadFile/GAZETTE_NOTIFICATIONS_03072024.pdf` |
| `cpcb_naaqs_2009.pdf` | National Ambient Air Quality Standards, CPCB notification of 18 Nov 2009 | `scclmines.com/env/docs/naaqs-2009.pdf` |
| `honeywell_tn144_lel_sensor_poisons.pdf` | RAE Systems by Honeywell, Technical Note TN-144: Handling LEL Sensor Poisons | `automation.honeywell.com` |
| `sensirion_sps30_datasheet.pdf` | Sensirion SPS30 particulate matter sensor datasheet | `cdn.sparkfun.com` mirror |
| `sensirion_sht3x_datasheet.pdf` | Sensirion SHT3x humidity and temperature sensor datasheet | Sensirion datasheet mirror |
| `coalminesim_simulator_v2.md`, `coalminesim_sources.md` | CoalMineSim v2.5.0 simulator documentation and parameter sources (MIT) | CoalMineSim repository, `docs/` |

All documents are publicly available and are included unchanged for research and education, with
attribution. Third-party documents remain the property of their publishers.

Not included: the DGMS circulars 2018-2024 compilation is a scanned image PDF (135 of 155 pages have
no text layer) and would need OCR.

# Decisions log

Every methodological choice, in order, with its reason. Changes after the 2016 hold-out is opened are marked as deviations.

## Plan

| Stage | Content | Checkpoint |
| --- | --- | --- |
| 0 | Coordination with Perry, Goodwin, Panwar; scope; data permission | Written scope; permission for SuperDARN selection and any optical list |
| 1 | PFISR acquisition (AMISR, Madrigal), SuperDARN acquisition; manifest | Manifest complete, missing files logged |
| 2 | Faithful rerun of the original detector | Peak-by-peak match rate; mismatches explained |
| 3 | Corrected PFISR detector (true MLT, midpoint time, fit screening, robust baseline, (Ti − baseline)/dTi, deduplication) | MLT occurrence per observed hour with CIs |
| 4 | Injection–recovery harness | Efficiency and false alarms per observed hour |
| 5 | SuperDARN fast-flow criterion vs time-shuffled null | Coincidence rate vs null, corrected for multiple comparisons |
| 6 | Learned models only with independent (optical) labels; Isolation Forest as unsupervised comparison | Event-level cross-validated performance |
| 7 | Confirmatory run on 2016 after freezing on 2014–2015 | Pre-registered tests |

## Decisions

- **2026-12-08. No model trained to imitate the original rule.** Labels produced by `peakdet` can only teach `peakdet` back, and they carry the original defects. Learned models use independent labels only.
- **2026-12-08. Original detector ported unchanged** (`src/legacy_detection.py`), quirks behind flags whose defaults match the original, so stage 2 tests reproduction rather than an improved method.
- **2026-12-08. Development years 2014–2015, hold-out 2016**, split by experiment. 2016 is not opened for stages 3–6.

- **2026-12-08. Archived spreadsheets are treated as unverified.** All analysis inputs are downloaded again from the archive; the repo's `.xlsx` files serve only as a comparison target in stage 2, and audit numbers taken from them are labelled "as archived". Git shows each spreadsheet committed once (2023-04-14 to 2023-05-30) and never changed afterwards. It cannot show edits made before commit, or rows appended by reruns (the output workbook was opened and appended to).
- **2026-12-08. Stage 2 downloads 836 files** (`data/metadata/pfisr_stage2_inputs.txt`): the final 767-file list plus 69 files that appear only in the 275 km table. The 240 km table matches the final list exactly; the 275 km table (546 files) was built from earlier versions of `inputfile.txt`, which changed 11 times between 2022-08 and 2023-05. Its 69 extra files are listed in `pfisr_275km_only_inputs.txt`. From stage 3 on, both altitudes come from one run over one fixed list.

- **2026-12-10. File screening coded from the original manual check** (`src/file_screening.py`). As recalled by the original analyst, a file was rejected when (R1) the field-aligned beam 64157 was missing, or (R2) ion temperature at the target gate was empty or all-NaN. Unreadable files are also rejected. Every rejection is logged with its rule.
- **2026-12-10. Screening is validated against the original choices.** Earlier versions of `inputfile.txt` (11 in git history) list 933 experiments from 2014–2016 that were dropped from the final list (`data/metadata/pfisr_dropped_2014_2016.txt`); no other file of those experiments was kept. Expectation: the coded rules pass the 836 kept files and reject most of the 933 dropped ones. Dropped files that pass are reported as disagreements; some may have been dropped for reasons other than R1/R2. The 933 are downloaded, screened and deleted one at a time (`--screen-only`), so they need no disk space.
- **2026-12-10. Download failures are exclusions, not missing data.** HTTP 502/504 are server errors and are retried (patch 7). Files still failing at the end of stage 1 are listed with their status in the manifest and excluded from every count.

## Findings during porting

- **The original rule cannot fire on short experiments.** For one spike of height h on a flat series of n samples, σ = h/√n, so the spike's prominence h exceeds 3.5σ only when √n > 3.5, that is n ≥ 13 valid samples, whatever h is. Short files contribute zero peaks by construction, and detection sensitivity depends on experiment length. Stage 2 records the number of valid samples per file.

## Open

- PFISR's Madrigal instrument code and whether Madrigal files match the AMISR files used originally.
- Long-pulse gate spacing at 240/275 km (read from `gate_spacing_km` in stage 2).
- SuperDARN source: Harsh Panwar's selection or public data from the Alaskan radars.
- Optical STEVE/SAID event list overlapping PFISR operation.

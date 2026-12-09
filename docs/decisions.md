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

## Findings during porting

- **The original rule cannot fire on short experiments.** For one spike of height h on a flat series of n samples, σ = h/√n, so the spike's prominence h exceeds 3.5σ only when √n > 3.5, that is n ≥ 13 valid samples, whatever h is. Short files contribute zero peaks by construction, and detection sensitivity depends on experiment length. Stage 2 records the number of valid samples per file.

## Open

- PFISR's Madrigal instrument code and whether Madrigal files match the AMISR files used originally.
- Long-pulse gate spacing at 240/275 km (read from `gate_spacing_km` in stage 2).
- SuperDARN source: Harsh Panwar's selection or public data from the Alaskan radars.
- Optical STEVE/SAID event list overlapping PFISR operation.

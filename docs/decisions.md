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

- **2026-12-13. Stage 1 complete for the 836 kept files** (462 downloaded, 374 already present, none failed); all pass R1/R2. Of the 933 dropped files, 743 were screened and 190 return HTTP 500 after 6 attempts (189 of them 2016 1-min "fitcal" files); those 190 are excluded and logged.
- **2026-12-13. The two recalled rules explain about a third of the manual drops.** Of the 743 screened dropped files, 228 fail R1, 4 fail R2, 1 is unreadable (corrupt HDF5) and 510 pass. The passing ones are mostly short: median 20 records against 214 for kept files. A minimum of 30 to 60 valid Ti samples at both gates raises agreement with the manual choice from 0.62 to about 0.90 (`results/screening_length_sweep.csv`); 70 to 100 dropped files stay unexplained at any length. The manual screening is not fully reproducible, and the paper says so.
- **2026-12-13. Stage 2 keeps the manual 836-file list** (faithful reproduction). **From stage 3 on, screening is by coded rules only**, applied to all 2014–2016 files (836 kept + 510 dropped that pass R1/R2): R1, R2 and a minimum-length rule R3. R3's threshold is set from what the detector needs, not by maximising agreement with the manual choice; provisional value 30 valid samples per gate (my pick, pending review).
- **2026-12-13. The "275 km" series is mostly at 264 km.** The gate nearest 275 km lies at 264 km in 549 of 836 kept files (286 km in 165, 276–277 km in 121); the "240 km" gate lies at 239–242 km. In most files the two series are adjacent gates about 23 km apart, well inside a long pulse's range resolution (tens of km), so the original two-altitude coincidence mostly compares overlapping volumes. Stage 3 reports the gate altitude used per file and treats altitude agreement accordingly.

- **2026-12-13. The original outputs are not used.** Stage 2 runs the original method (as read from its code) on freshly downloaded files, without comparing against the archived spreadsheets, which cannot be verified. The paper describes it as a reimplementation of the original method applied to fresh data, not a reproduction of the earlier results. Audit numbers that came only from the spreadsheets are left out of the paper; defects found in the code (time conversion, deduplication, MLT) stay.
- **2026-12-13. Stage 2 result: the original method fires almost everywhere** (`results/stage2_summary.csv`). On 836 files it finds 4,461 peaks at 240 km and 4,496 at 275 km (nominal; the gates are mostly 241 and 264 km, 23.5 km apart), with at least one peak in 830 and 822 files. 48% and 43% of peaks have dTi > 0.5 Ti. Fit failures reach Ti = 1.4 × 10¹³ K and σ = 7.6 × 10¹¹ K, which disables detection in those files. 2,511 of the 275 km peaks have a 240 km peak within ±30 min of the same file, because adjacent gates share noise. Raw detections are most frequent at 13–16 UT, but they are not yet divided by observing time, so no occurrence claim follows.

- **2026-12-13. Stage 3 detector design** (`src/corrected_detection.py`, `configs/stage3.yaml`). Samples are screened first (Ti and dTi finite, dTi > 0, 0 < Ti < 20,000 K, dTi/Ti <= 0.5). Each sample is scored as z = (Ti - baseline) / dTi, where the baseline is a centred 2 h rolling median. Consecutive samples with z >= 3.5 less than 30 min apart form one event. Times are integration midpoints; MLT is AACGM at the gate altitude (magnetic midnight about 10:50 UT); occurrence is events per observed hour in each MLT hour, with exact Poisson 95% intervals. Files need at least 30 valid samples (R3). All values are first choices; stage 4 tests sensitivity to each. Stage 3 uses 2014-2015 only, and the script refuses 2016 unless `--unlock-holdout` is passed. The 510 dropped files that pass R1/R2 are not on disk (deleted after screening); including them is a later sensitivity run.

- **2026-12-13. Stage 3 first result (2014-2015, exploratory): no post-midnight excess.** The corrected detector finds 225 events in 385 files at 240 km and 174 in 382 files at 275 km, over about 7,650 and 7,820 observed hours (0.029 and 0.022 events per hour). Post- to pre-midnight rate ratios are 0.73 (95% file-bootstrap interval 0.43-1.14) at 240 km and 1.05 (0.64-1.82) at 275 km; both include 1. Fit screening removed 31,121 and 28,763 samples for dTi/Ti > 0.5, the largest rejection. Three files supply 34 and 30 of the events, so intervals resample whole files. One file (20141015.002) failed on out-of-order times; patch 12 sorts and deduplicates records by time and counts the duplicates dropped. Still to do: stage 4 sensitivity of this result to every threshold, and to including the 510 short files dropped by hand.

- **2026-12-13. Stage 4a design: one setting at a time.** Each of z threshold (3, 4, 5), dTi/Ti cut (0.3, 0.75, none), baseline window (1, 4 h), minimum valid samples (13, 60), merge gap (15, 60 min) and Ti ceiling (10,000, 50,000 K) is changed alone from the reference, on 2014-2015 only. The quantity tracked is the post- / pre-midnight rate ratio with its whole-file bootstrap interval. The conclusion holds if every interval includes 1, or if any that excludes it points the same way for both altitudes and can be explained. Injection-recovery (stage 4b) follows.

- **2026-12-13. Stage 4a result: no threshold produces a post-midnight excess.** Across 15 configurations x 2 altitudes, the post- / pre-midnight rate ratio ranges from 0.64 to 1.18 (`results/stage4_sensitivity.csv`). 29 of 30 bootstrap intervals include 1. The exception is 240 km with a 4 h baseline, 0.65 (0.41-0.96): fewer events after midnight, the opposite of the original claim, with no counterpart at 275 km (0.98). Among 30 intervals about one or two are expected to exclude 1 by chance alone, so this is not read as a finding. Removing the dTi/Ti cut entirely changes the event count by 2 at 240 km and 1 at 275 km, because the z score already divides by dTi. The z threshold changes the counts most (503 events at z >= 3, 54 at z >= 5 at 240 km), but not the ratio.

- **2026-12-13. Stage 4b design: injection-recovery and mirrored-noise false alarms.** Gaussian-in-time Ti enhancements (amplitude 100-1,600 K, FWHM 5-60 min) are added at random quiet times in 2014-2015 files (no event within 60 min), 3 sites per file and setting, with dTi unchanged. Recovered = an event peaking within max(FWHM, 15 min) of the injected centre. False alarms are estimated by running the detector on each series mirrored about its rolling baseline, which turns dips into peaks; under symmetric noise that rate is the rate expected from noise alone. A synthetic test showed that a 60 min enhancement is partly absorbed by the 2 h baseline, so efficiency for long events is expected to be lower; the real run measures how much.

## Findings during porting

- **The original rule cannot fire on short experiments.** For one spike of height h on a flat series of n samples, σ = h/√n, so the spike's prominence h exceeds 3.5σ only when √n > 3.5, that is n ≥ 13 valid samples, whatever h is. Short files contribute zero peaks by construction, and detection sensitivity depends on experiment length. Stage 2 records the number of valid samples per file.

## Open

- PFISR's Madrigal instrument code and whether Madrigal files match the AMISR files used originally.
- Long-pulse gate spacing at 240/275 km (read from `gate_spacing_km` in stage 2).
- SuperDARN source: Harsh Panwar's selection or public data from the Alaskan radars.
- Optical STEVE/SAID event list overlapping PFISR operation.

# Pre-registration: confirmatory test on 2016

Status: **frozen** (2026-12-13). The commit that sets this status freezes the method. `experiments/10_stage7_confirmatory.py` records the commit it ran from and refuses to run with uncommitted changes to code or configuration. Any change after the 2016 files are opened is reported as a deviation in the decisions log.

## Data

- PFISR long-pulse fitted files from 2016 in `data/metadata/pfisr_stage2_inputs.txt` that pass R1-R3 (`src/file_screening.py`, `min_valid_samples: 30`).
- Gates nearest 240 km (primary) and 275 km (secondary), field-aligned beam 64157.
- Recorded before opening: 440 files from 2016 pass R1/R2 (252 at 5-min, 188 at 1-min, none at 3-min integration); R3 is applied inside the detector.

## Method, fixed

- Detector version 2, `configs/stage3.yaml` as of the freezing commit; no setting may change after unlocking.
- Events, observed hours and AACGM MLT as in `experiments/05_stage3_detect.py`; contrasts as in `experiments/06_stage3_sectors.py`.

## Tests

1. **Primary.** Post-midnight (0-6 MLT) to pre-midnight (18-24 MLT) event-rate ratio at 240 km, Mantel-Haenszel pooled over integration time (1, 3, 5 min), with a 95% whole-file bootstrap interval (2,000 resamples, seed 0).
   - A post-midnight excess is reported only if the lower bound exceeds 1.
   - A strong excess (ratio >= 2) is reported as excluded if the upper bound is below 2.
   - Otherwise the result is reported as inconclusive, with the interval.
2. **Secondary.** The same at 275 km.
3. **Secondary.** Night (18-6 MLT) to day (6-18 MLT) ratio, stratified the same way, both altitudes.

No other contrast is reported as confirmatory. Anything else computed on 2016 is labelled exploratory.

## Decided at freezing

- No adjustment for geomagnetic activity beyond integration time; an activity-adjusted analysis, if run, is exploratory.
- The development set stays 2014-2015 (no 2017-2019, no re-added short files). With about 70 development events per altitude, an inconclusive result is the most likely outcome and will be reported as such.
- Script: `experiments/10_stage7_confirmatory.py --unlock-holdout`, run once.

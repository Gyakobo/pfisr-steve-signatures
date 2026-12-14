# Pre-registration: confirmatory test on 2016 (DRAFT, not frozen)

Status: **draft**. Frozen when a commit changes this line to "frozen" and records its own hash in the decisions log. The 2016 files are not opened (`--unlock-holdout`) before then.

## Data

- PFISR long-pulse fitted files from 2016 in `data/metadata/pfisr_stage2_inputs.txt` that pass R1-R3 (`src/file_screening.py`, `min_valid_samples: 30`).
- Gates nearest 240 km (primary) and 275 km (secondary), field-aligned beam 64157.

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

## Open before freezing

- Whether to adjust for geomagnetic activity (for example Kp or SME strata) in addition to integration time.
- Whether to add 2017-2019 (and the 510 short dropped files) to the development set before freezing, given about 70 events per altitude in 2014-2015.

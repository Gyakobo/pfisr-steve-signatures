# pfisr-steve-signatures

Which radar signatures mark STEVE/SAID conditions over Poker Flat? A reproducible re-examination of PFISR ion-temperature enhancements (2014–2016), combined with SuperDARN flow data and checked against independent optical event labels.

**Status:** stage 1–2 (data acquisition, faithful reproduction of the original detector). No results yet.

## Origin and attribution

This project builds on the original analysis in [Gyakobo/STEVE](https://github.com/Gyakobo/STEVE) (pinned at commit `c18cd2d`). That work was done at NJIT's Center for Solar-Terrestrial Research under NSF GEM award 2225972, guided by Dr. Gareth Perry and Dr. Lindsay Goodwin, with Swarm (and SuperDARN) event selections by Harsh Panwar. Its results were presented at CEDAR 2023 (poster MDIT-3) and AGU Fall Meeting 2022–2023. The original repository is used read-only and is never modified here.

## Why a re-examination

An audit of the original archived outputs (`experiments/00_legacy_audit.py`) found:

- Swarm timestamps were converted to epoch seconds with the local (US Eastern) clock, so every Swarm match is 3.5–5.5 h before its PFISR peak; no true conjunction was tested.
- The final event table has 189 rows but 45 distinct events.
- The "MLT" axis was local clock time minus 7 h 45 min; PFISR's 0 MLT is about 11 UT.
- The detector's "3.5σ" is the step size of a hysteresis peak finder over a whole experiment, not a significance level.

See `docs/decisions.md` for the staged plan and every methodological decision.

## Layout

```
configs/          experiment settings (YAML)
data/raw/         downloaded files (not in git)
data/metadata/    original input list, download manifest
src/              library code
  legacy_detection.py   faithful port of the original detector (do not "fix")
  pfisr_io.py           PFISR fitted-file reader (full and stripped layouts)
  data_acquisition.py   AMISR / Madrigal download with manifest
experiments/      numbered, runnable scripts; each writes to results/
results/          CSV outputs
tests/            pytest
docs/             decisions log, methodology
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest

# audit of the original outputs (needs only the original repo)
git clone https://github.com/Gyakobo/STEVE legacy/STEVE && git -C legacy/STEVE checkout c18cd2d
python experiments/00_legacy_audit.py --legacy legacy/STEVE

# stage 1: data (try one file first)
python src/data_acquisition.py amisr --limit 1
python src/data_acquisition.py amisr --all

# stage 1b: screen files with the coded validity rules
python experiments/02_screen_files.py --raw data/raw/amisr
python src/data_acquisition.py amisr --all --screen-only \
    --list data/metadata/pfisr_dropped_2014_2016.txt   # validate against manual rejects

# stage 2: rerun the original detector and compare
python experiments/01_legacy_rerun.py --raw data/raw/amisr --alt 275 \
    --legacy legacy/STEVE/New_API/excel_files/Dataset_2014-2016.xlsx
```

## Stage 3

```bash
python experiments/05_stage3_detect.py   # corrected detector, 2014-2015
python experiments/06_stage3_sectors.py  # sector rates, bootstrap, MLT figure
python experiments/07_stage4_sensitivity.py  # one-at-a-time threshold sensitivity
python experiments/08_stage4_injection.py    # injection-recovery, false-alarm rate
python experiments/09_z_diagnostics.py       # sample-level z distribution, dips vs rises
python experiments/10_stage7_confirmatory.py --unlock-holdout  # pre-registered 2016 test, run once
python experiments/11_rates_by_product.py    # exploratory: rate by integration and product
python experiments/12_isolation_forest.py    # Isolation Forest vs detector, same alarm budget

# neural model (see requirements-ml.txt for the GPU build of PyTorch)
python experiments/13_build_windows.py       # 2 h windows, 10 channels, all years
python experiments/14_train_ssl.py           # self-supervised model: train 2014, validate 2015
python experiments/15_train_classifier.py --labels data/labels/steve_events.csv  # once labels exist
python experiments/16_kp_check.py            # anomaly score vs GFZ Kp index
```

## Data

All inputs are downloaded again from the archives. The spreadsheets in the original repo are used only as a comparison target, never as data.

- PFISR long-pulse fitted files: SRI International / AMISR ([data.amisr.com](https://data.amisr.com)), also via the [Madrigal database](https://isr.sri.com/madrigal/). PFISR is operated by SRI International for the NSF.
- Swarm: ESA. SuperDARN: the SuperDARN network (acknowledgement text to be added with the data).
- Kp index: GFZ Potsdam, CC BY 4.0 (Matzka et al., 2021, Space Weather, doi:10.1029/2020SW002641).

## License

MIT (code). Data remain under their providers' terms.

"""Stage 3: corrected detector on the development years, with occurrence rates.

  python experiments/05_stage3_detect.py                  # 2014-2015, configs/stage3.yaml
  python experiments/05_stage3_detect.py --unlock-holdout # only for the pre-registered stage 7 run

Inputs: files in data/raw/amisr that pass R1/R2 in results/file_screening.csv.
Writes, per target altitude A (240, 275):
  results/stage3_events_{A}km.csv     one row per event
  results/stage3_files_{A}km.csv      per-file status, sample counts, rejections by reason
  results/stage3_exposure_{A}km.csv   observed hours per file and MLT hour
and results/stage3_rate_by_mlt.csv: events per observed hour by MLT hour, with
exact Poisson (Garwood) 95% intervals; results/stage3_config_used.yaml.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from corrected_detection import Stage3Config, config_dict, detect  # noqa: E402
from pfisr_io import read_beam_series  # noqa: E402

HOLDOUT_YEARS = {2016}


def garwood(k, alpha=0.05):
    lo = np.where(k > 0, chi2.ppf(alpha / 2, 2 * k) / 2, 0.0)
    hi = chi2.ppf(1 - alpha / 2, 2 * (k + 1)) / 2
    return lo, hi


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "stage3.yaml"))
    p.add_argument("--raw", default=str(ROOT / "data" / "raw" / "amisr"))
    p.add_argument("--screening", default=str(ROOT / "results" / "file_screening.csv"))
    p.add_argument("--unlock-holdout", action="store_true")
    a = p.parse_args(argv)

    conf = yaml.safe_load(open(a.config))
    years = set(conf.get("years", [2014, 2015]))
    if years & HOLDOUT_YEARS and not a.unlock_holdout:
        sys.exit(f"config includes hold-out years {sorted(years & HOLDOUT_YEARS)}; pass --unlock-holdout")
    cfg = Stage3Config.from_dict(conf)
    res = ROOT / "results"
    yaml.safe_dump({**config_dict(cfg), "years": sorted(years),
                    "altitudes_km": conf["altitudes_km"]}, open(res / "stage3_config_used.yaml", "w"))

    scr = pd.read_csv(a.screening)
    files = sorted(f for f in scr.loc[scr["pass"] == True, "file"]  # noqa: E712
                   if int(f[:4]) in years and (Path(a.raw) / f).exists())
    print(f"{len(files)} files in years {sorted(years)}")

    rates = []
    for alt in conf["altitudes_km"]:
        ev, ex, info = [], [], []
        for i, f in enumerate(files, 1):
            try:
                e, x, inf = detect(read_beam_series(Path(a.raw) / f, alt), cfg)
            except Exception as err:  # recorded, not swallowed
                e, x, inf = pd.DataFrame(), pd.DataFrame(), {"status": f"error: {type(err).__name__}: {err}"}
            ev.append(e.assign(file=f))
            ex.append(x.assign(file=f))
            info.append({"file": f, **inf})
            if i % 100 == 0:
                print(f"  {alt} km: {i}/{len(files)}", flush=True)
        ev = pd.concat(ev, ignore_index=True)
        ex = pd.concat(ex, ignore_index=True)
        info = pd.DataFrame(info)
        ev.to_csv(res / f"stage3_events_{alt}km.csv", index=False)
        ex.to_csv(res / f"stage3_exposure_{alt}km.csv", index=False)
        info.to_csv(res / f"stage3_files_{alt}km.csv", index=False)

        hours = ex.groupby("mlt_hour").hours.sum().reindex(range(24), fill_value=0.0)
        k = (np.floor(ev.mlt_peak).astype(int).value_counts().reindex(range(24), fill_value=0)
             if len(ev) else pd.Series(0, index=range(24)))
        lo, hi = garwood(k.to_numpy())
        with np.errstate(divide="ignore", invalid="ignore"):
            rates.append(pd.DataFrame({
                "altitude_target_km": alt, "mlt_hour": range(24), "events": k.to_numpy(),
                "observed_hours": hours.to_numpy().round(3),
                "rate_per_hour": k.to_numpy() / hours.to_numpy(),
                "rate_lo95": lo / hours.to_numpy(), "rate_hi95": hi / hours.to_numpy()}))
        print(f"{alt} km: {len(ev)} events in {(info.status == 'ok').sum()} files, "
              f"{hours.sum():.0f} observed hours; status: {info.status.str[:30].value_counts().to_dict()}")
    pd.concat(rates).to_csv(res / "stage3_rate_by_mlt.csv", index=False)


if __name__ == "__main__":
    main()

"""Build the window dataset for the neural model (all years on disk).

  python experiments/13_build_windows.py

Uses every downloaded file that passes R1/R2 (2014-2016). Writes
data/processed/windows.npz (X: windows x 24 bins x 10 channels, NaN where
unobserved) and results/windows_meta.csv, one row per window: file, year, start
and end (unix s), AACGM MLT at the window centre, integration, product,
fraction observed, and whether a detector version 2 event (stage 3 or stage 7
outputs) peaks inside the window at either altitude, used only to describe the
model's scores, never to train it.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from corrected_detection import Stage3Config, mlt_hours  # noqa: E402
from windows import BIN_S, CHANNELS, WINDOW_BINS, cut_windows, file_grid  # noqa: E402

RES = ROOT / "results"


def tag(name):
    tail = name.split("_lp_")[1]
    integ = tail.split("-")[0].split(".")[0]
    prod = "fitcal" if "fitcal" in tail else ("cal" if "-cal" in tail else "plain")
    return integ, prod


def detector_events():
    out = []
    for pre in ("stage3", "stage7"):
        for alt in (240, 275):
            f = RES / f"{pre}_events_{alt}km.csv"
            if f.exists():
                e = pd.read_csv(f)
                if len(e):
                    out.append(e[["file", "t_peak", "excess_K", "te_over_ti"]].assign(alt=alt))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["file", "t_peak", "alt"])


def main():
    cfg = Stage3Config.from_dict(yaml.safe_load(open(ROOT / "configs" / "stage3.yaml")))
    scr = pd.read_csv(RES / "file_screening.csv")
    raw = ROOT / "data" / "raw" / "amisr"
    files = sorted(f for f in scr.loc[scr["pass"] == True, "file"] if (raw / f).exists())  # noqa: E712
    ev = detector_events()
    Xs, meta = [], []
    for i, f in enumerate(files, 1):
        try:
            grid = file_grid(raw / f, cfg)
        except Exception as err:  # recorded, not swallowed
            print(f"  skip {f}: {type(err).__name__}: {err}")
            continue
        if grid is None:
            continue
        X, starts = cut_windows(grid)
        if not len(X):
            continue
        integ, prod = tag(f)
        centres = np.array(starts) + WINDOW_BINS * BIN_S / 2
        mlt = mlt_hours(centres, 250)
        e = ev[ev.file == f]
        for k, s in enumerate(starts):
            end = s + WINDOW_BINS * BIN_S
            inside = e[(e.t_peak >= s) & (e.t_peak < end)]
            meta.append({"file": f, "year": int(f[:4]), "t_start": s, "t_end": end, "mlt_centre": mlt[k],
                         "integration": integ, "product": prod, "observed_frac": float(np.isfinite(X[k]).mean()),
                         "event_240": bool((inside.alt == 240).any()), "event_275": bool((inside.alt == 275).any())})
        Xs.append(X)
        if i % 100 == 0:
            print(f"  {i}/{len(files)} files, {sum(len(x) for x in Xs):,} windows", flush=True)
    X = np.concatenate(Xs)
    meta = pd.DataFrame(meta)
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "windows.npz", X=X, channels=np.array(CHANNELS))
    meta.to_csv(RES / "windows_meta.csv", index=False)
    print(f"{len(X):,} windows from {meta.file.nunique()} files; by year {meta.year.value_counts().sort_index().to_dict()}; "
          f"with a detector event {int((meta.event_240 | meta.event_275).sum())}")


if __name__ == "__main__":
    main()

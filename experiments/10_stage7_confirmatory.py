"""Stage 7: the pre-registered confirmatory test on the 2016 hold-out.

  python experiments/10_stage7_confirmatory.py --unlock-holdout

Runs exactly what docs/preregistration.md fixes and nothing else: detector
version 2 from configs/stage3.yaml (years overridden to 2016 only), events and
observed hours by AACGM MLT, and three Mantel-Haenszel rate ratios pooled over
integration time with 95% whole-file bootstrap intervals (2,000 resamples,
seed 0). Refuses to run unless the pre-registration is marked frozen.

Writes results/stage7_events_{240,275}km.csv, results/stage7_exposure_{240,275}km.csv,
results/stage7_files_{240,275}km.csv and results/stage7_confirmatory.csv, which
also records the git commit the test ran from.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from corrected_detection import Stage3Config, detect  # noqa: E402
from pfisr_io import read_beam_series  # noqa: E402

RES = ROOT / "results"
YEAR = 2016
N_BOOT, SEED = 2000, 0
POST, PRE = list(range(0, 6)), list(range(18, 24))
NIGHT, DAY = PRE + POST, list(range(6, 18))
TESTS = [  # (name, altitude, numerator hours, denominator hours, role)
    ("post_over_pre_midnight", 240, POST, PRE, "primary"),
    ("post_over_pre_midnight", 275, POST, PRE, "secondary"),
    ("night_over_day", 240, NIGHT, DAY, "secondary"),
    ("night_over_day", 275, NIGHT, DAY, "secondary"),
]


def integration(name):
    return name.split("_lp_")[1].split("-")[0].split(".")[0]


def mh_ratio(E, H, strata, num, den):
    top = bot = 0.0
    for st in np.unique(strata):
        m = strata == st
        e1, e0 = E[m][:, num].sum(), E[m][:, den].sum()
        h1, h0 = H[m][:, num].sum(), H[m][:, den].sum()
        T = h0 + h1
        if T > 0:
            top += e1 * h0 / T
            bot += e0 * h1 / T
    return top / bot if bot > 0 else np.nan


def verdict(lo, hi):
    if lo > 1:
        return "excess (lower bound > 1)"
    if hi < 2:
        return "no strong excess (upper bound < 2)"
    return "inconclusive"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--unlock-holdout", action="store_true")
    a = p.parse_args(argv)
    prereg = (ROOT / "docs" / "preregistration.md").read_text()
    if "Status: **frozen**" not in prereg:
        sys.exit("docs/preregistration.md is not frozen")
    if not a.unlock_holdout:
        sys.exit("this opens the 2016 hold-out; pass --unlock-holdout")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "configs", "experiments"],
                                    cwd=ROOT, capture_output=True, text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    if dirty:
        sys.exit("uncommitted changes in src/, configs/ or experiments/; commit them first")

    cfg = Stage3Config.from_dict(yaml.safe_load(open(ROOT / "configs" / "stage3.yaml")))
    scr = pd.read_csv(RES / "file_screening.csv")
    raw = ROOT / "data" / "raw" / "amisr"
    files = sorted(f for f in scr.loc[scr["pass"] == True, "file"]  # noqa: E712
                   if int(f[:4]) == YEAR and (raw / f).exists())
    print(f"{len(files)} files from {YEAR}; commit {commit}")

    per_alt = {}
    for alt in (240, 275):
        ev, ex, info = [], [], []
        for i, f in enumerate(files, 1):
            try:
                e, x, inf = detect(read_beam_series(raw / f, alt), cfg)
            except Exception as err:  # recorded, not swallowed
                e, x, inf = pd.DataFrame(), pd.DataFrame(), {"status": f"error: {type(err).__name__}: {err}"}
            ev.append(e.assign(file=f))
            ex.append(x.assign(file=f))
            info.append({"file": f, **inf})
            if i % 100 == 0:
                print(f"  {alt} km: {i}/{len(files)}", flush=True)
        ev, ex, info = (pd.concat(ev, ignore_index=True), pd.concat(ex, ignore_index=True), pd.DataFrame(info))
        ev.to_csv(RES / f"stage7_events_{alt}km.csv", index=False)
        ex.to_csv(RES / f"stage7_exposure_{alt}km.csv", index=False)
        info.to_csv(RES / f"stage7_files_{alt}km.csv", index=False)
        ok = ex.file.unique()
        E = (pd.crosstab(ev.file, np.floor(ev.mlt_peak).astype(int)) if len(ev) else pd.DataFrame())
        E = E.reindex(index=ok, columns=range(24), fill_value=0).to_numpy()
        H = (ex.pivot_table(index="file", columns="mlt_hour", values="hours", aggfunc="sum")
             .reindex(index=ok, columns=range(24)).fillna(0).to_numpy())
        per_alt[alt] = (E, H, np.array([integration(f) for f in ok]), info)

    rng = np.random.default_rng(SEED)
    rows = []
    for name, alt, num, den, role in TESTS:
        E, H, st, info = per_alt[alt]
        est = mh_ratio(E, H, st, num, den)
        boot = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(E), len(E))
            boot.append(mh_ratio(E[i], H[i], st[i], num, den))
        lo, hi = np.nanquantile(boot, [0.025, 0.975])
        rows.append({"test": name, "altitude_target_km": alt, "role": role, "ratio": est,
                     "boot_lo95": lo, "boot_hi95": hi, "verdict": verdict(lo, hi),
                     "files_used": len(E), "files_in_year": len(files),
                     "events_num": int(E[:, num].sum()), "hours_num": round(float(H[:, num].sum()), 1),
                     "events_den": int(E[:, den].sum()), "hours_den": round(float(H[:, den].sum()), 1),
                     "strata": ",".join(sorted(set(st))), "commit": commit})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "stage7_confirmatory.csv", index=False)
    print(out.drop(columns="commit").round(3).to_string(index=False))


if __name__ == "__main__":
    main()

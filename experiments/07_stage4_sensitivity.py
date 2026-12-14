"""Stage 4a: sensitivity of the stage 3 result to each threshold, one at a time.

  python experiments/07_stage4_sensitivity.py

Each file is read once per altitude, its MLT computed once, and every
configuration below is run on it. A configuration changes one setting of
configs/stage3.yaml (the reference); 2014-2015 only. For each configuration and
altitude the script reports events, observed hours, the rate by MLT sector and
the post- / pre-midnight rate ratio with a 95% whole-file bootstrap interval.

Writes results/stage4_sensitivity.csv and results/stage4_sensitivity.png.
"""
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from corrected_detection import Stage3Config, detect, mlt_hours  # noqa: E402
from pfisr_io import read_beam_series  # noqa: E402

RES = ROOT / "results"
VARIANTS = {  # setting: values tried besides the reference
    "z_threshold": [3.0, 4.0, 5.0],
    "max_rel_err": [0.3, 0.75, 10.0],        # 10 = effectively no relative-error cut
    "baseline_window_h": [1.0, 4.0],
    "min_valid_samples": [13, 60],
    "merge_gap_min": [15, 60],
    "ti_max_K": [10000, 50000],
    "scale": ["dti"],                         # version 1 score, for comparison
    "scatter_window_h": [1.0, 4.0],
}
POST, PRE = range(0, 6), range(18, 24)
N_BOOT, SEED = 1000, 0


def configs(ref):
    out = {"reference": ref}
    for k, vals in VARIANTS.items():
        for v in vals:
            label = f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}"
            out[label] = replace(ref, **{k: type(getattr(ref, k))(v)})
    return out


def summarise(name, alt, per_file, rng):
    files = sorted(per_file)
    E = np.array([per_file[f][0] for f in files])
    H = np.array([per_file[f][1] for f in files])
    def ratio(e, h):
        with np.errstate(divide="ignore", invalid="ignore"):
            return (e[list(POST)].sum() / h[list(POST)].sum()) / (e[list(PRE)].sum() / h[list(PRE)].sum())
    boot = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(files), len(files))
        boot.append(ratio(E[i].sum(0), H[i].sum(0)))
    boot = np.array(boot)
    e, h = E.sum(0), H.sum(0)
    return {"config": name, "altitude_target_km": alt, "files": len(files), "events": int(e.sum()),
            "observed_hours": round(float(h.sum()), 1), "rate_per_hour": e.sum() / h.sum(),
            "events_post_0_6": int(e[list(POST)].sum()), "events_pre_18_24": int(e[list(PRE)].sum()),
            "post_over_pre": ratio(e, h),
            "boot_lo95": np.nanquantile(boot, 0.025), "boot_hi95": np.nanquantile(boot, 0.975)}


def main():
    conf = yaml.safe_load(open(ROOT / "configs" / "stage3.yaml"))
    years = set(conf["years"])
    assert not years & {2016}, "stage 4 runs on development years only"
    ref = Stage3Config.from_dict(conf)
    cfgs = configs(ref)
    scr = pd.read_csv(RES / "file_screening.csv")
    raw = ROOT / "data" / "raw" / "amisr"
    files = sorted(f for f in scr.loc[scr["pass"] == True, "file"]  # noqa: E712
                   if int(f[:4]) in years and (raw / f).exists())
    print(f"{len(files)} files x {len(cfgs)} configurations x {len(conf['altitudes_km'])} altitudes")
    rng = np.random.default_rng(SEED)
    rows = []
    for alt in conf["altitudes_km"]:
        acc = {n: {} for n in cfgs}
        for i, f in enumerate(files, 1):
            try:
                df = read_beam_series(raw / f, alt)
                mlt = mlt_hours(df.t_mid, df.gate_alt_km.iloc[0])
            except Exception as err:  # recorded, not swallowed
                print(f"  skip {f}: {type(err).__name__}: {err}")
                continue
            for n, c in cfgs.items():
                ev, ex, info = detect(df, c, mlt=mlt)
                if info["status"] != "ok":
                    continue
                e = np.bincount(np.floor(ev.mlt_peak).astype(int), minlength=24) if len(ev) else np.zeros(24)
                h = ex.set_index("mlt_hour").hours.reindex(range(24), fill_value=0).to_numpy()
                acc[n][f] = (e, h)
            if i % 100 == 0:
                print(f"  {alt} km: {i}/{len(files)}", flush=True)
        rows += [summarise(n, alt, acc[n], rng) for n in cfgs]
    out = pd.DataFrame(rows)
    out.to_csv(RES / "stage4_sensitivity.csv", index=False)
    print(out.round(3).to_string(index=False))
    figure(out)


def figure(out):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})
    # Methods:
    # 1. Stage 3 detector on 2014-2015 PFISR files, re-run with one setting changed at a time from configs/stage3.yaml.
    # 2. Per configuration: events and observed hours by AACGM MLT hour, summed over files.
    # 3. Point: post-midnight (0-6 MLT) rate divided by pre-midnight (18-24 MLT) rate.
    # 4. Bars: 95% intervals from 1,000 bootstrap resamples of whole files (seed 0).
    # 5. Dashed line: ratio 1, no difference between the sectors.
    names = list(dict.fromkeys(out.config))
    y = np.arange(len(names))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.24 * len(names) + 1.0))
    sty = {240: ("#0072B2", "o", -0.15, True), 275: ("#D55E00", "s", 0.15, False)}
    for alt, (c, m, dy, fill) in sty.items():
        d = out[out.altitude_target_km == alt].set_index("config").loc[names]
        ax.errorbar(d.post_over_pre, y + dy, xerr=[d.post_over_pre - d.boot_lo95, d.boot_hi95 - d.post_over_pre],
                    fmt=m, ms=4, color=c, elinewidth=0.8, capsize=0, mfc=c if fill else "white", mew=1,
                    label=f"target {alt} km")
    ax.axvline(1, color="0.4", lw=0.8, ls="--", zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Post- / pre-midnight event rate (0-6 vs 18-24 MLT)")
    ax.set_title("Post- / pre-midnight rate ratio under each threshold change, 2014-2015")
    ax.legend(loc="lower right")
    fig.savefig(RES / "stage4_sensitivity.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

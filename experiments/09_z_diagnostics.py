"""Diagnose the score z = (Ti - baseline) / dTi at the sample level.

  python experiments/09_z_diagnostics.py

Uses the score set in configs/stage3.yaml (version 1: z = r / dTi;
version 2: dTi combined with local natural scatter). Stage 4b found 3-7 times
more excursions below the baseline (z <= -3.5) than above it under version 1, so the noise is not symmetric and dTi may not describe the scatter.
For every 2014-2015 file accepted by the stage 3 reference detector, this
script computes z for every screened sample and writes:

  results/z_summary.csv      per altitude and integration time: samples, robust
                             width of z (1.4826 x MAD; 1 if dTi is right),
                             fractions with z >= 3.5 and z <= -3.5, and the
                             same under a Gaussian for comparison
  results/z_excursions.csv   every sample with |z| >= 3.5: sign, Ti, dTi,
                             baseline, Te, Ne, dTi/Ti, Te/Ti, fit code and chi2
                             where the file has them; compared against a random
                             1% of ordinary samples (|z| < 2) in the same file
  results/z_histogram.png    distribution of z against N(0, 1)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from corrected_detection import Stage3Config, rolling_baseline, score, screen_samples  # noqa: E402
from pfisr_io import read_beam_series  # noqa: E402

RES = ROOT / "results"
SEED = 0
KEEP = ["t_mid", "ti", "dti", "te", "dte", "ne", "dne", "fitcode", "chi2", "gate_alt_km"]


def integration(name):
    return name.split("_lp_")[1].split("-")[0].split(".")[0]


def main():
    conf = yaml.safe_load(open(ROOT / "configs" / "stage3.yaml"))
    years = set(conf["years"])
    assert not years & {2016}, "development years only"
    cfg = Stage3Config.from_dict(conf)
    scr = pd.read_csv(RES / "file_screening.csv")
    raw = ROOT / "data" / "raw" / "amisr"
    files = sorted(f for f in scr.loc[scr["pass"] == True, "file"]  # noqa: E712
                   if int(f[:4]) in years and (raw / f).exists())
    rng = np.random.default_rng(SEED)
    zs, exc = [], []
    for alt in conf["altitudes_km"]:
        for i, f in enumerate(files, 1):
            try:
                df = read_beam_series(raw / f, alt)
            except Exception as err:  # recorded, not swallowed
                print(f"  skip {f}: {type(err).__name__}: {err}")
                continue
            ok, _ = screen_samples(df, cfg)
            d = df.loc[ok].sort_values("t_mid", kind="stable").drop_duplicates("t_mid").reset_index(drop=True)
            if len(d) < cfg.min_valid_samples:
                continue
            d["baseline"] = rolling_baseline(d.t_mid, d.ti.to_numpy(float), cfg)
            d["z"] = score(d.t_mid, d.ti - d.baseline, d.dti, cfg)
            d = d[np.isfinite(d.z)]
            tag = {"altitude_target_km": alt, "integration": integration(f), "file": f}
            zs.append(pd.DataFrame({"z": d.z.to_numpy(), **{k: v for k, v in tag.items() if k != "file"}}))
            cols = [c for c in KEEP if c in d.columns] + ["baseline", "z"]
            d["kind"] = np.where(d.z >= 0, "above", "below")
            hit = d.loc[d.z.abs() >= cfg.z_threshold, cols + ["kind"]]
            calm = d.loc[d.z.abs() < 2, cols]
            calm = calm.sample(frac=0.01, random_state=int(rng.integers(1 << 31))).assign(kind="ordinary")
            exc.append(pd.concat([hit, calm]).assign(**tag))
            if i % 100 == 0:
                print(f"  {alt} km: {i}/{len(files)}", flush=True)

    z = pd.concat(zs, ignore_index=True)
    thr = cfg.z_threshold
    rows = []
    for (alt, it), g in z.groupby(["altitude_target_km", "integration"]):
        mad = 1.4826 * np.median(np.abs(g.z - np.median(g.z)))
        rows.append({"altitude_target_km": alt, "integration": it, "samples": len(g),
                     "median_z": round(float(np.median(g.z)), 3), "robust_width_z": round(float(mad), 3),
                     "frac_z_ge_thr": float((g.z >= thr).mean()), "frac_z_le_minus_thr": float((g.z <= -thr).mean()),
                     "gaussian_frac_each_tail": float(norm.sf(thr))})
    s = pd.DataFrame(rows)
    s.to_csv(RES / "z_summary.csv", index=False)
    e = pd.concat(exc, ignore_index=True)
    e["rel_err"] = e.dti / e.ti
    if "te" in e:
        e["te_over_ti"] = e.te / e.ti
    e.to_csv(RES / "z_excursions.csv", index=False)
    print(s.to_string(index=False))
    med = [c for c in ["ti", "dti", "rel_err", "baseline", "te_over_ti", "ne", "chi2", "fitcode"] if c in e]
    print(e.groupby(["altitude_target_km", "kind"])[med].median().round(3).to_string())
    figure(z, thr)


def figure(z, thr):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})
    # Methods:
    # 1. 2014-2015 PFISR files accepted by the stage 3 reference detector; screened samples at the gates nearest 240 and 275 km.
    # 2. z = (Ti - centred 2 h rolling median) / scale, with the scale set in configs/stage3.yaml, for every sample with a defined baseline.
    # 3. Histogram: share of samples per 0.25-wide bin of z, log scale; dashed curve: standard normal density.
    # 4. Dotted lines: the detection threshold, z = +/-3.5.
    alts = sorted(z.altitude_target_km.unique())
    fig, axes = plt.subplots(1, len(alts), figsize=(7.2, 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    bins = np.arange(-12, 12.25, 0.25)
    xs = np.linspace(-12, 12, 400)
    cols = {"1min": "#CC79A7", "3min": "#009E73", "5min": "#0072B2"}
    for ax, alt in zip(axes, alts):
        for it, c in cols.items():
            v = z[(z.altitude_target_km == alt) & (z.integration == it)].z
            if len(v) == 0:
                continue
            h, _ = np.histogram(v.clip(-12, 12), bins=bins)
            ax.step(bins[:-1], h / h.sum() / 0.25, where="post", color=c, lw=1, label=f"{it.replace('min', '-min')} (n = {len(v):,})")
        ax.plot(xs, norm.pdf(xs), color="0.3", ls="--", lw=1, label="normal, width 1")
        for t in (-thr, thr):
            ax.axvline(t, color="0.5", ls=":", lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1)
        ax.set_xlabel("z (score of configs/stage3.yaml)")
        ax.set_title(f"target {alt} km")
    axes[0].set_ylabel("Density")
    axes[-1].legend(loc="upper right", fontsize=7)
    fig.savefig(RES / "z_histogram.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

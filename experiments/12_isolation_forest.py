"""Experiments B and C: Isolation Forest against the version 2 detector (exploratory).

  python experiments/12_isolation_forest.py

Question: at the same alarm budget, does an Isolation Forest find planted Ti
enhancements that the threshold detector misses, and does it flag anything
on real data that looks physically different?

Per screened sample (2014-2015 files accepted by the stage 3 detector), the
features are residuals from centred rolling medians (window as configs/stage3.yaml):
  r_ti   Ti - baseline (K)             z_v1  r_ti / dTi
  z_v2   version 2 score               r_te  Te residual / its local robust scatter
  r_ne   log10 Ne residual / its local robust scatter
  log_dti, te_over_ti
Feature sets compared: A [z_v2]; B [z_v1, log_dti]; C [z_v2, r_te, r_ne];
D [r_ti, log_dti, r_te, r_ne, te_over_ti].

Each forest (scikit-learn, 200 trees, 256 samples per tree, seed 0) is fitted
on a random 100,000 real samples. A sample is flagged when its anomaly score
is in the forest's most anomalous tail AND r_ti > 0 (only rises, as for the
detector). The tail is set so the flagged fraction on real data equals that of
the detector (z_v2 >= 3.5): the same alarm budget, so recovery is comparable.

Injection: as experiments/08 (Gaussian in time, dTi unchanged), amplitudes
0 (nothing planted, the chance hit rate) and 200-1,600 K, FWHM 15 and 60 min, 3 quiet sites per file; recovered when any
flagged sample lies within max(FWHM, 15 min) of the centre. Features are
recomputed on the injected series.

Writes results/if_recovery.csv, results/if_overlap.csv, results/if_recovery.png.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from corrected_detection import Stage3Config, detect, rolling_baseline, score, screen_samples  # noqa: E402
from pfisr_io import read_beam_series  # noqa: E402

RES = ROOT / "results"
SETS = {"A: z_v2": ["z_v2"], "B: z_v1 + dTi": ["z_v1", "log_dti"],
        "C: z_v2 + Te + Ne": ["z_v2", "r_te", "r_ne"],
        "D: raw residuals + dTi + Te/Ti": ["r_ti", "log_dti", "r_te", "r_ne", "te_over_ti"]}
AMPLITUDES_K = [0, 200, 400, 800, 1600]  # 0 = nothing planted: chance hit rate
FWHM_MIN = [15, 60]
TRIALS, QUIET_MIN, SEED, N_FIT = 3, 60, 0, 100_000


def local_scaled(t, x, cfg):
    """Residual from a rolling median, divided by its rolling robust scatter."""
    base = rolling_baseline(t, x, cfg)
    r = x - base
    idx = pd.to_datetime(np.asarray(t), unit="s")
    s = 1.4826 * pd.Series(np.abs(r), index=idx).rolling(
        pd.Timedelta(hours=cfg.scatter_window_h), center=True,
        min_periods=cfg.baseline_min_samples).median().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return r / s


def features(df, cfg):
    ok, _ = screen_samples(df, cfg)
    d = df.loc[ok].sort_values("t_mid", kind="stable").drop_duplicates("t_mid").reset_index(drop=True)
    if len(d) < cfg.min_valid_samples:
        return None
    t = d.t_mid.to_numpy()
    d["r_ti"] = d.ti - rolling_baseline(t, d.ti.to_numpy(float), cfg)
    d["z_v1"] = d.r_ti / d.dti
    d["z_v2"] = score(t, d.r_ti, d.dti, cfg)
    d["log_dti"] = np.log10(d.dti)
    d["te_over_ti"] = d["te"] / d["ti"]
    d["r_te"] = local_scaled(t, d["te"].to_numpy(float), cfg)
    with np.errstate(divide="ignore", invalid="ignore"):
        d["r_ne"] = local_scaled(t, np.log10(d["ne"].clip(lower=1).to_numpy(float)), cfg)
    cols = sorted({c for v in SETS.values() for c in v})
    return d.replace([np.inf, -np.inf], np.nan).dropna(subset=cols).reset_index(drop=True)


def main():
    conf = yaml.safe_load(open(ROOT / "configs" / "stage3.yaml"))
    years = set(conf["years"])
    assert not years & {2016}, "development years only"
    cfg = Stage3Config.from_dict(conf)
    assert cfg.scale == "dti_plus_local", "comparison is against detector version 2"
    scr = pd.read_csv(RES / "file_screening.csv")
    raw = ROOT / "data" / "raw" / "amisr"
    files = sorted(f for f in scr.loc[scr["pass"] == True, "file"]  # noqa: E712
                   if int(f[:4]) in years and (raw / f).exists())
    rng = np.random.default_rng(SEED)
    rec_rows, ov_rows = [], []
    for alt in conf["altitudes_km"]:
        series, feats = {}, []
        for f in files:
            try:
                df = read_beam_series(raw / f, alt)
            except Exception as err:  # recorded, not swallowed
                print(f"  skip {f}: {type(err).__name__}: {err}")
                continue
            ev, _, info = detect(df, cfg, mlt=np.zeros(len(df)))
            if info["status"] != "ok":
                continue
            d = features(df, cfg)
            if d is None:
                continue
            series[f] = (df, ev)
            feats.append(d.assign(file=f))
        real = pd.concat(feats, ignore_index=True)
        det_flag = (real.z_v2 >= cfg.z_threshold).to_numpy()
        budget = det_flag.mean()
        print(f"{alt} km: {len(series)} files, {len(real):,} samples, detector flags {budget:.4%}")

        models = {}
        fit_idx = rng.choice(len(real), size=min(N_FIT, len(real)), replace=False)
        for name, cols in SETS.items():
            m = IsolationForest(n_estimators=200, max_samples=256, random_state=SEED).fit(real.loc[fit_idx, cols])
            s = -m.score_samples(real[cols])               # higher = more anomalous
            rise = (real.r_ti > 0).to_numpy()
            q = float(np.clip(1 - budget / max(rise.mean(), 1e-12), 0, 1))  # same flagged fraction overall
            thr = np.quantile(s[rise], q)
            flag = (s >= thr) & rise
            models[name] = (m, cols, thr)
            both = (flag & det_flag).sum()
            only_if = real[flag & ~det_flag]
            ov_rows.append({"altitude_target_km": alt, "feature_set": name, "samples": len(real),
                            "detector_flags": int(det_flag.sum()), "if_flags": int(flag.sum()),
                            "both": int(both), "jaccard": both / max((flag | det_flag).sum(), 1),
                            "if_only": len(only_if),
                            "if_only_frac_te_lt_ti": float((only_if.te_over_ti < 1).mean()) if len(only_if) else np.nan,
                            "if_only_median_r_ti_K": float(only_if.r_ti.median()) if len(only_if) else np.nan,
                            "detector_frac_te_lt_ti": float((real[det_flag].te_over_ti < 1).mean())})

        for i, (f, (df, ev)) in enumerate(series.items(), 1):
            d0 = feats[i - 1]
            t = d0.t_mid.to_numpy()
            quiet = np.ones(len(t), bool)
            for tp in (ev.t_peak if len(ev) else []):
                quiet &= np.abs(t - tp) > QUIET_MIN * 60
            sites = np.flatnonzero(quiet)
            if len(sites) == 0:
                continue
            for A in AMPLITUDES_K:
                for D in FWHM_MIN:
                    for t0 in t[rng.choice(sites, size=min(TRIALS, len(sites)), replace=False)]:
                        x = df.copy()
                        sig = D * 60 / 2.3548
                        x["ti"] = x.ti + A * np.exp(-0.5 * ((x.t_mid - t0) / sig) ** 2)
                        d = features(x, cfg)
                        if d is None:
                            continue
                        near = (np.abs(d.t_mid - t0) <= max(D, 15) * 60).to_numpy()
                        row = {"altitude_target_km": alt, "file": f, "amplitude_K": A, "fwhm_min": D,
                               "detector": bool(((d.z_v2 >= cfg.z_threshold).to_numpy() & near).any())}
                        for name, (m, cols, thr) in models.items():
                            s = -m.score_samples(d[cols])
                            row[name] = bool(((s >= thr) & (d.r_ti > 0).to_numpy() & near).any())
                        rec_rows.append(row)
            if i % 100 == 0:
                print(f"  {alt} km injections: {i}/{len(series)}", flush=True)

    rec = pd.DataFrame(rec_rows)
    methods = ["detector", *SETS]
    out = (rec.groupby(["amplitude_K", "fwhm_min"])[methods].mean().reset_index()
              .melt(id_vars=["amplitude_K", "fwhm_min"], var_name="method", value_name="recovered_frac"))
    out["n"] = out.apply(lambda r: int(((rec.amplitude_K == r.amplitude_K) & (rec.fwhm_min == r.fwhm_min)).sum()), axis=1)
    # paired comparison with the detector: injections found by one and not the other
    pair = []
    for name in SETS:
        pair.append({"method": name, "found_only_by_method": int((rec[name] & ~rec.detector).sum()),
                     "found_only_by_detector": int((~rec[name] & rec.detector).sum()), "injections": len(rec)})
    out.to_csv(RES / "if_recovery.csv", index=False)
    pd.DataFrame(pair).to_csv(RES / "if_paired.csv", index=False)
    ov = pd.DataFrame(ov_rows)
    ov.to_csv(RES / "if_overlap.csv", index=False)
    print(ov.round(3).to_string(index=False))
    print(pd.DataFrame(pair).to_string(index=False))
    print(out.pivot_table(index=["fwhm_min", "amplitude_K"], columns="method", values="recovered_frac").round(2).to_string())
    figure(out)


def figure(out):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})
    # Methods:
    # 1. 2014-2015 PFISR files accepted by the version 2 detector, gates nearest 240 and 275 km, pooled.
    # 2. Isolation Forests (200 trees, 256 samples, seed 0) on four feature sets, fitted on 100,000 real samples.
    # 3. Each forest's threshold set so it flags the same fraction of real samples (rises only) as the detector (z >= 3.5).
    # 4. Gaussian Ti enhancements planted at quiet times, 3 per file and setting; recovered when a flagged sample lies within max(FWHM, 15 min).
    # 5. Points: fraction of planted enhancements recovered by each method; at 0 K nothing is planted, so the value is the chance hit rate.
    sty = {"detector": ("#000000", "o", "-"), "A: z_v2": ("#0072B2", "s", "--"),
           "B: z_v1 + dTi": ("#D55E00", "^", "--"), "C: z_v2 + Te + Ne": ("#009E73", "D", "--"),
           "D: raw residuals + dTi + Te/Ti": ("#CC79A7", "v", "--")}
    fw = sorted(out.fwhm_min.unique())
    fig, axes = plt.subplots(1, len(fw), figsize=(7.2, 2.7), sharey=True)
    for ax, D in zip(np.atleast_1d(axes), fw):
        for j, (mth, (c, mk, ls)) in enumerate(sty.items()):
            q = out[(out.fwhm_min == D) & (out.method == mth)].sort_values("amplitude_K")
            lab = "threshold detector (v2)" if mth == "detector" else f"Isolation Forest {mth}"
            ax.plot(q.amplitude_K * 1.04 ** (j - 2) + 4 * (j - 2) * (q.amplitude_K == 0), q.recovered_frac, marker=mk, ls=ls, color=c, ms=3.5, lw=1, label=lab)
        ax.set_xscale("symlog", linthresh=100)
        ax.set_xticks(AMPLITUDES_K)
        ax.set_xticklabels(["0\n(none)" if a == 0 else str(a) for a in AMPLITUDES_K])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Planted amplitude (K)")
        ax.set_title(f"FWHM {D} min, same alarm budget")
    np.atleast_1d(axes)[0].set_ylabel("Fraction recovered")
    np.atleast_1d(axes)[-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(RES / "if_recovery.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

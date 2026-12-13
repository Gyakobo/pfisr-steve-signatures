"""Stage 4b: injection-recovery and a mirrored-noise false-alarm rate.

  python experiments/08_stage4_injection.py

On every 2014-2015 file that the stage 3 reference detector accepts:

Injection: a Gaussian-in-time Ti enhancement of amplitude A (K) and full
width at half maximum D (min) is added at a random quiet time (no stage 3
event within 60 min, baseline defined), with dTi unchanged. The detector is
rerun; the injection counts as recovered when an event peaks within
max(D, 15 min) of the injected centre. TRIALS sites per file and setting.

False alarms: the series is mirrored about its own rolling baseline
(Ti' = 2 x baseline - Ti), which turns dips into peaks. With symmetric noise,
events found on the mirrored series estimate how often noise alone crosses
the threshold; they are compared with events on the original series.

Writes results/stage4b_injection.csv, results/stage4b_false_alarms.csv and
results/stage4b_efficiency.png.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import beta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from corrected_detection import Stage3Config, detect, rolling_baseline, screen_samples  # noqa: E402
from pfisr_io import read_beam_series  # noqa: E402

RES = ROOT / "results"
AMPLITUDES_K = [100, 200, 400, 800, 1600]
FWHM_MIN = [5, 15, 30, 60]
TRIALS = 3
QUIET_MIN = 60
SEED = 0


def integration(name):
    return name.split("_lp_")[1].split("-")[0].split(".")[0]


def clopper_pearson(k, n, alpha=0.05):
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def main():
    conf = yaml.safe_load(open(ROOT / "configs" / "stage3.yaml"))
    years = set(conf["years"])
    assert not years & {2016}, "stage 4 runs on development years only"
    cfg = Stage3Config.from_dict(conf)
    scr = pd.read_csv(RES / "file_screening.csv")
    raw = ROOT / "data" / "raw" / "amisr"
    files = sorted(f for f in scr.loc[scr["pass"] == True, "file"]  # noqa: E712
                   if int(f[:4]) in years and (raw / f).exists())
    rng = np.random.default_rng(SEED)
    inj, fa = [], []
    for alt in conf["altitudes_km"]:
        for i, f in enumerate(files, 1):
            try:
                df = read_beam_series(raw / f, alt)
            except Exception as err:  # recorded, not swallowed
                print(f"  skip {f}: {type(err).__name__}: {err}")
                continue
            zero = np.zeros(len(df))
            ev, ex, info = detect(df, cfg, mlt=zero)
            if info["status"] != "ok":
                continue
            hours = float(ex.hours.sum())

            # mirrored series for the false-alarm estimate
            ok, _ = screen_samples(df, cfg)
            d = df.loc[ok].sort_values("t_mid", kind="stable").drop_duplicates("t_mid")
            base = rolling_baseline(d.t_mid, d.ti.to_numpy(float), cfg)
            m = d.copy()
            m["ti"] = np.where(np.isfinite(base), 2 * base - d.ti, np.nan)
            ev_m, _, info_m = detect(m.dropna(subset=["ti"]), cfg, mlt=np.zeros(m.ti.notna().sum()))
            fa.append({"altitude_target_km": alt, "file": f, "integration": integration(f),
                       "observed_hours": hours, "events": len(ev),
                       "mirrored_events": len(ev_m) if info_m.get("status") == "ok" else np.nan})

            # quiet injection sites
            t = d.t_mid.to_numpy()
            quiet = np.isfinite(base)
            for tp in ev.t_peak if len(ev) else []:
                quiet &= np.abs(t - tp) > QUIET_MIN * 60
            sites = np.flatnonzero(quiet)
            if len(sites) == 0:
                continue
            for A in AMPLITUDES_K:
                for D in FWHM_MIN:
                    for t0 in t[rng.choice(sites, size=min(TRIALS, len(sites)), replace=False)]:
                        sig = D * 60 / 2.3548
                        x = df.copy()
                        x["ti"] = x.ti + A * np.exp(-0.5 * ((x.t_mid - t0) / sig) ** 2)
                        e2, _, _ = detect(x, cfg, mlt=zero)
                        tol = max(D, 15) * 60
                        hit = bool(len(e2)) and bool((np.abs(e2.t_peak - t0) <= tol).any())
                        inj.append({"altitude_target_km": alt, "file": f, "integration": integration(f),
                                    "amplitude_K": A, "fwhm_min": D, "recovered": hit})
            if i % 50 == 0:
                print(f"  {alt} km: {i}/{len(files)}", flush=True)

    inj = pd.DataFrame(inj)
    g = (inj.groupby(["altitude_target_km", "integration", "amplitude_K", "fwhm_min"])
            .recovered.agg(["sum", "count"]).reset_index())
    ci = [clopper_pearson(k, n) for k, n in zip(g["sum"], g["count"])]
    g = g.rename(columns={"sum": "recovered", "count": "injected"})
    g["efficiency"] = g.recovered / g.injected
    g["lo95"], g["hi95"] = zip(*ci)
    g.to_csv(RES / "stage4b_injection.csv", index=False)

    fa = pd.DataFrame(fa)
    s = (fa.groupby(["altitude_target_km", "integration"])[["observed_hours", "events", "mirrored_events"]]
           .sum().reset_index())
    s["events_per_hour"] = s.events / s.observed_hours
    s["mirrored_events_per_hour"] = s.mirrored_events / s.observed_hours
    s.to_csv(RES / "stage4b_false_alarms.csv", index=False)
    print(s.round(4).to_string(index=False))
    print(g.round(3).to_string(index=False))
    figure(g)


def figure(g):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})
    # Methods:
    # 1. 2014-2015 PFISR files accepted by the stage 3 reference detector; gates nearest 240 and 275 km.
    # 2. A Gaussian-in-time Ti enhancement (amplitude A, FWHM D) added at random quiet times (no event within 60 min), dTi unchanged; 3 sites per file and setting.
    # 3. Detector rerun; recovered when an event peaks within max(D, 15 min) of the injected centre.
    # 4. Points: fraction recovered, pooled over both altitudes, offset slightly in amplitude by width; bars: Clopper-Pearson 95% intervals.
    ints = sorted(g.integration.unique(), key=lambda s: int(s.replace("min", "")))
    p = g.groupby(["integration", "amplitude_K", "fwhm_min"])[["recovered", "injected"]].sum().reset_index()
    fig, axes = plt.subplots(1, len(ints), figsize=(7.2, 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    cols = ["#CC79A7", "#009E73", "#0072B2", "#000000"]
    marks = ["v", "s", "o", "D"]
    for ax, it in zip(axes, ints):
        for j, (D, c, mk) in enumerate(zip(FWHM_MIN, cols, marks)):
            q = p[(p.integration == it) & (p.fwhm_min == D)]
            eff = q.recovered / q.injected
            lo, hi = zip(*[clopper_pearson(k, n) for k, n in zip(q.recovered, q.injected)])
            x = q.amplitude_K * 1.07 ** (j - 1.5)  # small offset so the widths do not overlap
            ax.errorbar(x, eff, yerr=[eff - np.array(lo), np.array(hi) - eff], fmt=mk + "-",
                        color=c, ms=3.5, lw=1, elinewidth=0.7, capsize=0, label=f"FWHM {D} min")
        ax.set_xscale("log")
        ax.set_xticks(AMPLITUDES_K)
        ax.set_xticklabels([str(a) for a in AMPLITUDES_K])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"{it.replace('min', '-min')} integration")
        ax.set_xlabel("Injected amplitude (K)")
    axes[0].set_ylabel("Fraction recovered")
    axes[-1].legend(loc="lower right")
    fig.savefig(RES / "stage4b_efficiency.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import matplotlib.ticker  # noqa: F401
    main()

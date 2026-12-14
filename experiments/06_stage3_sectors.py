"""Stage 3: occurrence by MLT sector, with a file-level bootstrap, and the MLT figure.

  python experiments/06_stage3_sectors.py

Reads results/stage3_events_*km.csv, stage3_exposure_*km.csv and
stage3_rate_by_mlt.csv. Writes results/stage3_rate_by_mlt_sector.csv (rates by
6 h sector, 95% intervals from resampling whole files, which keeps events from
one experiment together), results/stage3_sector_ratios.csv (post- / pre-midnight
rate ratio), results/stage3_stratified_ratios.csv (post/pre-midnight and
night/day ratios, crude and Mantel-Haenszel stratified by integration time) and
results/stage3_rate_by_mlt.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SECTORS = {"pre-midnight 18-24": range(18, 24), "post-midnight 0-6": range(0, 6),
           "morning 6-12": range(6, 12), "afternoon 12-18": range(12, 18)}
N_BOOT, SEED = 2000, 0


def sector_table(alt, rng):
    ev = pd.read_csv(RES / f"stage3_events_{alt}km.csv")
    ex = pd.read_csv(RES / f"stage3_exposure_{alt}km.csv")
    files = ex.file.unique()
    ev["h"] = np.floor(ev.mlt_peak).astype(int)
    E = pd.crosstab(ev.file, ev.h).reindex(index=files, columns=range(24), fill_value=0).to_numpy()
    H = (ex.pivot_table(index="file", columns="mlt_hour", values="hours", aggfunc="sum")
         .reindex(index=files, columns=range(24)).fillna(0).to_numpy())
    boot = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(files), len(files))
        e, h = E[i].sum(0), H[i].sum(0)
        boot.append({s: e[list(r)].sum() / h[list(r)].sum() for s, r in SECTORS.items()})
    boot = pd.DataFrame(boot)
    rows = [{"altitude_target_km": alt, "mlt_sector": s, "events": int(E[:, list(r)].sum()),
             "observed_hours": round(float(H[:, list(r)].sum()), 1),
             "rate_per_hour": E[:, list(r)].sum() / H[:, list(r)].sum(),
             "boot_lo95": boot[s].quantile(0.025), "boot_hi95": boot[s].quantile(0.975)}
            for s, r in SECTORS.items()]
    ratio_boot = boot["post-midnight 0-6"] / boot["pre-midnight 18-24"]
    ratio = {"altitude_target_km": alt,
             "post_over_pre_midnight": rows[1]["rate_per_hour"] / rows[0]["rate_per_hour"],
             "boot_lo95": ratio_boot.quantile(0.025), "boot_hi95": ratio_boot.quantile(0.975),
             "files": len(files), "events": len(ev)}
    return rows, ratio


def figure():
    rate = pd.read_csv(RES / "stage3_rate_by_mlt.csv")
    sty = {240: dict(color="#0072B2", marker="o", dx=-0.17, fill=True, ls="-"),
           275: dict(color="#D55E00", marker="s", dx=0.17, fill=False, ls="--")}
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})
    # Methods:
    # 1. PFISR long-pulse fitted files from 2014-2015 passing screening (R1 up-B beam, R2 Ti present, R3 >= 30 valid samples); beam 64157, gate nearest each target altitude.
    # 2. Samples screened: Ti and dTi finite, dTi > 0, 0 < Ti < 20,000 K, dTi/Ti <= 0.5.
    # 3. z = (Ti - centred 2 h rolling median) / dTi; samples with z >= 3.5 less than 30 min apart form one event.
    # 4. Events binned by AACGM MLT of their peak and divided by observed hours of screened samples in the same MLT hour.
    # 5. Error bars: exact Poisson (Garwood) 95% intervals per hour, ignoring clustering within experiments.
    # 6. Lower panel: observed hours per MLT hour, the denominator of the upper panel.
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True,
                               gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.12))
    for ax in (a, b):
        ax.axvspan(-0.5, 5.5, color="0.93", zorder=0, lw=0)
    gate = {}
    for alt, s in sty.items():
        r = rate[rate.altitude_target_km == alt]
        g = pd.read_csv(RES / f"stage3_events_{alt}km.csv").gate_alt_km.round()
        gate[alt] = f"{int(g.min())} km gate" if g.nunique() == 1 else f"{int(g.min())}-{int(g.max())} km gate"
        a.errorbar(r.mlt_hour + s["dx"], r.rate_per_hour,
                   yerr=[r.rate_per_hour - r.rate_lo95, r.rate_hi95 - r.rate_per_hour],
                   fmt=s["marker"], ms=4, color=s["color"], elinewidth=0.8, capsize=0, mew=1,
                   mfc=s["color"] if s["fill"] else "white",
                   label=f"{gate[alt]} (target {alt} km)")
        b.step(np.r_[r.mlt_hour - 0.5, 23.5], np.r_[r.observed_hours, r.observed_hours.iloc[-1]],
               where="post", color=s["color"], lw=1.2, ls=s["ls"])
    a.set_ylabel("Events per observed hour")
    a.set_ylim(0, rate.rate_hi95.max() * 1.25)
    a.set_title("Ti-enhancement rate by magnetic local time, 2014-2015")
    a.text(2.5, a.get_ylim()[1] * 0.95, "post-midnight\n(0-6 MLT)", ha="center", va="top", fontsize=8, color="#6B6B6B")
    a.legend(loc="upper right", ncol=2, handletextpad=0.3, columnspacing=1.0)
    b.set_ylabel("Observed\nhours")
    b.set_xlabel("Magnetic local time (AACGM), hour")
    b.set_xlim(-0.6, 23.6)
    b.set_xticks(range(0, 24, 3))
    for ax, l, dy in ((a, "a", 1.02), (b, "b", 1.04)):
        ax.text(-0.08, dy, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    fig.savefig(RES / "stage3_rate_by_mlt.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


CONTRASTS = {"post_over_pre_midnight": (list(range(0, 6)), list(range(18, 24))),
             "night_over_day": (list(range(18, 24)) + list(range(0, 6)), list(range(6, 18)))}


def integration(name):
    return name.split("_lp_")[1].split("-")[0].split(".")[0]


def mh_ratio(E, H, strata, num, den):
    """Mantel-Haenszel rate ratio of sector `num` to sector `den`, pooled over strata.

    E, H: events and observed hours, files x 24 MLT hours; strata: label per file.
    RR = sum_s(e1 h0 / T) / sum_s(e0 h1 / T), with T = h0 + h1 in stratum s.
    """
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


def stratified_table(alt, rng):
    """Sector contrasts crude and stratified by integration time (1, 3, 5 min).

    Fast modes are run mostly in campaigns, which observers start when activity is
    high, and make up a larger share of nightside hours; stratifying compares like
    with like. Intervals: whole-file bootstrap.
    """
    ev = pd.read_csv(RES / f"stage3_events_{alt}km.csv")
    ex = pd.read_csv(RES / f"stage3_exposure_{alt}km.csv")
    files = ex.file.unique()
    strata = np.array([integration(f) for f in files])
    ev["h"] = np.floor(ev.mlt_peak).astype(int)
    E = pd.crosstab(ev.file, ev.h).reindex(index=files, columns=range(24), fill_value=0).to_numpy()
    H = (ex.pivot_table(index="file", columns="mlt_hour", values="hours", aggfunc="sum")
         .reindex(index=files, columns=range(24)).fillna(0).to_numpy())
    one = np.zeros(len(files), dtype=int)
    rows = []
    for name, (num, den) in CONTRASTS.items():
        for kind, st in (("crude", one), ("by_integration", strata)):
            est = mh_ratio(E, H, st, num, den)
            boot = []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(files), len(files))
                boot.append(mh_ratio(E[i], H[i], st[i], num, den))
            rows.append({"altitude_target_km": alt, "contrast": name, "adjustment": kind, "ratio": est,
                         "boot_lo95": np.nanquantile(boot, 0.025), "boot_hi95": np.nanquantile(boot, 0.975)})
        for it in sorted(np.unique(strata)):
            m = strata == it
            rows.append({"altitude_target_km": alt, "contrast": name, "adjustment": f"only_{it}",
                         "ratio": mh_ratio(E[m], H[m], one[m], num, den),
                         "events": int(E[m].sum()), "observed_hours": round(float(H[m].sum()), 1)})
    return rows


def main():
    rng = np.random.default_rng(SEED)
    rows, ratios = [], []
    for alt in (240, 275):
        r, q = sector_table(alt, rng)
        rows += r
        ratios.append(q)
    pd.DataFrame(rows).to_csv(RES / "stage3_rate_by_mlt_sector.csv", index=False)
    pd.DataFrame(ratios).to_csv(RES / "stage3_sector_ratios.csv", index=False)
    strat = pd.DataFrame([r for alt in (240, 275) for r in stratified_table(alt, rng)])
    strat.to_csv(RES / "stage3_stratified_ratios.csv", index=False)
    print(strat.round(3).to_string(index=False))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(ratios).round(3).to_string(index=False))
    figure()


if __name__ == "__main__":
    main()

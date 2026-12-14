"""Poster-style MLT figures (the 2023 CEDAR poster's Figure 7 layout) for each method.

  python experiments/18_poster_mlt_figures.py

Needs results from experiments 01 (both altitudes), 05, 10 and 14. Writes
docs/figures/poster_mlt_original.png, poster_mlt_corrected.png and
poster_mlt_network.png. Top panel: each candidate by AACGM MLT; bottom panel:
raw counts per 3 h MLT bin. Counts are not divided by observing time, as on the
poster; experiment 17 gives the rates.

The poster's two-altitude filter is kept (a 275 km candidate needs a 240 km
candidate in the same file within 30 min). Its Swarm filter is not: the Swarm
selections came from the original repository, which this analysis does not use.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
WINDOW_S = 1800
SECTOR = "#B23A48"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})


def mlt_mapper(win):
    c = ((win.t_start + win.t_end) / 2).to_numpy(float)
    off = (((win.mlt_centre - (c % 86400) / 3600) + 12) % 24 - 12).to_numpy()
    o = np.argsort(c)
    return lambda t: (((np.asarray(t, float) % 86400) / 3600) + np.interp(t, c[o], off[o])) % 24


def confirmed(a275, a240, t):
    """275 km rows with a 240 km row in the same file within 30 min."""
    m = a275.reset_index().merge(a240[["file", t]].rename(columns={t: "t240"}), on="file")
    return a275.loc[sorted(set(m.loc[(m[t] - m.t240).abs() <= WINDOW_S, "index"]))]


def poster(x, y, title, ylabel, color, marker, path, logy=False, note=None):
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True,
                               gridspec_kw=dict(hspace=0.12, height_ratios=[1.25, 1]))
    for ax in (a, b):
        for v in range(0, 25, 6):
            ax.axvline(v, color=SECTOR, lw=0.9, zorder=1)
    a.scatter(x, y, s=9, color=color, marker=marker, alpha=0.6 if len(x) > 300 else 0.9, lw=0, zorder=3)
    if logy:
        a.set_yscale("log")
        a.yaxis.set_major_locator(LogLocator(10))
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$10^{{{int(round(np.log10(v)))}}}$"))
    a.set_ylabel(ylabel)
    a.set_title(title)
    a.margins(y=0.06)
    if note:
        a.text(0.995, 0.97, note, transform=a.transAxes, ha="right", va="top", fontsize=8, color="#6B6B6B")
    k = np.bincount((np.asarray(x) // 3).astype(int) % 8, minlength=8)
    b.bar(np.arange(8) * 3 + 1.5, k, width=3, color=color, edgecolor="white", lw=0.8, zorder=2)
    for i, v in enumerate(k):
        b.text(i * 3 + 1.5, v, f"{v}", ha="center", va="bottom", fontsize=7)
    b.set_ylim(0, k.max() * 1.18)
    b.set_ylabel("Count per 3 h MLT")
    b.set_xlim(0, 24)
    b.set_xticks(range(0, 25, 3))
    b.set_xlabel("Magnetic local time (AACGM), hour")
    fig.align_ylabels([a, b])
    fig.savefig(path)
    plt.close(fig)
    return k


def main():
    win = pd.read_csv(RES / "ssl_scores.csv")
    mlt_of = mlt_mapper(win)

    # Original method: per-file 3.5-sigma peak finder, all 836 files, 2014-2016.
    old = confirmed(pd.read_csv(RES / "legacy_rerun_275km.csv"), pd.read_csv(RES / "legacy_rerun_240km.csv"), "t_mid")
    old = old.drop_duplicates(["file", "t_start"]).copy()
    old["mlt"] = mlt_of(old.t_mid)
    k = poster(old.mlt, old.ti, f"Original method: Ti at 275 km, confirmed at 240 km (2014–2016, n = {len(old):,})",
               "Ion temperature (K)", "#E69F00", "o", FIG / "poster_mlt_original.png", logy=True,
               note=f"{int((old.ti > 2e4).sum())} peaks above 20,000 K")
    print("original", len(old), k.tolist())

    # Corrected detector v2: development years (05) and the 2016 test (10).
    e275 = pd.concat([pd.read_csv(RES / f"stage{s}_events_275km.csv") for s in (3, 7)], ignore_index=True)
    e240 = pd.concat([pd.read_csv(RES / f"stage{s}_events_240km.csv") for s in (3, 7)], ignore_index=True)
    v2 = confirmed(e275, e240, "t_peak")
    k = poster(v2.mlt_peak, v2.ti_peak_K, f"Corrected detector: Ti at 275 km, confirmed at 240 km (2014–2016, n = {len(v2)})",
               "Ion temperature (K)", "#0072B2", "s", FIG / "poster_mlt_corrected.png")
    print("corrected", len(v2), k.tolist())

    # Network: windows in the top 1% of the adjusted score (threshold from 2014-2015);
    # overlapping kept windows in a file merged into one episode, drawn at its best window.
    thr = win.loc[win.year.isin([2014, 2015]), "anomaly_adj"].quantile(0.99)
    top = win[win.anomaly_adj >= thr].sort_values(["file", "t_start"]).copy()
    top["episode"] = ((top.file != top.file.shift()) | (top.t_start > top.t_end.shift())).cumsum()
    ep = top.loc[top.groupby("episode").anomaly_adj.idxmax()]
    k = poster(ep.mlt_centre, ep.anomaly_adj,
               f"Neural network: most unusual episodes (top 1% of windows, 2014–2016, n = {len(ep)})",
               "Adjusted anomaly score", "#009E73", "D", FIG / "poster_mlt_network.png")
    print("network", len(top), "windows,", len(ep), "episodes", k.tolist())


if __name__ == "__main__":
    main()

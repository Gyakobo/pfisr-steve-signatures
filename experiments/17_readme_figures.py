"""Make the README's figures and model table from existing results.

  python experiments/17_readme_figures.py

Needs results from experiments 01 (both altitudes), 05, 14 and 16, and
models/ssl_mae.pt. Writes docs/figures/mlt_three_methods.png,
docs/figures/model_training_kp.png, results/mlt_comparison_2014_2015.csv,
results/nn_top1pct_by_mlt_2014_2015.csv and results/model_parameters.csv.

MLT for the original method's peaks is interpolated in time from the AACGM MLT
already computed for the windows (results/ssl_scores.csv), which agrees with
direct AACGM values to about 0.1 h; no extra dependency is needed.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import beta, chi2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight"})


def garwood(k):
    k = np.asarray(k)
    return np.where(k > 0, chi2.ppf(0.025, 2 * k) / 2, 0), chi2.ppf(0.975, 2 * (k + 1)) / 2


def clopper(k, n):
    lo = np.array([beta.ppf(0.025, a, b - a + 1) if a > 0 else 0 for a, b in zip(k, n)])
    hi = np.array([beta.ppf(0.975, a + 1, b - a) if a < b else 1 for a, b in zip(k, n)])
    return lo, hi


def mlt_mapper(win):
    c = ((win.t_start + win.t_end) / 2).to_numpy(float)
    off = (((win.mlt_centre - (c % 86400) / 3600) + 12) % 24 - 12).to_numpy()
    o = np.argsort(c)
    return lambda t: (((np.asarray(t, float) % 86400) / 3600) + np.interp(t, c[o], off[o])) % 24


def comparison_tables(win):
    mlt_of = mlt_mapper(win)
    rows = []
    for alt in (240, 275):
        ex = pd.read_csv(RES / f"stage3_exposure_{alt}km.csv")
        hours = ex.groupby("mlt_hour").hours.sum().reindex(range(24), fill_value=0)
        old = pd.read_csv(RES / f"legacy_rerun_{alt}km.csv")
        old = old[old.file.isin(set(ex.file))]
        k_old = np.bincount(np.floor(mlt_of(old.t_mid)).astype(int) % 24, minlength=24)
        ev = pd.read_csv(RES / f"stage3_events_{alt}km.csv")
        k_new = np.bincount(np.floor(ev.mlt_peak).astype(int) % 24, minlength=24)
        rows += [{"alt": alt, "mlt": h, "hours": hours[h], "old_peaks": int(k_old[h]), "v2_events": int(k_new[h])}
                 for h in range(24)]
    cmp = pd.DataFrame(rows)
    dev = win[win.year.isin([2014, 2015])].copy()
    dev["top"] = dev.anomaly_adj >= dev.anomaly_adj.quantile(0.99)
    nn = (dev.assign(mlt=np.floor(dev.mlt_centre).astype(int) % 24).groupby("mlt")
             .agg(windows=("top", "size"), top=("top", "sum")).reindex(range(24), fill_value=0).reset_index())
    cmp.to_csv(RES / "mlt_comparison_2014_2015.csv", index=False)
    nn.to_csv(RES / "nn_top1pct_by_mlt_2014_2015.csv", index=False)
    return cmp, nn


def figure_mlt(cmp, nn):
    # Methods:
    # 1. PFISR long-pulse files from 2014-2015 accepted by the corrected detector; field-aligned beam, gates nearest 240 and 275 km.
    # 2. (a) Original method (per-file 3.5-sigma peakdet, Ti < dTi screen) rerun on freshly downloaded files; peaks per observed hour by AACGM MLT.
    # 3. (b) Corrected detector, version 2; events per observed hour. (a, b) Exact Poisson 95% intervals.
    # 4. (c) Self-supervised network: share of 2 h windows (by centre MLT) in the top 1% of the adjusted anomaly score; Clopper-Pearson 95% intervals.
    # 5. Shading: 0-6 MLT.
    sty = {240: dict(color="#0072B2", marker="o", dx=-0.15, mfc="#0072B2"),
           275: dict(color="#D55E00", marker="s", dx=0.15, mfc="white")}
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.6), sharex=True, gridspec_kw=dict(hspace=0.32))
    for ax, col, title in ((axes[0], "old_peaks", "(a) Original method: per-file 3.5-sigma peak finder, on fresh data"),
                           (axes[1], "v2_events", "(b) Corrected detector (version 2)")):
        ax.axvspan(-0.5, 5.5, color="0.93", lw=0, zorder=0)
        for alt, s in sty.items():
            d = cmp[cmp.alt == alt]
            r = d[col] / d.hours
            lo, hi = garwood(d[col])
            ax.errorbar(d.mlt + s["dx"], r, yerr=[r - lo / d.hours, hi / d.hours - r], fmt=s["marker"], ms=3.5,
                        color=s["color"], mfc=s["mfc"], mew=1, elinewidth=0.7, capsize=0,
                        label=f"target {alt} km ({int(d[col].sum()):,} in total)")
        ax.set_title(title)
        ax.set_ylabel("Per observed hour")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
        ax.legend(loc="upper center", ncol=2)
    ax = axes[2]
    ax.axvspan(-0.5, 5.5, color="0.93", lw=0, zorder=0)
    p = nn.top / nn.windows
    lo, hi = clopper(nn.top, nn.windows)
    ax.errorbar(nn.mlt, 100 * p, yerr=[100 * (p - lo), 100 * (hi - p)], fmt="D", ms=3.5, color="#009E73",
                elinewidth=0.7, capsize=0, label=f"top-1% windows ({int(nn.top.sum())} of {int(nn.windows.sum()):,})")
    ax.axhline(1, color="0.5", ls=":", lw=0.8)
    ax.text(13.5, 1.08, "1%: no MLT preference", ha="center", va="bottom", fontsize=7, color="#6B6B6B")
    ax.set_title("(c) Self-supervised neural network: most unusual 2 h windows")
    ax.set_ylabel("Share of windows (%)")
    ax.set_ylim(0, max(5.6, 100 * hi.max() * 1.15))
    ax.legend(loc="upper center")
    ax.set_xlabel("Magnetic local time (AACGM), hour")
    ax.set_xlim(-0.6, 23.6)
    ax.set_xticks(range(0, 24, 3))
    fig.savefig(FIG / "mlt_three_methods.png")
    plt.close(fig)


def figure_training_kp():
    tr = pd.read_csv(RES / "ssl_training.csv")
    kl = pd.read_csv(RES / "kp_by_level.csv")
    # Methods:
    # 1. (a) Masked-reconstruction loss per epoch; training: 2014-2015 nights; validation: 20% of nights held out. Dot: epoch kept.
    # 2. (b) Windows from 2014-2016 grouped by GFZ Kp at the window centre; share in the top 1% of the adjusted score; Clopper-Pearson 95% intervals.
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.35))
    a.plot(tr.epoch, tr.train_loss, color="#0072B2", lw=1.2, label="training nights")
    a.plot(tr.epoch, tr.val_loss, color="#D55E00", lw=1.2, ls="--", label="held-out nights (dot: kept)")
    be = tr.val_loss.idxmin()
    a.plot(tr.epoch[be], tr.val_loss[be], "o", color="#D55E00", ms=4)
    a.set_xlabel("Epoch")
    a.set_ylabel("Reconstruction loss")
    a.set_title("(a) Training the network")
    a.legend(loc="center right")
    x = np.arange(len(kl))
    k = (kl.share_top1pct * kl.windows).round().astype(int)
    lo, hi = clopper(k, kl.windows)
    b.bar(x, 100 * kl.share_top1pct, color="#009E73", width=0.6)
    b.errorbar(x, 100 * kl.share_top1pct, yerr=[100 * (kl.share_top1pct - lo), 100 * (hi - kl.share_top1pct)],
               fmt="none", ecolor="0.2", elinewidth=0.8, capsize=0)
    b.set_xticks(x)
    b.set_xticklabels([f"{l}\n{w:,}" for l, w in zip(kl.kp_level, kl.windows)])
    b.set_xlabel("Kp (windows per group below)")
    b.set_ylabel("Windows in top 1% (%)")
    b.set_title("(b) Unusual windows rise with Kp")
    fig.savefig(FIG / "model_training_kp.png")
    plt.close(fig)


def parameter_table():
    import torch
    sd = torch.load(ROOT / "models" / "ssl_mae.pt", map_location="cpu", weights_only=False)["state_dict"]
    rows = []
    for k, v in sd.items():
        kind = ("convolution kernel" if v.ndim == 3 else "linear weight matrix" if v.ndim == 2
                else "group-norm scale" if k.endswith("norm.weight") else "group-norm shift" if k.endswith("norm.bias")
                else "bias")
        rows.append({"tensor": k, "shape": " x ".join(map(str, v.shape)), "parameters": int(v.numel()), "kind": kind})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "model_parameters.csv", index=False)
    print(t.groupby("kind").agg(tensors=("tensor", "size"), parameters=("parameters", "sum")).to_string())
    print("total parameters", t.parameters.sum())


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    win = pd.read_csv(RES / "ssl_scores.csv")
    cmp, nn = comparison_tables(win)
    figure_mlt(cmp, nn)
    figure_training_kp()
    parameter_table()


if __name__ == "__main__":
    main()

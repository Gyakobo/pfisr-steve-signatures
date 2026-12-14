"""Pictures of the trained network's weights.

  python experiments/19_weight_figures.py

Needs models/ssl_mae.pt and PyTorch. Writes docs/figures/nn_weight_matrices.png
(all nine weight matrices as heatmaps) and docs/figures/nn_weight_summary.png
(how far training moved each layer from its starting weights, what the input
layer weighs, and which time step each convolution block weighs).

The starting weights are rebuilt by seeding PyTorch as experiments/14 does
(torch.manual_seed(seed) right before building the model) and are checked: the
embedding layer, which no loss reaches, must come out bit-identical.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ssl_model import MaskedAutoencoder  # noqa: E402

FIG = ROOT / "docs" / "figures"
CMAP = "RdBu_r"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
MEASURED = ["Ti", "z", "Te", "Ne", "Te/Ti"]
SETTINGS = ["1-min", "3-min", "5-min", "cal", "fitcal", "plain"]
BLOCKS = [("enc.0", "Encoder block 1, dilation 1"), ("enc.1", "Encoder block 2, dilation 2"),
          ("enc.2", "Encoder block 3, dilation 4"), ("enc.3", "Encoder block 4, dilation 8"),
          ("dec.0", "Decoder block 1, dilation 1"), ("dec.1", "Decoder block 2, dilation 2")]


def load():
    ck = torch.load(ROOT / "models" / "ssl_mae.pt", map_location="cpu", weights_only=False)
    sd = {k: v.numpy() for k, v in ck["state_dict"].items()}
    n_ch = sd["dec.2.weight"].shape[0]
    torch.manual_seed(ck["args"]["seed"])
    m0 = MaskedAutoencoder(n_ch, width=ck["args"]["width"])
    sd0 = {k: v.detach().numpy() for k, v in m0.state_dict().items()}
    assert np.array_equal(sd0["to_emb.weight"], sd["to_emb.weight"]), "starting weights not reproduced"
    return sd, sd0


def conv_tile(w):
    gap = np.full((w.shape[0], 4), np.nan)
    return np.hstack([w[:, :, 0], gap, w[:, :, 1], gap, w[:, :, 2]])


def heatmaps(sd):
    fig = plt.figure(figsize=(7.2, 9.6))
    gs = GridSpec(4, 6, figure=fig, height_ratios=[1.15, 1, 1, 1], hspace=0.62, wspace=0.9)

    def show(ax, m, v, title):
        im = ax.imshow(m, cmap=CMAP, vmin=-v, vmax=v, aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=8)
        ax.tick_params(length=0)
        return im

    a = fig.add_subplot(gs[0, 0:2])
    im0 = show(a, sd["inp.weight"][:, :, 0], 0.25, "Input layer (2,112)")
    a.set_xticks([7.5, 23.5])
    a.set_xticklabels(["16 values", "16 seen-masks"])
    a.axvline(15.5, color="k", lw=0.6)
    a.set_yticks([])
    a.set_ylabel("64 features")
    b = fig.add_subplot(gs[0, 2:4])
    show(b, sd["to_emb.weight"], 0.25, "Embedding layer (2,080)")
    b.set_xticks([])
    b.set_yticks([])
    b.set_xlabel("64 features")
    b.set_ylabel("32 outputs")
    c = fig.add_subplot(gs[0, 4:6])
    show(c, sd["dec.2.weight"][:, :, 0], 0.25, "Output layer (1,040)")
    c.set_xticks([])
    c.set_yticks([4.5, 14.5])
    c.set_yticklabels(["10 measured", "6 settings"], rotation=90, va="center")
    c.axhline(9.5, color="k", lw=0.6)
    c.set_xlabel("64 features")
    cb = fig.colorbar(im0, ax=[a, b, c], fraction=0.025, pad=0.02)
    cb.set_label("Weight", fontsize=7)
    axs = []
    for i, (k, t) in enumerate(BLOCKS):
        ax = fig.add_subplot(gs[1 + i // 2, (i % 2) * 3:(i % 2) * 3 + 3])
        axs.append(ax)
        im1 = show(ax, conv_tile(sd[k + ".conv.weight"]), 0.12, f"{t} (12,480)")
        ax.set_xticks([31.5, 99.5, 167.5])
        ax.set_xticklabels(["earlier step", "same step", "later step"])
        ax.set_yticks([])
        if i % 2 == 0:
            ax.set_ylabel("64 out")
    cb = fig.colorbar(im1, ax=axs, fraction=0.025, pad=0.02, extend="both")
    cb.set_label("Weight", fontsize=7)
    fig.savefig(FIG / "nn_weight_matrices.png")
    plt.close(fig)


def summary(sd, sd0):
    def rel(k, rows=slice(None)):
        return float(np.linalg.norm(sd[k][rows] - sd0[k][rows]) / np.linalg.norm(sd0[k][rows]))

    chg = ([("Input", rel("inp.weight"))] + [(f"Encoder {i + 1}", rel(f"enc.{i}.conv.weight")) for i in range(4)]
           + [("Embedding", rel("to_emb.weight"))]
           + [(f"Decoder {i + 1}", rel(f"dec.{i}.conv.weight")) for i in range(2)]
           + [("Output, measured", rel("dec.2.weight", slice(0, 10))),
              ("Output, settings", rel("dec.2.weight", slice(10, 16)))])
    for n, r in chg:
        print(f"{n:18s} change {r:.3f}")
    imp = np.linalg.norm(sd["inp.weight"][:, :16, 0], axis=0)
    taps = np.array([[np.abs(sd[f"{k}.conv.weight"][:, :, t]).mean() for t in range(3)] for k, _ in BLOCKS])

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1.15], hspace=0.55, wspace=0.55)
    a = fig.add_subplot(gs[:, 0])
    lab = [n for n, _ in chg][::-1]
    val = np.array([r for _, r in chg])[::-1]
    a.barh(range(len(val)), val, color=["#BBBBBB" if v < 0.01 else "#009E73" for v in val], height=0.65)
    a.set_yticks(range(len(val)))
    a.set_yticklabels(lab)
    for i, v in enumerate(val):
        a.text(v + 0.015, i, "unchanged" if v < 0.01 else f"{v:.2f}", va="center", fontsize=7,
               color="#6B6B6B" if v < 0.01 else "black")
    a.set_xlim(0, 1.0)
    a.set_xlabel("Change from starting weights\n(‖W − W₀‖ / ‖W₀‖)")
    a.set_title("How much training changed each layer")
    a.text(-0.55, 1.02, "a", transform=a.transAxes, fontweight="bold", fontsize=10)

    b = fig.add_subplot(gs[0, 1])
    x = np.arange(16)
    b.bar(x, imp, color=["#0072B2"] * 5 + ["#D55E00"] * 5 + ["#999999"] * 6, width=0.7)
    b.set_xticks(x)
    b.set_xticklabels(MEASURED * 2 + SETTINGS, rotation=90)
    b.set_ylabel("Input weight size\n(L2 norm)")
    b.set_ylim(0, 1.25)
    for xx, t, cc in ((2, "240 km", "#0072B2"), (7, "275 km", "#D55E00"), (12.5, "file settings", "#6B6B6B")):
        b.text(xx, 1.17, t, ha="center", fontsize=7, color=cc)
    b.set_title("What the input layer weighs")
    b.text(-0.3, 1.02, "b", transform=b.transAxes, fontweight="bold", fontsize=10)

    c = fig.add_subplot(gs[1, 1])
    for t, (mk, cc, nm) in enumerate([("o", "#56B4E9", "earlier step"), ("s", "#000000", "same step"),
                                      ("^", "#E69F00", "later step")]):
        c.plot(range(6), taps[:, t] * 1000, marker=mk, color=cc, lw=1, ms=4, label=nm)
    c.set_xticks(range(6))
    c.set_xticklabels(["Enc 1", "Enc 2", "Enc 3", "Enc 4", "Dec 1", "Dec 2"])
    c.set_ylabel("Mean |weight| (×10⁻³)")
    c.set_ylim(36, 45)
    c.legend(loc="lower left", ncol=3, handlelength=1.5, columnspacing=0.8)
    c.set_title("Which time step each block weighs")
    c.text(-0.3, 1.02, "c", transform=c.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(FIG / "nn_weight_summary.png")
    plt.close(fig)


def main():
    sd, sd0 = load()
    heatmaps(sd)
    summary(sd, sd0)


if __name__ == "__main__":
    main()

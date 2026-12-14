"""Train the self-supervised masked-reconstruction model (PyTorch, GPU if present).

  python experiments/14_train_ssl.py            # defaults below
  python experiments/14_train_ssl.py --epochs 60

Train on 2014, validate on 2015 (split by year, so windows from one night never
sit on both sides); 2016 is scored but never used for fitting or model choice.
Normalisation statistics come from the training year only.

Writes models/ssl_mae.pt (weights, normalisation, settings), results/ssl_training.csv
(loss per epoch), data/processed/ssl_embeddings.npy, results/ssl_scores.csv
(window metadata + anomaly score + split) and results/ssl_summary.csv: how
detector-event windows rank by anomaly score (ROC AUC per split), a
description of what the model finds unusual, not a validation against STEVE.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ssl_model import MaskedAutoencoder, anomaly_scores, masked_loss, normalise  # noqa: E402

RES = ROOT / "results"
SPLIT = {2014: "train", 2015: "val", 2016: "test"}


def auc(score, label):
    """ROC AUC by ranks (ties averaged); NaN when one class is absent."""
    label = np.asarray(label, bool)
    if label.all() or not label.any():
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = label.sum(), (~label).sum()
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hide", type=float, default=0.3, help="fraction of bins hidden per window")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    d = np.load(ROOT / "data" / "processed" / "windows.npz")
    X = d["X"]
    meta = pd.read_csv(RES / "windows_meta.csv")
    assert len(meta) == len(X), "windows.npz and windows_meta.csv disagree; rebuild with 13_build_windows.py"
    meta["split"] = meta.year.map(SPLIT).fillna("other")
    tr = (meta.split == "train").to_numpy()
    va = (meta.split == "val").to_numpy()
    _, _, stats = normalise(X[tr])
    Xn, obs, _ = normalise(X, stats)
    xt, ot = torch.from_numpy(Xn).to(dev), torch.from_numpy(obs).to(dev)
    print(f"device {dev}; windows train {tr.sum():,}, val {va.sum():,}, all {len(X):,}")

    model = MaskedAutoencoder(X.shape[-1], width=a.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    tr_idx, va_idx = np.flatnonzero(tr), np.flatnonzero(va)
    hist, best, best_state = [], np.inf, None
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = np.random.permutation(tr_idx)
        tot = 0.0
        for i in range(0, len(perm), a.batch):
            b = torch.from_numpy(perm[i:i + a.batch]).to(dev)
            loss = masked_loss(model, xt[b], ot[b], a.hide, gen)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            vgen = torch.Generator(device=dev).manual_seed(1234)
            vl = np.mean([masked_loss(model, xt[torch.from_numpy(va_idx[i:i + 1024]).to(dev)],
                                      ot[torch.from_numpy(va_idx[i:i + 1024]).to(dev)], a.hide, vgen).item()
                          for i in range(0, len(va_idx), 1024)]) if len(va_idx) else np.nan
        hist.append({"epoch": ep, "train_loss": tot / max(len(perm), 1), "val_loss": vl})
        print(f"epoch {ep:3d}  train {hist[-1]['train_loss']:.4f}  val {vl:.4f}", flush=True)
        if np.isfinite(vl) and vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    pd.DataFrame(hist).to_csv(RES / "ssl_training.csv", index=False)

    model.eval()
    scores, embs = [], []
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            xs, os_ = xt[i:i + 2048], ot[i:i + 2048]
            scores.append(anomaly_scores(model, xs, os_, a.hide, repeats=8, seed=a.seed))
            embs.append(model.embed(xs, os_).cpu().numpy())
    meta["anomaly_score"] = np.concatenate(scores)
    np.save(ROOT / "data" / "processed" / "ssl_embeddings.npy", np.concatenate(embs))
    meta.to_csv(RES / "ssl_scores.csv", index=False)
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "stats": stats, "args": vars(a),
                "channels": list(d["channels"]), "best_val_loss": best}, ROOT / "models" / "ssl_mae.pt")

    rows = []
    for sp in ("train", "val", "test"):
        m = meta[meta.split == sp]
        if not len(m):
            continue
        ev = (m.event_240 | m.event_275).to_numpy()
        rows.append({"split": sp, "windows": len(m), "event_windows": int(ev.sum()),
                     "auc_detector_events": auc(m.anomaly_score, ev),
                     "median_score": float(m.anomaly_score.median()),
                     "share_events_in_top_1pct": float(ev[m.anomaly_score >= m.anomaly_score.quantile(0.99)].mean())
                     if ev.any() else np.nan})
    pd.DataFrame(rows).to_csv(RES / "ssl_summary.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    top = meta.sort_values("anomaly_score", ascending=False).head(30)
    top.to_csv(RES / "ssl_top_windows.csv", index=False)


if __name__ == "__main__":
    main()

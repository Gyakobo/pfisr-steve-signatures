"""Train the self-supervised masked-reconstruction model (PyTorch, GPU if present).

  python experiments/14_train_ssl.py                  # version 2 defaults
  python experiments/14_train_ssl.py --split year --no-cond   # version 1 settings

Split (default "nights"): windows from 2014-2015 are grouped by UTC night
(window start shifted 12 h); a random 20% of nights (seed) form the validation
set, the rest train, so no night sits on both sides. 2016 is scored only, never
used for fitting or model choice. With --split year: train 2014, validate 2015.

Conditioning (default on): six always-visible input channels give each window's
integration time (1, 3, 5 min) and product (cal, fitcal, plain), so product
differences are not learned as anomalies. They are never hidden or scored.

Scores: `anomaly_score` is the mean reconstruction error of hidden bins over 8
random hidings. `anomaly_adj` compares it only with windows of the same
integration, product and coverage decile: (score - median) / (1.4826 MAD).

Writes models/ssl_mae.pt, results/ssl_training.csv, data/processed/ssl_embeddings.npy,
results/ssl_scores.csv, results/ssl_summary.csv (how detector-event windows
rank, raw and adjusted, per split: a description, not a STEVE validation) and
results/ssl_top_windows.csv (top 30 by adjusted score).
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
COND = [("integration", "1min"), ("integration", "3min"), ("integration", "5min"),
        ("product", "cal"), ("product", "fitcal"), ("product", "plain")]


def auc(score, label):
    """ROC AUC by ranks (ties averaged); NaN when one class is absent."""
    label = np.asarray(label, bool)
    if label.all() or not label.any():
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = label.sum(), (~label).sum()
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def assign_split(meta, how, seed, val_frac=0.2):
    if how == "year":
        return meta.year.map({2014: "train", 2015: "val", 2016: "test"}).fillna("other")
    night = pd.to_datetime(meta.t_start - 12 * 3600, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    dev = meta.year.isin([2014, 2015])
    nights = np.array(sorted(night[dev].unique()))
    rng = np.random.default_rng(seed)
    val_n = set(rng.choice(nights, size=max(1, int(round(val_frac * len(nights)))), replace=False))
    split = np.where(meta.year == 2016, "test", np.where(night.isin(val_n), "val", "train"))
    return pd.Series(np.where(dev | (meta.year == 2016), split, "other"), index=meta.index)


def adjusted(meta):
    cov = meta.groupby(["integration", "product"]).observed_frac.transform(
        lambda x: pd.qcut(x.rank(method="first"), q=min(10, len(x)), labels=False))
    g = meta.assign(cov=cov).groupby(["integration", "product", "cov"]).anomaly_score
    med = g.transform("median")
    mad = g.transform(lambda x: 1.4826 * np.median(np.abs(x - np.median(x))))
    return (meta.anomaly_score - med) / mad.replace(0, np.nan)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hide", type=float, default=0.3, help="fraction of bins hidden per window")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--split", choices=["nights", "year"], default="nights")
    p.add_argument("--no-cond", action="store_true", help="omit the mode/product conditioning channels")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    d = np.load(ROOT / "data" / "processed" / "windows.npz")
    X = d["X"]
    meta = pd.read_csv(RES / "windows_meta.csv")
    assert len(meta) == len(X), "windows.npz and windows_meta.csv disagree; rebuild with 13_build_windows.py"
    meta["split"] = assign_split(meta, a.split, a.seed)
    tr = (meta.split == "train").to_numpy()
    va = (meta.split == "val").to_numpy()
    _, _, stats = normalise(X[tr])
    Xn, obs, _ = normalise(X, stats)
    n_cond = 0
    if not a.no_cond:
        C = np.stack([(meta[col] == val).to_numpy(np.float32) for col, val in COND], axis=1)
        C = np.repeat(C[:, None, :], X.shape[1], axis=1)
        Xn, obs, n_cond = np.concatenate([Xn, C], -1), np.concatenate([obs, np.ones_like(C)], -1), C.shape[-1]
    xt, ot = torch.from_numpy(Xn).to(dev), torch.from_numpy(obs).to(dev)
    print(f"device {dev}; split {a.split}; conditioning channels {n_cond}; "
          f"windows train {tr.sum():,}, val {va.sum():,}, test {(meta.split == 'test').sum():,}")

    model = MaskedAutoencoder(Xn.shape[-1], width=a.width).to(dev)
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
            loss = masked_loss(model, xt[b], ot[b], a.hide, gen, n_cond)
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
                                      ot[torch.from_numpy(va_idx[i:i + 1024]).to(dev)], a.hide, vgen, n_cond).item()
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
            scores.append(anomaly_scores(model, xs, os_, a.hide, repeats=8, seed=a.seed, n_cond=n_cond))
            embs.append(model.embed(xs, os_).cpu().numpy())
    meta["anomaly_score"] = np.concatenate(scores)
    meta["anomaly_adj"] = adjusted(meta)
    np.save(ROOT / "data" / "processed" / "ssl_embeddings.npy", np.concatenate(embs))
    meta.to_csv(RES / "ssl_scores.csv", index=False)
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "stats": stats, "args": vars(a), "n_cond": n_cond,
                "cond": COND if n_cond else [], "channels": list(d["channels"]), "best_val_loss": best},
               ROOT / "models" / "ssl_mae.pt")

    rows = []
    for sp in ("train", "val", "test"):
        m = meta[meta.split == sp]
        if not len(m):
            continue
        ev = (m.event_240 | m.event_275).to_numpy()
        row = {"split": sp, "windows": len(m), "event_windows": int(ev.sum()),
               "spearman_score_vs_coverage": float(m.anomaly_score.corr(m.observed_frac, method="spearman"))}
        for col in ("anomaly_score", "anomaly_adj"):
            s = m[col].to_numpy()
            ok = np.isfinite(s)
            row[f"auc_{col}"] = auc(s[ok], ev[ok])
            top = ok & (s >= np.nanquantile(s, 0.99))
            row[f"event_share_top1pct_{col}"] = float(ev[top].mean()) if top.any() else np.nan
        row["event_share_all"] = float(ev.mean())
        rows.append(row)
    pd.DataFrame(rows).to_csv(RES / "ssl_summary.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    meta.sort_values("anomaly_adj", ascending=False).head(30).to_csv(RES / "ssl_top_windows.csv", index=False)


if __name__ == "__main__":
    main()

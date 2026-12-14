"""Train a STEVE classifier on the self-supervised embeddings, once labels exist.

  python experiments/15_train_classifier.py --labels data/labels/steve_events.csv

The labels file is an independent event list (for example optically confirmed
STEVE or SAID intervals over PFISR), one row per interval:
  start_utc, end_utc (ISO 8601), label (1 = STEVE/SAID, 0 = confirmed absent), source
Windows overlapping a labelled interval take its label; other windows are left
out. Evaluation is by night: all windows from one UTC night (date of the
window start, shifted 12 h so a night stays together) are in the same fold,
so the model is never tested on a night it trained on.

Features: the 32-dimensional embedding plus window summaries (max z, max Ti
excess, share of Te < Ti). Model: L2-regularised logistic regression, which
suits a few dozen labelled nights better than a neural classifier.

Writes results/classifier_cv.csv (per fold) and results/classifier_predictions.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MIN_POSITIVE_NIGHTS = 10


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--labels", default=str(ROOT / "data" / "labels" / "steve_events.csv"))
    p.add_argument("--folds", type=int, default=5)
    a = p.parse_args(argv)
    lab_path = Path(a.labels)
    if not lab_path.exists():
        sys.exit(f"no label file at {lab_path}; a classifier needs an independent STEVE event list "
                 "(columns start_utc, end_utc, label, source)")
    lab = pd.read_csv(lab_path)
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    lab["s"] = (pd.to_datetime(lab.start_utc, utc=True) - epoch) // pd.Timedelta(seconds=1)
    lab["e"] = (pd.to_datetime(lab.end_utc, utc=True) - epoch) // pd.Timedelta(seconds=1)

    meta = pd.read_csv(RES / "ssl_scores.csv")
    emb = np.load(ROOT / "data" / "processed" / "ssl_embeddings.npy")
    w = np.load(ROOT / "data" / "processed" / "windows.npz")
    X, chans = w["X"], [str(c) for c in w["channels"]]
    assert len(meta) == len(emb) == len(X), "rebuild windows and retrain the model together"

    y = np.full(len(meta), -1)
    for _, r in lab.iterrows():
        hit = (meta.t_start < r.e) & (meta.t_end > r.s)
        y[hit.to_numpy()] = np.maximum(y[hit.to_numpy()], int(r.label))
    keep = y >= 0
    night = pd.to_datetime(meta.t_start - 12 * 3600, unit="s", utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    pos_nights = len(set(night[keep & (y == 1)]))
    print(f"labelled windows {keep.sum():,} ({(y == 1).sum():,} positive) on {len(set(night[keep]))} nights, "
          f"{pos_nights} with STEVE/SAID")
    if pos_nights < MIN_POSITIVE_NIGHTS:
        sys.exit(f"only {pos_nights} positive nights; need at least {MIN_POSITIVE_NIGHTS} for a meaningful evaluation")

    zi = [i for i, c in enumerate(chans) if c.startswith("z_")]
    ri = [i for i, c in enumerate(chans) if c.startswith("r_ti")]
    ti = [i for i, c in enumerate(chans) if c.startswith("te_ti")]
    with np.errstate(all="ignore"):
        summ = np.c_[np.nan_to_num(np.nanmax(X[:, :, zi], axis=(1, 2))),
                     np.nan_to_num(np.nanmax(X[:, :, ri], axis=(1, 2))),
                     np.nan_to_num(np.nanmean(X[:, :, ti] < 1, axis=(1, 2)))]
    F = np.c_[emb, summ][keep]
    yk, gk = y[keep], night[keep]
    pred = np.full(len(yk), np.nan)
    rows = []
    folds = min(a.folds, len(set(gk)))
    for k, (tr, te) in enumerate(GroupKFold(n_splits=folds).split(F, yk, gk)):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
        clf.fit(F[tr], yk[tr])
        pred[te] = clf.predict_proba(F[te])[:, 1]
        both = len(set(yk[te])) == 2
        rows.append({"fold": k, "test_nights": len(set(gk[te])), "test_windows": len(te),
                     "test_positive": int(yk[te].sum()),
                     "roc_auc": roc_auc_score(yk[te], pred[te]) if both else np.nan,
                     "pr_auc": average_precision_score(yk[te], pred[te]) if both else np.nan,
                     "positive_rate": float(yk[te].mean())})
    cv = pd.DataFrame(rows)
    cv.to_csv(RES / "classifier_cv.csv", index=False)
    out = meta.loc[keep, ["file", "t_start", "t_end"]].assign(label=yk, night=gk, p_steve=pred)
    out.to_csv(RES / "classifier_predictions.csv", index=False)
    print(cv.round(3).to_string(index=False))
    print(f"pooled ROC AUC {roc_auc_score(yk, pred):.3f}, PR AUC {average_precision_score(yk, pred):.3f} "
          f"(chance PR AUC = positive rate {yk.mean():.3f})")


if __name__ == "__main__":
    main()

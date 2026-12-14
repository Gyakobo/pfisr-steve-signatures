"""Check the model's anomaly score against geomagnetic activity (Kp), an independent index.

  python experiments/16_kp_check.py

Downloads GFZ Potsdam's Kp file once to data/external/ (CC BY 4.0; cite
Matzka et al., 2021, Space Weather, doi:10.1029/2020SW002641) and gives each window
the Kp of the 3 h interval containing its centre. Kp is global, PFISR local,
so agreement is expected to be partial; this checks whether the score tracks
disturbance at all, not whether it finds STEVE.

Writes results/kp_check.csv (per split: Spearman score vs Kp, median Kp of the top
1% of windows and of all windows, ROC AUC of the score for Kp >= 5) and
results/kp_by_level.csv (share of top-1% windows and detector-event windows by Kp level).
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
KP_URL = "https://kp.gfz-potsdam.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
KP_FILE = ROOT / "data" / "external" / "Kp_ap_Ap_SN_F107_since_1932.txt"


def load_kp():
    if not KP_FILE.exists():
        KP_FILE.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {KP_URL}")
        urllib.request.urlretrieve(KP_URL, KP_FILE)
    rows = []
    for line in open(KP_FILE):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        y, m, d = int(f[0]), int(f[1]), int(f[2])
        if not 2013 <= y <= 2017:
            continue
        day0 = pd.Timestamp(year=y, month=m, day=d, tz="UTC")
        for k in range(8):
            kp = float(f[7 + k])
            rows.append({"t0": day0 + pd.Timedelta(hours=3 * k), "kp": np.nan if kp < 0 else kp})
    kp = pd.DataFrame(rows)
    kp["t0_s"] = (kp.t0 - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    return kp.set_index("t0_s").kp


def auc(score, label):
    label = np.asarray(label, bool)
    if label.all() or not label.any():
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = label.sum(), (~label).sum()
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    kp = load_kp()
    m = pd.read_csv(RES / "ssl_scores.csv")
    centre = ((m.t_start + m.t_end) // 2).astype(np.int64)
    m["kp"] = kp.reindex((centre // 10800) * 10800).to_numpy()
    if m.kp.isna().all():
        sys.exit("no Kp matched; check the downloaded file")
    col = "anomaly_adj" if "anomaly_adj" in m else "anomaly_score"
    rows = []
    for sp, g in m.groupby("split"):
        g = g[np.isfinite(g[col]) & g.kp.notna()]
        top = g[col] >= g[col].quantile(0.99)
        rows.append({"split": sp, "windows": len(g), "score": col,
                     "spearman_score_vs_kp": g[col].corr(g.kp, method="spearman"),
                     "median_kp_top1pct": g.kp[top].median(), "median_kp_all": g.kp.median(),
                     "windows_kp_ge5": int((g.kp >= 5).sum()), "auc_score_for_kp_ge5": auc(g[col], g.kp >= 5)})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "kp_check.csv", index=False)
    print(out.round(3).to_string(index=False))

    g = m[np.isfinite(m[col]) & m.kp.notna()].copy()
    g["top1pct"] = g[col] >= g[col].quantile(0.99)
    g["event"] = g.event_240 | g.event_275
    g["kp_level"] = pd.cut(g.kp, [-0.1, 2, 4, 6, 9.1], labels=["0-2", "2-4", "4-6", "6-9"])
    lev = g.groupby("kp_level", observed=True).agg(windows=("kp", "size"), share_top1pct=("top1pct", "mean"),
                                                    share_event=("event", "mean")).reset_index()
    lev.to_csv(RES / "kp_by_level.csv", index=False)
    print(lev.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

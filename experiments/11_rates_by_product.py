"""Exploratory: event rate by integration time and processing product.

  python experiments/11_rates_by_product.py

Run after the pre-registered stage 7 test, to explain its low 2016 event count;
not confirmatory. File names end in -cal, -fitcal or neither (plain); the
product reflects the processing and, often, the observing program. Reads
results/stage3_* (2014-2015) and results/stage7_* (2016); writes
results/rates_by_product.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def integration(s):
    return s.str.split("_lp_").str[1].str.split("-").str[0].str.split(".").str[0]


def product(s):
    tail = s.str.split("_lp_").str[1]
    return np.where(tail.str.contains("fitcal"), "fitcal", np.where(tail.str.contains("-cal"), "cal", "plain"))


def main():
    rows = []
    for alt in (240, 275):
        for years, pre in (("2014-2015", "stage3"), ("2016", "stage7")):
            ex_f, ev_f = RES / f"{pre}_exposure_{alt}km.csv", RES / f"{pre}_events_{alt}km.csv"
            if not ex_f.exists():
                continue
            ex, ev = pd.read_csv(ex_f), pd.read_csv(ev_f)
            ex["integration"], ex["product"] = integration(ex.file), product(ex.file)
            if len(ev):
                ev["integration"], ev["product"] = integration(ev.file), product(ev.file)
            for (it, pr), g in ex.groupby(["integration", "product"]):
                n = int(((ev.integration == it) & (ev["product"] == pr)).sum()) if len(ev) else 0
                h = float(g.hours.sum())
                rows.append({"altitude_target_km": alt, "years": years, "integration": it, "product": pr,
                             "files": g.file.nunique(), "observed_hours": round(h, 1), "events": n,
                             "events_per_1000h": 1000 * n / h if h else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "rates_by_product.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

"""Check the coded screening rules against the original manual choices.

  python experiments/03_validate_screening.py

Inputs: data/metadata/manifest.csv, results/file_screening.csv (kept files),
results/file_screening_dropped.csv (files dropped from the original list).
Writes:
  results/screening_validation.csv        one row per file: group, status, rule outcome
  results/screening_length_sweep.csv      agreement with the manual choice vs a minimum-length rule
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
META, RES = ROOT / "data" / "metadata", ROOT / "results"


def names(fn):
    return [l.strip() for l in open(META / fn) if l.strip()]


def main():
    man = pd.read_csv(META / "manifest.csv").drop_duplicates("file", keep="last").set_index("file")
    kept, dropped = names("pfisr_stage2_inputs.txt"), names("pfisr_dropped_2014_2016.txt")
    scr = pd.concat([pd.read_csv(RES / "file_screening.csv"),
                     pd.read_csv(RES / "file_screening_dropped.csv")]).drop_duplicates("file", keep="last")
    rows = pd.DataFrame({"file": kept + dropped,
                         "manual": ["kept"] * len(kept) + ["dropped"] * len(dropped)})
    rows["download_status"] = rows.file.map(man.status).fillna("never_attempted")
    rows = rows.merge(scr, on="file", how="left")
    rows["rule"] = rows.reason.fillna("").str.split(":").str[0].replace("", "pass")
    rows.loc[rows["pass"].isna(), "rule"] = "not_screened"
    rows.to_csv(RES / "screening_validation.csv", index=False)

    print("download status by manual group:")
    print(pd.crosstab(rows.download_status, rows.manual).to_string())
    print("\ncoded rule outcome by manual group:")
    print(pd.crosstab(rows.rule, rows.manual).to_string())

    s = rows[rows["pass"] == True]  # noqa: E712  - screened files passing R1/R2
    n_min = s[["n_valid_after_mask_240", "n_valid_after_mask_275"]].min(axis=1)
    sweep = []
    for t in [0, 13, 20, 30, 40, 50, 60, 70, 80, 100]:
        keep = n_min >= t
        sweep.append({"min_valid_samples": t,
                      "kept_files_passing": int((keep & (s.manual == "kept")).sum()),
                      "kept_files_total": int((s.manual == "kept").sum()),
                      "dropped_files_rejected": int((~keep & (s.manual == "dropped")).sum()),
                      "dropped_files_total": int((s.manual == "dropped").sum()),
                      "agreement": round(float((keep == (s.manual == "kept")).mean()), 3)})
    sw = pd.DataFrame(sweep)
    sw.to_csv(RES / "screening_length_sweep.csv", index=False)
    print("\nadding a minimum-length rule (valid Ti samples at both gates), R1/R2-passing files only:")
    print(sw.to_string(index=False))

    g = rows[rows.manual == "kept"]
    print("\ngate altitude actually used for the '275 km' series (kept files):")
    print(g.gate_alt_km_275.round().value_counts().to_string())


if __name__ == "__main__":
    main()

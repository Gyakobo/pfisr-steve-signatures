"""Audit the archived outputs of the original analysis (no new data needed).

  git clone https://github.com/Gyakobo/STEVE legacy/STEVE && git -C legacy/STEVE checkout c18cd2d
  python experiments/00_legacy_audit.py --legacy legacy/STEVE

Writes results/legacy_audit.csv. Numbers it reproduces are quoted in the
reconnaissance report (duplicates, coverage, the Swarm time offset).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--legacy", required=True, help="path to a checkout of Gyakobo/STEVE")
    p.add_argument("--out", default=str(ROOT / "results" / "legacy_audit.csv"))
    a = p.parse_args(argv)
    api = Path(a.legacy) / "New_API"
    xl = lambda rel: pd.read_excel(api / rel)

    d275 = xl("excel_files/Dataset_2014-2016.xlsx")
    d240 = xl("excel_files/Dataset_2014-2016_240[km].xlsx")
    f275 = xl("excel_files/filtered_ITET_data.xlsx")
    f240 = xl("excel_files/filtered_ITET_data_240[km].xlsx")
    fin = xl("excel_files/data_for_armeet.xlsx")
    names = [n.strip() for n in open(api / "inputfile.txt") if n.strip()]
    sw = pd.concat([xl(f"SWARM_Data/Harsh_files_SWARM_{s}/swarm_{s}_2014-2017.xlsx") for s in "ABC"])
    # naive Swarm timestamps read as UTC, in seconds, whatever the datetime resolution
    sw = sw.assign(t_utc=(pd.to_datetime(sw["Timestamp"]) - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1))

    def swarm_offsets(f):
        # Swarm records are identified by their Te value (copied verbatim into the filtered table)
        out = []
        for _, r in f.iterrows():
            c = sw[np.isclose(sw.Te, r.TE, rtol=0, atol=1e-6)]
            if len(c):
                d = (c.t_utc - r.Time).to_numpy() / 3600
                out.append(d[np.argmin(np.abs(d))])
        return np.array(out)

    o275, o240 = swarm_offsets(f275), swarm_offsets(f240)
    rows = [
        ("input_files_listed", "inputfile.txt", len(names)),
        ("peaks_275km", "Dataset_2014-2016.xlsx", len(d275)),
        ("files_contributing_275km", "Dataset_2014-2016.xlsx", d275.File_name.nunique()),
        ("last_peak_275km_utc", "Dataset_2014-2016.xlsx", pd.to_datetime(d275.Time.max(), unit="s", utc=True).isoformat()),
        ("peaks_240km", "Dataset_2014-2016_240[km].xlsx", len(d240)),
        ("files_contributing_240km", "Dataset_2014-2016_240[km].xlsx", d240.File_name.nunique()),
        ("last_peak_240km_utc", "Dataset_2014-2016_240[km].xlsx", pd.to_datetime(d240.Time.max(), unit="s", utc=True).isoformat()),
        ("max_peak_Ti_K_275km", "Dataset_2014-2016.xlsx", round(float(d275.iloc[:, 1].max()), 1)),
        ("frac_peaks_dTi_gt_half_Ti_275km", "Dataset_2014-2016.xlsx", round(float((d275.Error_TI > 0.5 * d275.iloc[:, 1]).mean()), 3)),
        ("frac_peaks_dTi_gt_half_Ti_240km", "Dataset_2014-2016_240[km].xlsx", round(float((d240.Error_TI > 0.5 * d240.iloc[:, 1]).mean()), 3)),
        ("swarm_filtered_rows_275km", "filtered_ITET_data.xlsx", len(f275)),
        ("swarm_filtered_unique_times_275km", "filtered_ITET_data.xlsx", f275.Time.nunique()),
        ("swarm_filtered_rows_240km", "filtered_ITET_data_240[km].xlsx", len(f240)),
        ("swarm_filtered_unique_times_240km", "filtered_ITET_data_240[km].xlsx", f240.Time.nunique()),
        ("swarm_minus_pfisr_hours_min", "filtered_ITET_data*.xlsx", round(float(np.min(np.r_[o275, o240])), 2)),
        ("swarm_minus_pfisr_hours_max", "filtered_ITET_data*.xlsx", round(float(np.max(np.r_[o275, o240])), 2)),
        ("swarm_matches_within_30min_true_utc", "filtered_ITET_data*.xlsx", int((np.abs(np.r_[o275, o240]) <= 0.5).sum())),
        ("final_rows", "data_for_armeet.xlsx", len(fin)),
        ("final_unique_rows", "data_for_armeet.xlsx", len(fin.drop_duplicates())),
        ("final_unique_events", "data_for_armeet.xlsx", fin.Time.nunique()),
        ("final_unique_files", "data_for_armeet.xlsx", fin.TI_name_of_file.nunique()),
    ]
    out = pd.DataFrame(rows, columns=["quantity", "source_file", "value"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

"""Summarise stage 2: the original method applied to freshly downloaded files.

  python experiments/04_summarise_stage2.py

Reads results/legacy_rerun_{240,275}km*.csv and writes
results/stage2_summary.csv (one row per quantity and altitude) and
results/stage2_peaks_by_ut_hour.csv. UT-hour counts are raw detections, not
rates: they are not divided by observing time, which stage 3 adds.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
WINDOW_S = 1800  # original two-altitude window, +/- 30 min


def main():
    rows, hours, peaks = [], {}, {}
    for alt in (240, 275):
        pk = pd.read_csv(RES / f"legacy_rerun_{alt}km.csv")
        st = pd.read_csv(RES / f"legacy_rerun_{alt}km_compare.csv")
        peaks[alt] = pk
        q = {
            "files": len(st), "files_read": int((st.status == "ok").sum()), "peaks": len(pk),
            "files_with_peak": int((st.n_peaks_now > 0).sum()),
            "peaks_per_file_median": float(st.n_peaks_now.median()),
            "peaks_per_file_max": int(st.n_peaks_now.max()),
            "gate_alt_km_median": round(float(st.gate_alt_km.median()), 1),
            "gate_spacing_km_median": round(float(st.gate_spacing_km.median()), 2),
            "peak_ti_K_median": round(float(pk.ti.median()), 0),
            "peak_ti_K_max": float(pk.ti.max()),
            "peaks_ti_gt_20000K": int((pk.ti > 20000).sum()),
            "frac_peaks_dti_gt_half_ti": round(float((pk.dti > 0.5 * pk.ti).mean()), 3),
            "sigma_K_median": round(float(st.sigma_K.median()), 0),
            "sigma_K_max": float(st.sigma_K.max()),
            "duplicate_peaks": int(pk.duplicated(["file", "t_start"]).sum()),
        }
        rows += [{"altitude_target_km": alt, "quantity": k, "value": v} for k, v in q.items()]
        hours[f"peaks_{alt}km"] = pd.to_datetime(pk.t_mid, unit="s", utc=True).dt.hour.value_counts()

    m = peaks[275].merge(peaks[240][["file", "t_mid"]], on="file", suffixes=("", "_240"))
    co = m[(m.t_mid - m.t_mid_240).abs() <= WINDOW_S].drop_duplicates(["file", "t_start"])
    rows.append({"altitude_target_km": "240+275", "quantity": "coincident_events_30min_dedup",
                 "value": len(co)})
    hours["coincident_events"] = pd.to_datetime(co.t_mid, unit="s", utc=True).dt.hour.value_counts()

    out = pd.DataFrame(rows)
    out.to_csv(RES / "stage2_summary.csv", index=False)
    h = pd.DataFrame(hours).reindex(range(24)).fillna(0).astype(int)
    h.index.name = "ut_hour"
    h.to_csv(RES / "stage2_peaks_by_ut_hour.csv")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

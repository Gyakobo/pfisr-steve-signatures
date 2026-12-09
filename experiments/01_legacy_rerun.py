"""Stage 2: rerun the original detector on downloaded files and compare.

  python experiments/01_legacy_rerun.py --raw data/raw/amisr --alt 275 \
      --legacy legacy/STEVE/New_API/excel_files/Dataset_2014-2016.xlsx
  python experiments/01_legacy_rerun.py --raw data/raw/amisr --alt 240 \
      --legacy "legacy/STEVE/New_API/excel_files/Dataset_2014-2016_240[km].xlsx"

Writes results/legacy_rerun_<alt>km.csv (one row per peak) and
results/legacy_rerun_<alt>km_compare.csv (one row per file: peaks in the
original table, peaks now, exact time matches). Files that fail to read are
listed with their error rather than skipped silently.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from legacy_detection import legacy_get_peaks, quality_mask  # noqa: E402
from pfisr_io import read_beam_series  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--alt", type=float, required=True)
    p.add_argument("--legacy", help="original Dataset_*.xlsx to compare against")
    a = p.parse_args(argv)

    peaks, status = [], []
    for path in sorted(Path(a.raw).glob("*.h5")):
        try:
            df = read_beam_series(path, a.alt)
            ti = quality_mask(df.ti, df.dti)
            res = legacy_get_peaks(ti)
            for i in res.sample_index:
                r = df.iloc[i]
                # original stored the START of the integration as the peak time
                peaks.append({"file": path.name, "t_start": int(r["t_start"]), "t_mid": r["t_mid"],
                              "ti": r["ti"], "dti": r["dti"], "ne": r["ne"], "dne": r["dne"],
                              "gate_alt_km": r["gate_alt_km"]})
            status.append({"file": path.name, "status": "ok", "n_peaks_now": len(res.sample_index),
                           "sigma_K": res.sigma, "gate_alt_km": df.gate_alt_km.iloc[0],
                           "gate_spacing_km": df.attrs["gate_spacing_km"]})
        except Exception as e:  # recorded, not swallowed
            status.append({"file": path.name, "status": f"error: {type(e).__name__}: {e}"})

    tag = f"{int(a.alt)}km"
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    pk = pd.DataFrame(peaks)
    pk.to_csv(out / f"legacy_rerun_{tag}.csv", index=False)
    st = pd.DataFrame(status)
    if a.legacy and len(pk):
        old = pd.read_excel(a.legacy)
        old["file"] = old.File_name.str.replace("^TIspike", "", regex=True)
        st["n_peaks_original"] = st.file.map(old.groupby("file").size()).fillna(0).astype(int)
        key_now = set(zip(pk.file, pk.t_start))
        key_old = set(zip(old.file, old.Time.astype(int)))
        st["n_time_matches"] = st.file.map(
            pd.Series([f for f, _ in key_now & key_old]).value_counts()).fillna(0).astype(int)
        print(f"peaks now {len(key_now)}, original {len(key_old & {(f, t) for f, t in key_old if f in set(st.file)})} "
              f"(same files), exact matches {len(key_now & key_old)}")
    st.to_csv(out / f"legacy_rerun_{tag}_compare.csv", index=False)
    print(f"{len(st)} files, {sum(st.status == 'ok')} read, {len(pk)} peaks -> results/legacy_rerun_{tag}*.csv")


if __name__ == "__main__":
    main()

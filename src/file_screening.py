"""Automated file-validity screening (replaces the original manual check).

Rules, as described by the original analyst (2026-12-10):
  R1  the field-aligned beam (code 64157) is present in the experiment
  R2  ion temperature at the gate nearest each target altitude is not
      empty / all-NaN

A file passes when R1 holds and R2 holds at every target altitude. The
screen also records counts that later stages need (records, finite Ti,
Ti left after the original Ti < dTi mask) without using them to reject.
"""
from __future__ import annotations

import h5py
import numpy as np

from legacy_detection import UP_B_BEAM_CODE, quality_mask
from pfisr_io import _get, read_beam_series

TARGETS_KM = (240, 275)


def screen_file(path, targets_km=TARGETS_KM, beam_code=UP_B_BEAM_CODE):
    row = {"file": getattr(path, "name", str(path)), "readable": False, "has_up_b": False,
           "pass": False, "reason": "", "n_beams": None, "n_records": None}
    for alt in targets_km:  # fixed columns, so rows that fail early line up in a CSV
        row.update({f"gate_alt_km_{alt}": None, f"n_finite_ti_{alt}": None,
                    f"n_valid_after_mask_{alt}": None})
    try:
        with h5py.File(path, "r") as f:
            bc = _get(f, "beamcodes")[:, 0].astype(int)
            row["n_beams"] = len(bc)
            row["has_up_b"] = bool((bc == beam_code).sum() == 1)
        row["readable"] = True
    except Exception as e:  # noqa: BLE001 - recorded, not swallowed
        row["reason"] = f"unreadable: {type(e).__name__}: {e}"
        return row
    if not row["has_up_b"]:
        row["reason"] = "R1: no up-B beam"
        return row

    failed = []
    try:
        for alt in targets_km:
            df = read_beam_series(path, alt, beam_code)
            finite = np.isfinite(df.ti.to_numpy())
            row["n_records"] = len(df)
            row[f"gate_alt_km_{alt}"] = round(float(df.gate_alt_km.iloc[0]), 1)
            row[f"n_finite_ti_{alt}"] = int(finite.sum())
            row[f"n_valid_after_mask_{alt}"] = int(np.isfinite(quality_mask(df.ti, df.dti)).sum())
            if not finite.any():
                failed.append(str(alt))
    except Exception as e:  # noqa: BLE001 - e.g. a corrupt HDF5 data block; recorded
        row["readable"] = False
        row["reason"] = f"unreadable: {type(e).__name__}: {e}"
        return row
    if failed:
        row["reason"] = f"R2: Ti all-NaN at {'+'.join(failed)} km"
    else:
        row["pass"] = True
    return row

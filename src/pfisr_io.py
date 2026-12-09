"""Read PFISR long-pulse fitted files (SRI/AMISR HDF5).

Handles both the full files from data.amisr.com and the stripped "TIspike"
copies written by the original Code-for-Andy-1.py, which moved datasets to the
file root. Index conventions follow the original code and must be checked
against each file's own attributes before stage 2 results are trusted.
"""
from __future__ import annotations

import h5py
import numpy as np
import pandas as pd

from legacy_detection import ELECTRONS, O_PLUS, TEMPERATURE, UP_B_BEAM_CODE

# Candidate locations: full SRI file first, stripped TIspike file second.
PATHS = {
    "beamcodes": ["BeamCodes"],
    "unixtime": ["Time/UnixTime", "UnixTime"],
    "altitude": ["FittedParams/Altitude", "Geomag/Altitude", "Altitude"],
    "fits": ["FittedParams/Fits", "Fits"],
    "errors": ["FittedParams/Errors", "Errors"],
    "ne": ["FittedParams/Ne", "Ne"],
    "dne": ["FittedParams/dNe", "dNe"],
    "fitinfo_fitcode": ["FittedParams/FitInfo/fitcode", "FitInfo/fitcode"],
    "fitinfo_chi2": ["FittedParams/FitInfo/chi2", "FitInfo/chi2"],
    "mlat": ["Geomag/MagneticLatitude", "MagneticLatitude"],
    "mlon": ["Geomag/MagneticLongitude", "MagneticLongitude"],
}


def _get(f, key, required=True):
    for p in PATHS[key]:
        if p in f:
            return f[p][()]
    if required:
        raise KeyError(f"none of {PATHS[key]} found in {f.filename}")
    return None


def list_datasets(path):
    """All dataset paths with shapes, for documenting a file's layout."""
    out = []
    with h5py.File(path, "r") as f:
        f.visititems(lambda n, o: out.append((n, getattr(o, "shape", None))) if isinstance(o, h5py.Dataset) else None)
    return out


def read_beam_series(path, target_km, beam_code=UP_B_BEAM_CODE):
    """One beam, the gate nearest target_km: a tidy per-integration table.

    Columns: t_start, t_end, t_mid (unix s, UTC), gate_alt_km, ti, dti, te,
    dte, ne, dne, and fitcode/chi2 when present. Values are unmasked; apply
    legacy_detection.quality_mask or stage-3 screening separately.
    """
    with h5py.File(path, "r") as f:
        bc = _get(f, "beamcodes").astype(float)
        beams = np.flatnonzero(bc[:, 0] == beam_code)
        if len(beams) != 1:
            raise ValueError(f"beam {beam_code} found {len(beams)} times in {path}")
        b = int(beams[0])
        alt = _get(f, "altitude").astype(float)
        alt_km = alt[b] / 1000.0 if alt.ndim == 2 else alt / 1000.0
        g = int(np.nanargmin(np.abs(alt_km - target_km)))
        t = _get(f, "unixtime").astype(float)
        fits = _get(f, "fits")
        errs = _get(f, "errors")
        df = pd.DataFrame({
            "t_start": t[:, 0], "t_end": t[:, 1], "t_mid": t.mean(axis=1),
            "gate_alt_km": alt_km[g],
            "ti": fits[:, b, g, O_PLUS, TEMPERATURE].astype(float),
            "dti": errs[:, b, g, O_PLUS, TEMPERATURE].astype(float),
            "te": fits[:, b, g, ELECTRONS, TEMPERATURE].astype(float),
            "dte": errs[:, b, g, ELECTRONS, TEMPERATURE].astype(float),
            "ne": _get(f, "ne")[:, b, g].astype(float),
            "dne": _get(f, "dne")[:, b, g].astype(float),
        })
        for key in ("fitinfo_fitcode", "fitinfo_chi2"):
            arr = _get(f, key, required=False)
            if arr is not None and arr.ndim >= 3:
                df[key.split("_")[1]] = arr[:, b, g].astype(float)
        df.attrs.update(file=str(path), beam_index=b, gate_index=g,
                        gate_spacing_km=float(np.nanmedian(np.diff(alt_km))))
    return df

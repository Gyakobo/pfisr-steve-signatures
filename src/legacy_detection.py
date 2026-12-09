"""Faithful port of the original Gyakobo/STEVE peak detector (stage 2).

Source: Gyakobo/STEVE @ c18cd2d
  - New_API/endolith_peakdet.py   (Billauer's peakdet)
  - New_API/Code-for-Andy-2.py    (get_peaks, quality mask, gate choice)

This module reproduces the original behaviour, quirks included, so the old
peak lists can be regenerated and compared. Corrections belong in a separate
module (stage 3), never here. Each known quirk is behind a flag whose default
matches the original code.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEGACY_DELTA_SIGMAS = 3.5      # Code-for-Andy-2.py l.317
UP_B_BEAM_CODE = 64157         # Code-for-Andy-2.py l.295
O_PLUS = 0                     # species index of O+ in Fits/Errors
ELECTRONS = -1                 # species index of electrons
TEMPERATURE = 1                # parameter index of temperature in Fits/Errors


def peakdet(v, delta, x=None):
    """Billauer's peak detector, as in endolith_peakdet.py.

    A maximum is recorded once the series has dropped more than `delta` below
    it; the search then switches to minima, recorded once the series rises more
    than `delta` above them. Returns (maxtab, mintab) as arrays of (x, value).
    """
    v = np.asarray(v, dtype=float)
    x = np.arange(len(v)) if x is None else np.asarray(x)
    if len(v) != len(x):
        raise ValueError("v and x must have the same length")
    if not np.isscalar(delta) or delta <= 0:
        raise ValueError("delta must be a positive scalar")

    maxtab, mintab = [], []
    mn, mx = np.inf, -np.inf
    mnpos = mxpos = np.nan
    lookformax = True
    for i in range(len(v)):
        this = v[i]
        if this > mx:
            mx, mxpos = this, x[i]
        if this < mn:
            mn, mnpos = this, x[i]
        if lookformax:
            if this < mx - delta:
                maxtab.append((mxpos, mx))
                mn, mnpos = this, x[i]
                lookformax = False
        else:
            if this > mn + delta:
                mintab.append((mnpos, mn))
                mx, mxpos = this, x[i]
                lookformax = True
    return np.array(maxtab).reshape(-1, 2), np.array(mintab).reshape(-1, 2)


def quality_mask(value, error):
    """Original screen: drop a point when value < its error (l.282-290)."""
    value = np.asarray(value, dtype=float).copy()
    value[value < np.asarray(error, dtype=float)] = np.nan
    return value


def nearest_gate(altitude_km, target_km):
    """Index of the range gate nearest the target altitude (l.298-299)."""
    a = np.abs(np.asarray(altitude_km, dtype=float) - target_km)
    return int(np.nanargmin(a))


@dataclass
class LegacyPeaks:
    sample_index: np.ndarray   # index into the input series (after NaN removal mapping back)
    value: np.ndarray
    sigma: float
    mean: float


def legacy_get_peaks(ti, delta_sigmas=LEGACY_DELTA_SIGMAS, legacy_index_lookup=True):
    """Detection rule of get_peaks() in Code-for-Andy-2.py.

    ti : 1-D series for one beam and gate, NaN where masked.
    legacy_index_lookup : True reproduces the original `m_data.index(value)`
        lookup, which returns the FIRST sample with that value (bug 5 in the
        reconnaissance report). False uses peakdet's own position.

    Returns indices into `ti` (not into the NaN-free series).
    """
    ti = np.asarray(ti, dtype=float)
    keep = np.flatnonzero(np.isfinite(ti))      # original drops NaNs, closing gaps
    x = ti[keep]
    if len(x) < 2:
        return LegacyPeaks(np.array([], int), np.array([]), np.nan, np.nan)
    mean = x.sum() / len(x)
    sigma = float(np.sqrt(((x - mean) ** 2).sum() / (len(x) - 1)))
    if not sigma > 0:
        return LegacyPeaks(np.array([], int), np.array([]), sigma, mean)
    maxtab, _ = peakdet(x, delta_sigmas * sigma)
    if legacy_index_lookup:
        pos = [int(np.flatnonzero(x == val)[0]) for val in maxtab[:, 1]]
    else:
        pos = [int(p) for p in maxtab[:, 0]]
    idx = keep[np.array(pos, dtype=int)] if pos else np.array([], int)
    return LegacyPeaks(idx, ti[idx], sigma, mean)

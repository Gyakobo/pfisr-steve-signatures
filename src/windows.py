"""Cut PFISR series into fixed-length multichannel windows for the neural model.

Each file's two gates (nearest 240 and 275 km) are screened as in stage 3,
each quantity is expressed as a residual from its own centred rolling median,
and everything is averaged onto a common 5-min grid, so 1-, 3- and 5-min
integrations share one time base. Windows are WINDOW_BINS long and start every
STRIDE_BINS; a window is kept when at least MIN_OBSERVED of its values exist.

Channels (per altitude, 240 then 275):
  r_ti   Ti - baseline, in units of 1,000 K
  z      detector version 2 score (clipped to +/-10)
  r_te   Te - baseline, in units of 1,000 K
  r_ne   log10 Ne - baseline
  te_ti  Te / Ti
Missing values are NaN; the model receives a separate observed mask.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from corrected_detection import rolling_baseline, score, screen_samples
from pfisr_io import read_beam_series

BIN_S = 300
WINDOW_BINS = 24          # 2 h
STRIDE_BINS = 6           # 30 min
MIN_OBSERVED = 0.5
ALTITUDES = (240, 275)
PER_ALT = ["r_ti", "z", "r_te", "r_ne", "te_ti"]
CHANNELS = [f"{c}_{a}" for a in ALTITUDES for c in PER_ALT]


def _channels(df, cfg):
    ok, _ = screen_samples(df, cfg)
    d = df.loc[ok].sort_values("t_mid", kind="stable").drop_duplicates("t_mid").reset_index(drop=True)
    if len(d) < cfg.min_valid_samples:
        return None
    t = d.t_mid.to_numpy(float)
    r_ti = d["ti"].to_numpy(float) - rolling_baseline(t, d["ti"].to_numpy(float), cfg)
    out = pd.DataFrame({"t_mid": t})
    out["r_ti"] = r_ti / 1000
    out["z"] = np.clip(score(t, r_ti, d["dti"].to_numpy(float), cfg), -10, 10)
    te = d["te"].to_numpy(float)
    out["r_te"] = (te - rolling_baseline(t, te, cfg)) / 1000
    lne = np.log10(np.clip(d["ne"].to_numpy(float), 1, None))
    out["r_ne"] = lne - rolling_baseline(t, lne, cfg)
    out["te_ti"] = te / d["ti"].to_numpy(float)
    return out


def file_grid(path, cfg):
    """Both altitudes of one file on the 5-min grid: DataFrame indexed by bin start (unix s)."""
    cols = []
    for alt in ALTITUDES:
        c = _channels(read_beam_series(path, alt), cfg)
        if c is None:
            continue
        c["bin"] = (np.floor(c.t_mid / BIN_S) * BIN_S).astype(np.int64)
        g = c.drop(columns="t_mid").groupby("bin").mean()
        g.columns = [f"{k}_{alt}" for k in g.columns]
        cols.append(g)
    if not cols:
        return None
    grid = pd.concat(cols, axis=1)
    full = np.arange(grid.index.min(), grid.index.max() + BIN_S, BIN_S)
    return grid.reindex(full).reindex(columns=CHANNELS)


def cut_windows(grid):
    """(X, starts): X has shape (n, WINDOW_BINS, len(CHANNELS)), NaN where unobserved."""
    a = grid.to_numpy(np.float32)
    xs, starts = [], []
    for i in range(0, len(a) - WINDOW_BINS + 1, STRIDE_BINS):
        w = a[i:i + WINDOW_BINS]
        if np.isfinite(w).mean() >= MIN_OBSERVED:
            xs.append(w)
            starts.append(int(grid.index[i]))
    if not xs:
        return np.empty((0, WINDOW_BINS, len(CHANNELS)), np.float32), []
    return np.stack(xs), starts

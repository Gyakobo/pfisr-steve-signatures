"""Corrected ion-temperature enhancement detector (stage 3).

Differences from the original method (src/legacy_detection.py), each a
response to a defect found in stages 0-2 (docs/decisions.md):

  1. Fit screening before anything is computed: Ti and dTi finite, dTi > 0,
     ti_min < Ti < ti_max, dTi/Ti <= max_rel_err. Every rejected sample is
     counted by reason.
  2. A local baseline instead of one sigma per experiment: a centred rolling
     median of screened Ti over `baseline_window_h`.
  3. A score in units of the measurement's own uncertainty, z = (Ti - baseline)
     / dTi (version 1), or of that uncertainty combined with the local natural
     scatter (version 2, `scale: dti_plus_local`; decisions log 2026-12-13).
  4. Events, not samples: consecutive samples with z >= z_threshold, closer
     than `merge_gap_min`, form one event.
  5. Midpoint times, AACGM magnetic local time, and observing time
     (exposure) per MLT hour, so occurrence can be expressed as a rate.

Every threshold is a parameter (configs/stage3.yaml); none is tuned on the
2016 hold-out.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

PFISR_GEO = (65.13, -147.47)  # site latitude, longitude (deg)


@dataclass
class Stage3Config:
    ti_min_K: float = 0.0
    ti_max_K: float = 20000.0
    max_rel_err: float = 0.5
    baseline_window_h: float = 2.0
    baseline_min_samples: int = 5
    # "dti": z = r / dTi (version 1). "dti_plus_local": z = r / sqrt(dTi^2 + s_geo^2), where
    # s_geo^2 = max(S^2 - median(dTi)^2, 0) and S = 1.4826 x rolling median |r| over
    # scatter_window_h: the natural scatter beyond measurement error (version 2).
    scale: str = "dti"
    scatter_window_h: float = 2.0
    z_threshold: float = 3.5
    merge_gap_min: float = 30.0
    min_valid_samples: int = 30   # file-level rule R3

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def screen_samples(df, cfg):
    """Boolean mask of usable samples, and counts of rejections by reason (first failing rule)."""
    ti, dti = df.ti.to_numpy(float), df.dti.to_numpy(float)
    reasons = np.full(len(df), "", dtype=object)
    with np.errstate(invalid="ignore", divide="ignore"):
        checks = [
            ("nonfinite", ~(np.isfinite(ti) & np.isfinite(dti))),
            ("dti_not_positive", ~(dti > 0)),
            ("ti_out_of_range", ~((ti > cfg.ti_min_K) & (ti < cfg.ti_max_K))),
            ("rel_err_too_large", ~(dti / ti <= cfg.max_rel_err)),
        ]
    for name, bad in checks:
        reasons[(reasons == "") & bad] = name
    ok = reasons == ""
    counts = pd.Series(reasons[~ok]).value_counts().to_dict()
    return ok, counts


def rolling_baseline(t_mid, ti, cfg):
    """Centred rolling median of Ti over a time window (NaN where too few samples)."""
    s = pd.Series(ti, index=pd.to_datetime(t_mid, unit="s"))
    w = pd.Timedelta(hours=cfg.baseline_window_h)
    return s.rolling(w, center=True, min_periods=cfg.baseline_min_samples).median().to_numpy()


def score(t_mid, r, dti, cfg):
    """z for residuals r = Ti - baseline, per cfg.scale."""
    r, dti = np.asarray(r, float), np.asarray(dti, float)
    if cfg.scale == "dti":
        return r / dti
    if cfg.scale != "dti_plus_local":
        raise ValueError(f"unknown scale {cfg.scale!r}")
    idx = pd.to_datetime(np.asarray(t_mid), unit="s")
    w = pd.Timedelta(hours=cfg.scatter_window_h)
    roll = dict(center=True, min_periods=cfg.baseline_min_samples)
    S = 1.4826 * pd.Series(np.abs(r), index=idx).rolling(w, **roll).median().to_numpy()
    m = pd.Series(dti, index=idx).rolling(w, **roll).median().to_numpy()
    s_geo2 = np.clip(S ** 2 - m ** 2, 0, None)
    return r / np.sqrt(dti ** 2 + s_geo2)


def mlt_hours(t_mid, alt_km):
    """AACGM magnetic local time of PFISR at the gate altitude, per sample."""
    import aacgmv2

    t_mid = np.asarray(t_mid, float)
    if len(t_mid) == 0:
        return np.array([])
    when = dt.datetime.fromtimestamp(float(np.nanmedian(t_mid)), dt.timezone.utc).replace(tzinfo=None)
    _, mlon, _ = aacgmv2.convert_latlon(*PFISR_GEO, float(alt_km), when, "G2A")
    times = [dt.datetime.fromtimestamp(x, dt.timezone.utc).replace(tzinfo=None) for x in t_mid]
    return np.asarray(aacgmv2.convert_mlt(np.full(len(times), mlon), times), float) % 24


def detect(df, cfg, mlt=None):
    """Run the corrected detector on one beam/gate series (pfisr_io.read_beam_series).

    Returns (events, exposure, info):
      events   : DataFrame, one row per event
      exposure : DataFrame, observed hours per MLT hour (screened samples only)
      info     : dict of per-file counts (samples, rejections, valid, status)
    """
    ok, rejected = screen_samples(df, cfg)
    info = {"n_samples": len(df), "n_valid": int(ok.sum()),
            **{f"rejected_{k}": v for k, v in rejected.items()}}
    empty = pd.DataFrame()
    if ok.sum() < cfg.min_valid_samples:
        info["status"] = "R3: too few valid samples"
        return empty, empty, info

    d = df.loc[ok].copy()
    if mlt is not None:  # caller-supplied MLT travels with its rows through the sort
        d["mlt"] = np.asarray(mlt)[ok]
    # some files hold records out of time order or repeated (20141015.002_lp_5min-fitcal.h5);
    # sort by time and keep the first record of each time, counting what was dropped
    n0 = len(d)
    d = d.sort_values("t_mid", kind="stable").drop_duplicates("t_mid").reset_index(drop=True)
    info["n_duplicate_times_dropped"] = n0 - len(d)
    info["n_valid"] = len(d)
    d["baseline"] = rolling_baseline(d.t_mid, d.ti.to_numpy(float), cfg)
    d["z"] = score(d.t_mid, d.ti - d.baseline, d.dti, cfg)
    if mlt is None:
        d["mlt"] = mlt_hours(d.t_mid, d.gate_alt_km.iloc[0])
    d["duration_s"] = d.t_end - d.t_start

    exposure = (d.assign(mlt_hour=np.floor(d.mlt).astype(int))
                 .groupby("mlt_hour").duration_s.sum().div(3600).rename("hours").reset_index())

    above = (d.z >= cfg.z_threshold).to_numpy()
    info["n_with_baseline"] = int(np.isfinite(d.baseline).sum())
    info["status"] = "ok"
    if not above.any():
        return empty, exposure, info
    hit = d.loc[above]
    gap = hit.t_mid.diff().fillna(np.inf) > cfg.merge_gap_min * 60
    hit = hit.assign(event=gap.cumsum())
    rows = []
    for _, g in hit.groupby("event"):
        p = g.loc[g.z.idxmax()]
        rows.append({"t_first": g.t_mid.min(), "t_last": g.t_mid.max(), "t_peak": p.t_mid,
                     "mlt_peak": p.mlt, "z_max": p.z, "ti_peak_K": p.ti, "dti_peak_K": p.dti,
                     "baseline_K": p.baseline, "n_samples_above": len(g),
                     "gate_alt_km": p.gate_alt_km, "excess_K": p.ti - p.baseline,
                     "te_over_ti": (p.te / p.ti) if "te" in p else np.nan,
                     "chi2": p["chi2"] if "chi2" in p else np.nan})
    return pd.DataFrame(rows), exposure, info


def config_dict(cfg):
    return asdict(cfg)

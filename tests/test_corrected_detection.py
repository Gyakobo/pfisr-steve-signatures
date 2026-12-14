import datetime as dt

import numpy as np
import pandas as pd
import pytest

from corrected_detection import Stage3Config, detect, mlt_hours, screen_samples

T0 = 1_420_070_400  # 2015-01-01 00:00 UTC


def series(n=200, step=300, ti=1500.0, dti=100.0, trend=0.0):
    t = T0 + step * np.arange(n)
    return pd.DataFrame({"t_start": t, "t_end": t + step, "t_mid": t + step / 2,
                         "gate_alt_km": 241.0,
                         "ti": ti + trend * np.arange(n), "dti": np.full(n, dti)})


def flat_mlt(df):
    return np.zeros(len(df))  # skip AACGM in unit tests


def test_screening_reasons():
    df = series(6)
    df.loc[0, "ti"] = np.nan
    df.loc[1, "dti"] = 0
    df.loc[2, "ti"] = 1e13
    df.loc[3, "dti"] = 1000      # 1000/1500 > 0.5
    ok, counts = screen_samples(df, Stage3Config())
    assert ok.tolist() == [False, False, False, False, True, True]
    assert counts == {"nonfinite": 1, "dti_not_positive": 1, "ti_out_of_range": 1, "rel_err_too_large": 1}


def test_single_spike_is_one_event():
    df = series()
    df.loc[100:101, "ti"] = 2500.0          # two adjacent samples, z = 10
    ev, ex, info = detect(df, Stage3Config(), mlt=flat_mlt(df))
    assert len(ev) == 1 and ev.n_samples_above.iloc[0] == 2
    assert ev.z_max.iloc[0] == pytest.approx(10.0)
    assert ex.hours.sum() == pytest.approx(200 * 300 / 3600)


def test_slow_trend_is_not_an_event():
    df = series(trend=5.0)                  # +1000 K over the run, well resolved by the baseline
    ev, _, _ = detect(df, Stage3Config(), mlt=flat_mlt(df))
    assert len(ev) == 0


def test_fit_failure_neither_detected_nor_inflating_scale():
    df = series()
    df.loc[50, "ti"] = 1.4e13               # fit failure, screened out
    df.loc[150, "ti"] = 2500.0              # real enhancement still found
    ev, _, info = detect(df, Stage3Config(), mlt=flat_mlt(df))
    assert len(ev) == 1 and ev.ti_peak_K.iloc[0] == 2500.0
    assert info["rejected_ti_out_of_range"] == 1


def test_separate_spikes_merge_only_within_gap():
    df = series()
    df.loc[[60, 63], "ti"] = 2500.0         # 15 min apart -> one event
    df.loc[150, "ti"] = 2500.0              # far away -> second event
    ev, _, _ = detect(df, Stage3Config(), mlt=flat_mlt(df))
    assert len(ev) == 2


def test_short_file_rejected_by_r3():
    df = series(20)
    ev, ex, info = detect(df, Stage3Config(), mlt=flat_mlt(df))
    assert info["status"].startswith("R3") and ev.empty


def test_mlt_midnight_near_11_ut():
    pytest.importorskip("aacgmv2")
    t = dt.datetime(2015, 1, 1, 11, 0, tzinfo=dt.timezone.utc).timestamp()
    m = mlt_hours([t], 250)[0]
    assert min(m, 24 - m) < 0.75            # within 45 min of magnetic midnight


def test_out_of_order_and_repeated_times():
    df = series()
    df.loc[150, "ti"] = 2500.0
    shuffled = pd.concat([df.iloc[100:], df.iloc[:100], df.iloc[[10]]], ignore_index=True)
    ev, ex, info = detect(shuffled, Stage3Config(), mlt=flat_mlt(shuffled))
    assert len(ev) == 1 and info["n_duplicate_times_dropped"] == 1 and info["n_valid"] == 200


def _wandering(seed=0, n=400, dti=20.0, natural=150.0):
    rng = np.random.default_rng(seed)
    df = series(n, dti=dti)
    df["ti"] = 1500.0 + rng.normal(0, natural, n)   # natural scatter >> dTi
    return df


def test_v2_scale_ignores_natural_wandering_that_v1_flags():
    df = _wandering()
    v1, _, _ = detect(df, Stage3Config(scale="dti"), mlt=flat_mlt(df))
    v2, _, _ = detect(df, Stage3Config(scale="dti_plus_local"), mlt=flat_mlt(df))
    assert len(v1) >= 10 and len(v2) <= 2


def test_v2_scale_still_finds_large_enhancement():
    df = _wandering()
    df.loc[200:202, "ti"] = 3000.0
    v2, _, _ = detect(df, Stage3Config(scale="dti_plus_local"), mlt=flat_mlt(df))
    hit = v2[(v2.t_peak - df.t_mid[201]).abs() <= 900]
    assert len(hit) == 1 and hit.excess_K.iloc[0] > 1000


def test_v2_equals_v1_when_scatter_matches_dti():
    df = series(dti=100.0)
    df["ti"] = 1500.0 + np.random.default_rng(1).normal(0, 100.0, len(df))
    df.loc[150, "ti"] = 2500.0
    v1, _, _ = detect(df, Stage3Config(scale="dti"), mlt=flat_mlt(df))
    v2, _, _ = detect(df, Stage3Config(scale="dti_plus_local"), mlt=flat_mlt(df))
    assert 150 * 300 + T0 + 150 in set(v2.t_peak) and len(v2) <= len(v1)


def test_unknown_scale_rejected():
    df = series()
    with pytest.raises(ValueError):
        detect(df, Stage3Config(scale="nonsense"), mlt=flat_mlt(df))

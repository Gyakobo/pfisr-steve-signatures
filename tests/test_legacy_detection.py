import numpy as np
import pytest

from legacy_detection import legacy_get_peaks, nearest_gate, peakdet, quality_mask


def test_peakdet_reference_example():
    # example shipped with endolith_peakdet.py
    s = [0, 0, 0, 2, 0, 0, 0, -2, 0, 0, 0, 2, 0, 0, 0, -2, 0]
    mx, mn = peakdet(s, 0.3)
    assert mx.tolist() == [[3, 2], [11, 2]]
    assert mn.tolist() == [[7, -2], [15, -2]]


def test_peakdet_needs_drop_after_peak():
    # a rise with no subsequent fall of delta is not recorded
    mx, _ = peakdet([0, 1, 2, 3, 4, 5], 1.0)
    assert len(mx) == 0


def test_peakdet_rejects_bad_delta():
    with pytest.raises(ValueError):
        peakdet([1, 2, 3], 0)


def test_quality_mask_drops_value_below_error():
    out = quality_mask([1000, 500, 2000], [100, 600, 100])
    assert np.isnan(out[1]) and out[0] == 1000 and out[2] == 2000


def test_nearest_gate():
    assert nearest_gate([100, 200, 260, 300], 275) == 2


def test_single_spike_detected_and_indexed_in_original_series():
    ti = np.full(200, 1500.0)
    ti[::2] += 20.0            # small ripple
    ti[120] = 4000.0           # one clear spike
    ti[50] = np.nan            # masked point before the spike
    res = legacy_get_peaks(ti)
    assert res.sample_index.tolist() == [120]
    assert res.value.tolist() == [4000.0]


def test_legacy_index_lookup_reproduces_first_match_bug():
    ti = np.full(100, 1500.0)
    ti[10] = 4000.0
    ti[70] = 4000.0            # identical value later
    ti[11:70] = 1500.0
    fixed = legacy_get_peaks(ti, legacy_index_lookup=False)
    legacy = legacy_get_peaks(ti, legacy_index_lookup=True)
    assert fixed.sample_index.tolist() == [10, 70]
    assert legacy.sample_index.tolist() == [10, 10]   # second peak gets the first time


def test_sigma_is_whole_series_sample_std():
    rng = np.random.default_rng(0)
    ti = rng.normal(1500, 100, 500)
    res = legacy_get_peaks(ti)
    assert res.sigma == pytest.approx(np.std(ti, ddof=1))


@pytest.mark.parametrize("n,expected", [(12, 0), (13, 1)])
def test_short_series_cannot_fire(n, expected):
    # flat series + one spike: sigma = h / sqrt(n), so prominence h > 3.5 sigma needs n >= 13
    ti = np.full(n, 1500.0)
    ti[n // 2] = 1500.0 + 1e4
    assert len(legacy_get_peaks(ti).sample_index) == expected

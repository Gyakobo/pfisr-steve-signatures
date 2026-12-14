import numpy as np
import pytest

import test_pfisr_io as t
from corrected_detection import Stage3Config
from windows import CHANNELS, WINDOW_BINS, cut_windows, file_grid


def _file(tmp_path, n=120, step=300):
    import h5py
    t.NT = n
    fn = tmp_path / "20150101.001_lp_5min-cal.h5"
    t._write(fn, stripped=False)
    rng = np.random.default_rng(0)
    with h5py.File(fn, "r+") as f:
        tt = 1420070400 + step * np.arange(n)
        f["Time/UnixTime"][...] = np.c_[tt, tt + step]
        d = f["FittedParams/Fits"][()]
        d[:, :, :, 0, 1] = 1500 + rng.normal(0, 50, d.shape[:3])
        d[:, :, :, -1, 1] = 2500 + rng.normal(0, 80, d.shape[:3])
        f["FittedParams/Fits"][...] = d
    t.NT = 6
    return fn


def test_grid_and_windows_shape(tmp_path):
    grid = file_grid(_file(tmp_path), Stage3Config(scale="dti_plus_local"))
    assert list(grid.columns) == CHANNELS and (np.diff(grid.index) == 300).all()
    X, starts = cut_windows(grid)
    assert X.shape[1:] == (WINDOW_BINS, len(CHANNELS)) and len(X) == len(starts) > 10
    assert np.diff(starts).min() == 6 * 300


def test_one_minute_data_averaged_onto_5_min_grid(tmp_path):
    grid = file_grid(_file(tmp_path, n=600, step=60), Stage3Config(scale="dti_plus_local"))
    assert (np.diff(grid.index) == 300).all() and len(grid) == 120


def test_model_trains_and_scores():
    torch = pytest.importorskip("torch")
    from ssl_model import MaskedAutoencoder, anomaly_scores, masked_loss, normalise
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, WINDOW_BINS, len(CHANNELS))).astype(np.float32)
    X[0, :, :] = np.nan                      # fully missing window must not break anything
    Xn, obs, stats = normalise(X)
    x, o = torch.from_numpy(Xn), torch.from_numpy(obs)
    m = MaskedAutoencoder(len(CHANNELS), width=16, emb=8)
    gen = torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    first = masked_loss(m, x, o, 0.3, gen).item()
    for _ in range(30):
        loss = masked_loss(m, x, o, 0.3, gen)
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < first
    s = anomaly_scores(m, x, o, 0.3, repeats=2, seed=0)
    assert s.shape == (64,) and np.isfinite(s).all()
    assert m.embed(x, o).shape == (64, 8)


def test_conditioning_channels_never_hidden():
    torch = pytest.importorskip("torch")
    from ssl_model import hide_bins
    obs = torch.ones(50, WINDOW_BINS, 7)
    seen, hidden = hide_bins(obs, 0.5, torch.Generator().manual_seed(0), n_cond=3)
    assert hidden[..., -3:].sum() == 0 and (seen[..., -3:] == 1).all()
    assert hidden[..., :4].sum() > 0

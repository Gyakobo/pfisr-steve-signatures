import h5py
import numpy as np
import pytest

from pfisr_io import read_beam_series

NT, NB, NG = 6, 3, 5


def _write(path, stripped):
    p = "" if stripped else "FittedParams/"
    with h5py.File(path, "w") as f:
        bc = np.zeros((NB, 4)); bc[:, 0] = [64016, 64157, 64164]
        f["BeamCodes"] = bc
        t0 = 1_400_000_000 + 60 * np.arange(NT)
        f["UnixTime" if stripped else "Time/UnixTime"] = np.c_[t0, t0 + 60]
        f["Altitude" if stripped else "FittedParams/Altitude"] = np.tile(np.arange(150e3, 400e3, 50e3), (NB, 1))
        fits = np.zeros((NT, NB, NG, 2, 4)); errs = np.zeros_like(fits)
        fits[:, :, :, 0, 1] = 1500.0; fits[:, 1, 2, 0, 1] = np.arange(NT) + 1000  # Ti, beam 1, gate 2 (250 km)
        fits[:, :, :, -1, 1] = 2500.0; errs[:, :, :, 0, 1] = 50.0
        f[p + "Fits"] = fits; f[p + "Errors"] = errs
        f[p + "Ne"] = np.full((NT, NB, NG), 1e11); f[p + "dNe"] = np.full((NT, NB, NG), 1e10)


@pytest.mark.parametrize("stripped", [False, True])
def test_reads_up_b_beam_nearest_gate(tmp_path, stripped):
    fn = tmp_path / "x.h5"
    _write(fn, stripped)
    df = read_beam_series(fn, 240)
    assert df.attrs["beam_index"] == 1 and df.attrs["gate_index"] == 2
    assert df.gate_alt_km.iloc[0] == 250
    assert df.ti.tolist() == [1000, 1001, 1002, 1003, 1004, 1005]
    assert (df.te == 2500).all() and (df.t_mid - df.t_start == 30).all()
    assert df.attrs["gate_spacing_km"] == 50

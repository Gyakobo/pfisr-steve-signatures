import h5py
import numpy as np

import data_acquisition as da
from file_screening import screen_file
from test_acquisition import Flaky, server  # noqa: F401  (fixture)
from test_pfisr_io import _write


def test_passes_valid_file(tmp_path):
    fn = tmp_path / "ok.h5"
    _write(fn, stripped=False)
    row = screen_file(fn)
    assert row["pass"] and row["reason"] == "" and row["n_finite_ti_240"] == 6


def test_r1_no_up_b_beam(tmp_path):
    fn = tmp_path / "nobeam.h5"
    _write(fn, stripped=False)
    with h5py.File(fn, "r+") as f:
        bc = f["BeamCodes"][()]; bc[1, 0] = 64016; f["BeamCodes"][...] = bc
    row = screen_file(fn)
    assert not row["pass"] and row["reason"] == "R1: no up-B beam"
    assert "n_finite_ti_275" in row  # columns stay fixed


def test_r2_all_nan_at_one_altitude(tmp_path):
    fn = tmp_path / "nan.h5"
    _write(fn, stripped=False)
    with h5py.File(fn, "r+") as f:
        d = f["FittedParams/Fits"][()]; d[:, 1, 2, 0, 1] = np.nan; f["FittedParams/Fits"][...] = d
    row = screen_file(fn)            # gate 2 (250 km) is nearest both 240 and 275
    assert not row["pass"] and row["reason"] == "R2: Ti all-NaN at 240+275 km"


def test_unreadable_file(tmp_path):
    fn = tmp_path / "junk.h5"
    fn.write_bytes(b"not hdf5")
    row = screen_file(fn)
    assert not row["readable"] and row["reason"].startswith("unreadable")


def test_screen_only_downloads_screens_and_deletes(server, tmp_path, monkeypatch):
    src = tmp_path / "src.h5"
    _write(src, stripped=False)
    monkeypatch.setattr("test_acquisition.BODY", src.read_bytes())
    monkeypatch.setattr(da, "MANIFEST", tmp_path / "manifest.csv")
    lst = tmp_path / "list.txt"
    lst.write_text("20150101.001_lp_5min-cal.h5\n20150102.001_lp_5min-cal.h5\n")
    out_csv = tmp_path / "screen.csv"
    raw = tmp_path / "raw" / "amisr"
    Flaky.plan = []
    da.main(["amisr", "--all", "--screen-only", "--list", str(lst), "--out", str(raw),
             "--screen-out", str(out_csv)])
    rows = da.pd_read_files(out_csv)
    assert rows == ["20150101.001_lp_5min-cal.h5", "20150102.001_lp_5min-cal.h5"]
    assert not list((tmp_path / "raw" / "_screen_tmp").glob("*.h5"))   # deleted
    # rerun skips files already screened
    da.main(["amisr", "--all", "--screen-only", "--list", str(lst), "--out", str(raw),
             "--screen-out", str(out_csv)])
    assert len(da.pd_read_files(out_csv)) == 2


def test_corrupt_data_block_is_recorded_not_raised(tmp_path, monkeypatch):
    # header and BeamCodes readable, data block not (as with 20150107.001_lp_1min-fitcal.h5)
    fn = tmp_path / "corrupt.h5"
    _write(fn, stripped=False)
    import file_screening

    def boom(*a, **k):
        raise RuntimeError("Unable to synchronously check link existence (addr overflow)")
    monkeypatch.setattr(file_screening, "read_beam_series", boom)
    row = screen_file(fn)
    assert not row["pass"] and not row["readable"]
    assert row["reason"].startswith("unreadable: RuntimeError")

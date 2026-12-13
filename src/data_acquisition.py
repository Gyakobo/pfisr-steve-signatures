"""Fetch PFISR inputs and record a manifest (stage 1).

Run on a machine with network access to the archives:

  # original route: the 836 files behind the 2023 peak tables
  python src/data_acquisition.py amisr --limit 1          # try one file first
  python src/data_acquisition.py amisr --all

  # Madrigal route: find PFISR's instrument code, then list experiments/files
  python src/data_acquisition.py madrigal-instruments --match poker
  python src/data_acquisition.py madrigal-list --code <code> --start 2014-01-01 --end 2016-12-31
  python src/data_acquisition.py madrigal-get --file <path from the list> --out data/raw/madrigal

Madrigal requires a name, email and affiliation with each download; set
MADRIGAL_USER_NAME, MADRIGAL_USER_EMAIL and MADRIGAL_USER_AFFILIATION.
Every attempt, failed ones included, is appended to data/metadata/manifest.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "metadata" / "manifest.csv"
# 767 files of the final list + 69 used only for the 275 km table (docs/decisions.md)
ORIGINAL_LIST = ROOT / "data" / "metadata" / "pfisr_stage2_inputs.txt"
AMISR_URL = "https://data.amisr.com/database/dbase_site_media/PFISR/Experiments/{exp}/DataFiles/{name}"
MADRIGAL_URL = "https://isr.sri.com/madrigal/"
RETRY_BASE_S = 30
FIELDS = ["file", "source", "url", "status", "detail", "bytes", "sha256", "fetched_utc"]


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def log(row):
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    new = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def fetch_amisr(name, out_dir, retries=5, timeout=120):
    """Download one file. Retries timeouts and server errors (5xx) with
    backoff of 30, 60, 120, 240, ... s; gives up at once on 403/404."""
    url = AMISR_URL.format(exp=name.split("_")[0], name=name)
    dest = out_dir / name
    if dest.exists():
        return {"file": name, "source": "amisr", "url": url, "status": "present",
                "bytes": dest.stat().st_size, "sha256": sha256(dest), "fetched_utc": now()}
    tmp = dest.with_suffix(dest.suffix + ".part")
    detail = ""
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
                expected = r.headers.get("Content-Length")
                shutil.copyfileobj(r, f, 1 << 20)
            got = tmp.stat().st_size
            if expected is not None and got != int(expected):
                raise OSError(f"truncated: {got} of {expected} bytes")
            tmp.rename(dest)
            return {"file": name, "source": "amisr", "url": url, "status": "ok",
                    "detail": f"attempt {attempt + 1}", "bytes": got,
                    "sha256": sha256(dest), "fetched_utc": now()}
        except urllib.error.HTTPError as e:
            detail = f"HTTP {e.code}"
            if e.code in (403, 404):
                break
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            detail = f"{type(e).__name__}: {e}"
        if attempt < retries:
            wait = RETRY_BASE_S * 2 ** attempt
            print(f"    {name}: {detail}; retry {attempt + 1}/{retries} in {wait} s", flush=True)
            time.sleep(wait)
    tmp.unlink(missing_ok=True)
    return {"file": name, "source": "amisr", "url": url, "status": "failed",
            "detail": f"{detail} after {attempt + 1} attempts", "fetched_utc": now()}


def cmd_amisr(a):
    names = [n.strip() for n in open(a.list) if n.strip()]
    if not a.all:
        names = names[: a.limit]
    out = Path(a.out)
    if a.screen_only:
        # download, screen, record, delete: checks the rules without keeping the file
        from file_screening import screen_file
        out = out.parent / "_screen_tmp"
        done = set()
        if Path(a.screen_out).exists():
            done = set(pd_read_files(a.screen_out))
        names = [n for n in names if n not in done]
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for i, n in enumerate(names, 1):
        row = fetch_amisr(n, out, retries=a.retries)
        if a.screen_only and row["status"] in ("ok", "present"):
            try:
                append_row(a.screen_out, screen_file(out / n))
            finally:
                (out / n).unlink(missing_ok=True)
            row["status"] = "screened_deleted"
        log(row)
        failed += row["status"] == "failed"
        print(f"[{i}/{len(names)}] {n}: {row['status']} {row.get('detail', '')}", flush=True)
    print(f"done: {len(names) - failed} ok/present, {failed} failed (see {MANIFEST})")
    return 1 if failed else 0


def pd_read_files(path):
    with open(path, newline="") as f:
        return [r["file"] for r in csv.DictReader(f)]


def append_row(path, row):
    """Append one screening row; the header is fixed by the first row written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with open(path, newline="") as f:
            fields = next(csv.reader(f))
    else:
        fields = list(row)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if f.tell() == 0:
            w.writeheader()
        w.writerow(row)


def madrigal():
    import madrigalWeb.madrigalWeb as mw
    return mw.MadrigalData(MADRIGAL_URL)


def cmd_instruments(a):
    for inst in madrigal().getAllInstruments():
        if a.match.lower() in inst.name.lower():
            print(inst.code, inst.mnemonic, inst.name, inst.latitude, inst.longitude)


def cmd_mlist(a):
    s = dt.date.fromisoformat(a.start)
    e = dt.date.fromisoformat(a.end)
    m = madrigal()
    exps = m.getExperiments(a.code, s.year, s.month, s.day, 0, 0, 0, e.year, e.month, e.day, 23, 59, 59)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["exp_id", "exp_name", "start", "end", "file", "kindat", "kindatdesc", "status"])
        for x in exps:
            st = f"{x.startyear:04d}-{x.startmonth:02d}-{x.startday:02d}T{x.starthour:02d}:{x.startmin:02d}"
            en = f"{x.endyear:04d}-{x.endmonth:02d}-{x.endday:02d}T{x.endhour:02d}:{x.endmin:02d}"
            for fl in m.getExperimentFiles(x.id):
                w.writerow([x.id, x.name, st, en, fl.name, fl.kindat, fl.kindatdesc, fl.status])
    print(f"{len(exps)} experiments listed in {out}")


def cmd_mget(a):
    who = [os.environ.get(k) for k in ("MADRIGAL_USER_NAME", "MADRIGAL_USER_EMAIL", "MADRIGAL_USER_AFFILIATION")]
    if not all(who):
        sys.exit("set MADRIGAL_USER_NAME, MADRIGAL_USER_EMAIL and MADRIGAL_USER_AFFILIATION")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (Path(a.file).stem + ".hdf5")
    try:
        madrigal().downloadFile(a.file, str(dest), *who, format="hdf5")
        log({"file": a.file, "source": "madrigal", "url": MADRIGAL_URL, "status": "ok",
             "bytes": dest.stat().st_size, "sha256": sha256(dest), "fetched_utc": now()})
    except Exception as e:  # logged, never swallowed
        log({"file": a.file, "source": "madrigal", "url": MADRIGAL_URL, "status": "failed",
             "detail": f"{type(e).__name__}: {e}", "fetched_utc": now()})
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("amisr", help="download the original file list from data.amisr.com")
    s.add_argument("--list", default=str(ORIGINAL_LIST))
    s.add_argument("--out", default=str(ROOT / "data" / "raw" / "amisr"))
    s.add_argument("--retries", type=int, default=5, help="retries per file on timeouts and 5xx")
    s.add_argument("--screen-only", action="store_true",
                   help="screen each file with file_screening.py, record the result, delete the file")
    s.add_argument("--screen-out", default=str(ROOT / "results" / "file_screening_dropped.csv"))
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--limit", type=int)
    g.add_argument("--all", action="store_true")
    s.set_defaults(fn=cmd_amisr)
    s = sub.add_parser("madrigal-instruments")
    s.add_argument("--match", default="poker")
    s.set_defaults(fn=cmd_instruments)
    s = sub.add_parser("madrigal-list")
    s.add_argument("--code", type=int, required=True)
    s.add_argument("--start", required=True)
    s.add_argument("--end", required=True)
    s.add_argument("--out", default=str(ROOT / "data" / "metadata" / "madrigal_pfisr_files.csv"))
    s.set_defaults(fn=cmd_mlist)
    s = sub.add_parser("madrigal-get")
    s.add_argument("--file", required=True)
    s.add_argument("--out", default=str(ROOT / "data" / "raw" / "madrigal"))
    s.set_defaults(fn=cmd_mget)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

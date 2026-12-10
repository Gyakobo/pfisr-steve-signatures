"""Screen downloaded files with the coded validity rules (R1, R2).

  python experiments/02_screen_files.py --raw data/raw/amisr

Writes results/file_screening.csv, one row per file, with pass/fail, the
rule that failed and per-altitude sample counts. To check the rules against
the original manual screening, also screen the files that were dropped from
the input list (they are downloaded, screened and deleted one at a time):

  python src/data_acquisition.py amisr --all --screen-only \
      --list data/metadata/pfisr_dropped_2014_2016.txt
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from file_screening import screen_file  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--out", default=str(ROOT / "results" / "file_screening.csv"))
    a = p.parse_args(argv)
    rows = [screen_file(f) for f in sorted(Path(a.raw).glob("*.h5"))]
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} files: {int(df['pass'].sum())} pass")
    print(df.loc[~df["pass"], "reason"].str.split(":").str[0].value_counts().to_string())


if __name__ == "__main__":
    main()

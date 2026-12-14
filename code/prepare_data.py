"""Build the harmonised analysis table from WHO GSHS public-use files.

manifest.csv columns: file,country,year  (file relative to --data-dir)
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from harmonize import load_all

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--data-dir", required=True)
ap.add_argument("--out", default="harmonised.parquet")
a = ap.parse_args()
man = pd.read_csv(a.manifest)
df, reports = load_all(man, Path(a.data_dir))
df.to_parquet(a.out, index=False)
Path(a.out).with_suffix(".report.json").write_text(json.dumps(reports, indent=1))
print(df.groupby("survey").size())

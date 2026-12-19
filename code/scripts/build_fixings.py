#!/usr/bin/env python3
"""Parse the DSTA fixings file into a table of fixings.

    python code/scripts/build_fixings.py

Reads data/raw/dsta/mts-fixings-publicatie.ods (manifest.json) from 2021 on and writes
data/processed/dsta/fixings.csv plus parse_report.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from curvedowndate.dsta import fixings_frame, read_workbook  # noqa: E402
from curvedowndate.panel import DUTCH_GREEN_LOANS  # noqa: E402

RAW = ROOT / "data" / "raw" / "dsta"
OUT = ROOT / "data" / "processed" / "dsta"


def main():
    entry = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))[0]
    frame = fixings_frame(read_workbook(RAW / entry["file"], first_year=2021)).sort_values(["date", "maturity"])
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "fixings.csv", index=False, float_format="%.17g")
    priced = frame.dropna(subset=["price_clean"])
    report = {
        "file_sha256": entry["sha256"], "retrieved_utc": entry["retrieved_utc"], "rows": int(len(frame)),
        "dates": int(frame["date"].nunique()), "first_date": str(frame["date"].min()), "last_date": str(frame["date"].max()),
        "loans": int(frame["isin"].nunique()), "rows_without_fixing": int(frame["price_clean"].isna().sum()),
        "rows_without_coupon_or_maturity": int(frame[["coupon_pct", "maturity"]].isna().any(axis=1).sum()),
        "invalid_isins": int((~frame["isin_valid"]).sum()),
        "green_loans_in_file": sorted(set(frame["isin"]) & DUTCH_GREEN_LOANS),
        "fixings_per_date": {k: float(v) for k, v in priced.groupby("date").size().describe().items()},
    }
    (OUT / "parse_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

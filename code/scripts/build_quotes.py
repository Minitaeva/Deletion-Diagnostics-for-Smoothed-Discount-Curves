#!/usr/bin/env python3
"""Parse every monthly workbook listed in the manifest into one table of daily quotes.

    python code/scripts/build_quotes.py

Reads data/raw/bundesbank/<YYYY-MM>-excel-data.xlsx (manifest.json) and writes
data/processed/bundesbank/quotes.csv plus parse_report.json with the sheet and issue counts.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from curvedowndate.bundesbank import quotes_frame, read_workbook  # noqa: E402

RAW = ROOT / "data" / "raw" / "bundesbank"
OUT = ROOT / "data" / "processed" / "bundesbank"


def main():
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    frames, report = [], []
    for entry in manifest:
        sheets = read_workbook(RAW / entry["file"])
        frame = quotes_frame(sheets)
        frame.insert(0, "month", entry["month"])
        frames.append(frame)
        report.append({
            "month": entry["month"], "sha256": entry["sha256"], "sheets": len(sheets),
            "first": sheets[0].name, "last": sheets[-1].name,
            "records": int(len(frame)), "layouts": sorted(set(frame["layout"])),
            "incomplete_quotes": int(frame[["coupon_pct", "price_clean", "price_dirty"]].isna().any(axis=1).sum()),
            "issues": [f"{s.name}: {issue}" for s in sheets for issue in s.issues],
        })
        print(f"{entry['month']} sheets {len(sheets):2d} records {len(frame):5d} layouts {sorted(set(frame['layout']))}")
    quotes = pd.concat(frames, ignore_index=True)
    # Two sheets of the archive are unedited copies of the previous day (24.01.2024, 07.07.2025):
    # their title carries the true day, so every record exists twice.
    key = ["date", "isin"]
    duplicated = quotes[quotes.duplicated(key, keep=False)]
    value_columns = [c for c in quotes.columns if c not in ("month", "layout")]
    inconsistent = duplicated.duplicated(value_columns, keep=False)
    if not inconsistent.all():
        raise ValueError(f"duplicate quotes with different values on {sorted(set(duplicated.loc[~inconsistent, 'date']))}")
    quotes = quotes.drop_duplicates(key, keep="first").reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    quotes.to_csv(OUT / "quotes.csv", index=False, float_format="%.17g")
    issues = sum(len(r["issues"]) for r in report)
    summary = {
        "months": len(report), "sheets": int(sum(r["sheets"] for r in report)),
        "sheets_with_issues": sum(bool(r["issues"]) for r in report), "issues": issues,
        "records": int(len(quotes)), "first_date": str(quotes["date"].min()), "last_date": str(quotes["date"].max()),
        "incomplete_quotes": int(sum(r["incomplete_quotes"] for r in report)),
        "layouts": sorted(set(quotes["layout"])),
        "duplicate_records_dropped": int(len(duplicated) // 2),
        "stale_sheets": [issue for r in report for issue in r["issues"] if "sheet name spells" in issue],
    }
    (OUT / "parse_report.json").write_text(json.dumps({"summary": summary, "months": report}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

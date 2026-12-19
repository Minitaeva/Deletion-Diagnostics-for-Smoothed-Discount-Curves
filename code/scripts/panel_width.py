"""Sensitivity of the band diagnostics to the width of the bands, on the quarterly dates
(docs/DECISIONS.md, D14).

    python code/scripts/panel_width.py --market de     widths 0.5, 1 and 2 years
    python code/scripts/panel_width.py --market nl     widths 1, 2 and 4 years

Reads the quotes of the quarterly headline dates and writes
data/processed/panel/<market>_width.csv: the band table of every date for every width.
"""
import argparse
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import pandas as pd  # noqa: E402

from curvedowndate import panelstats as ps  # noqa: E402
from curvedowndate.panel import MARKETS, cross_section, day_diagnostics, dsta_quotes, screen_day  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
PANEL = PROCESSED / "panel"
QUOTES = {
    "de": lambda: pd.read_csv(PROCESSED / "bundesbank" / "quotes.csv"),
    "nl": lambda: dsta_quotes(pd.read_csv(PROCESSED / "dsta" / "fixings.csv")),
}
WIDTHS = {"de": (0.5, 1.0, 2.0), "nl": (1.0, 2.0, 4.0)}


def run(job):
    market, frame, widths = job
    screen = screen_day(frame, market)
    if not (len(screen.kept) and screen.confirmed):
        return []
    tables = []
    for width in widths:
        bands, _ = day_diagnostics(cross_section(screen), width)
        bands.insert(0, "width", width)
        tables.append(bands)
    table = pd.concat(tables, ignore_index=True)
    table.insert(0, "date", screen.quote_day)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--market", required=True, choices=sorted(WIDTHS))
    opts = parser.parse_args()
    market = MARKETS[opts.market]
    quotes = QUOTES[opts.market]()
    quotes["date"] = pd.to_datetime(quotes["date"]).dt.date
    quotes["maturity"] = pd.to_datetime(quotes["maturity"]).dt.date
    days = pd.read_csv(PANEL / f"{opts.market}_days.csv")
    dates = ps.headline_dates(days)
    jobs = [(market, frame, WIDTHS[opts.market]) for _, frame in quotes.groupby("date", sort=True)
            if frame["date"].iloc[0] in dates]
    import multiprocessing as mp
    with mp.Pool(min(len(jobs), max(1, (os.cpu_count() or 2) - 4))) as pool:
        tables = [t for t in pool.imap(run, jobs) if len(t)]
    table = pd.concat(tables, ignore_index=True).sort_values(["date", "width", "band"])
    table.to_csv(PANEL / f"{opts.market}_width.csv", index=False, float_format="%.10g")
    used = table[table["n_removed"] > 0]
    print(f"{opts.market}: {table['date'].nunique()} dates")
    for width, frame in used.groupby("width"):
        summary = frame.groupby("band").agg(F=("F", "median"), shift_bp=("shift_bp", lambda x: x.abs().median()),
                                            n=("n_removed", "median"))
        print(f"  width {width}:")
        print(summary.round(3).T.to_string())


if __name__ == "__main__":
    main()

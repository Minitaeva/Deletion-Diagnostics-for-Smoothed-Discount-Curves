"""Classify the quote days of one market by screening only (no diagnostics).

    python code/scripts/screen_days.py de

Writes data/processed/panel/<market>_screen.csv with one row per quote day: settlement,
inferred settlement, match shares, the numbers of selected bonds and the flags.  Used to
check that the day-level gate of `screen_day` does not change a panel that was computed
before an edit of the gate.
"""
import argparse
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import pandas as pd  # noqa: E402

from curvedowndate.panel import MARKETS, screen_day  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
QUOTES = {
    "de": lambda: pd.read_csv(PROCESSED / "bundesbank" / "quotes.csv"),
}


def screen(job):
    market, frame = job
    try:
        s = screen_day(frame, market)
        return {"date": frame["date"].iloc[0], "confirmed": bool(s.confirmed), "kept": len(s.kept),
                "share": s.inferred.scores[s.rule], "flags": "; ".join(s.flags)}
    except Exception as error:  # reported, not raised: one broken day must not stop the pass
        return {"date": frame["date"].iloc[0], "confirmed": False, "kept": 0, "share": float("nan"),
                "flags": f"error {type(error).__name__}: {error}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--market", required=True, choices=sorted(QUOTES))
    parser.add_argument("--end", default="2026-10-30")
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    opts = parser.parse_args()
    quotes = QUOTES[opts.market]()
    quotes["date"] = pd.to_datetime(quotes["date"]).dt.date
    quotes["maturity"] = pd.to_datetime(quotes["maturity"]).dt.date
    quotes = quotes[quotes["date"] <= pd.Timestamp(opts.end).date()]
    jobs = [(MARKETS[opts.market], frame) for _, frame in quotes.groupby("date", sort=True)]
    started = time.time()
    import multiprocessing as mp
    with mp.Pool(opts.processes) as pool:
        rows = list(pool.imap(screen, jobs))
    table = pd.DataFrame(rows).sort_values("date")
    out = PROCESSED / "panel" / f"{opts.market}_screen.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    flags = table.loc[~table["confirmed"], "flags"].str.replace(r"\d+", "#", regex=True).value_counts().to_dict()
    print(f"{opts.market}: {len(table)} days, {int(table['confirmed'].sum())} confirmed, {time.time() - started:.0f} s")
    print(flags)


if __name__ == "__main__":
    main()

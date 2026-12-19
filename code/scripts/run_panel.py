"""Daily diagnostics of one sovereign bond panel (docs/DECISIONS.md, D11-D14 and D17).

    python code/scripts/run_panel.py --market de            German Federal bonds, one-year bands
    python code/scripts/run_panel.py --market nl            Dutch State loans, two-year bands
    python code/scripts/run_panel.py --market de --width 2  sensitivity to the band width

Reads data/processed/bundesbank/quotes.csv (de) or data/processed/dsta/fixings.csv (nl) and
writes data/processed/panel/<market>_days.csv, <market>_bands.csv, <market>_excluded.csv and
<market>_summary.json (suffix "_w<width>" when the width is overridden).  A quote day whose
yields do not confirm the settlement day is listed without cross-section.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import pandas as pd  # noqa: E402

from curvedowndate.panel import (  # noqa: E402
    MARKETS, cross_section, day_diagnostics, dsta_quotes, screen_day,
)

PROCESSED = ROOT / "data" / "processed"
QUOTES = {
    "de": lambda: pd.read_csv(PROCESSED / "bundesbank" / "quotes.csv"),
    "nl": lambda: dsta_quotes(pd.read_csv(PROCESSED / "dsta" / "fixings.csv")),
}
OUT = PROCESSED / "panel"
DAY_INFO = ("lam", "loocv", "sigma_hat", "edf", "m", "rank", "train_rmse", "tau_min", "tau_max")


def run_day(job):
    """Screening and band diagnostics of one quote day."""
    _, frame, market, width = job
    quote_day = frame["date"].iloc[0]
    try:
        screen = screen_day(frame, market)
        day = {
            "date": quote_day, "settlement": screen.settlement, "rule": screen.rule,
            "inferred_rule": screen.inferred.rule, "inferred_settlement": screen.inferred.day,
            "match_share": screen.inferred.scores[screen.rule], "confirmed": bool(screen.confirmed),
            "n_quotes": int(len(frame)), "n_selected": int(len(screen.kept)),
            "n_green": int(frame["is_green"].sum()),
            "n_inflation_linked": int(frame["is_inflation_linked"].sum()),
            "flags": "; ".join(screen.flags), "error": "",
        }
        day.update({name: float("nan") for name in DAY_INFO})
        excluded = screen.excluded.copy()
        bands = pd.DataFrame()
        if len(screen.kept) and screen.confirmed:
            bands, info = day_diagnostics(cross_section(screen), width)
            day.update(info)
    except Exception as error:  # a single broken day must not stop the panel; it is reported
        day = {"date": quote_day, "error": f"{type(error).__name__}: {error}", "flags": ""}
        bands, excluded = pd.DataFrame(), pd.DataFrame()
    return day, bands, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--market", required=True, choices=sorted(MARKETS))
    parser.add_argument("--end", default="2026-10-30", help="last quote day of the panel (inclusive)")
    parser.add_argument("--width", type=float, default=None, help="band width in years (default: that of the market)")
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    opts = parser.parse_args()
    market = MARKETS[opts.market]
    width = market.band_width if opts.width is None else opts.width
    quotes = QUOTES[opts.market]()
    quotes["date"] = pd.to_datetime(quotes["date"]).dt.date
    quotes["maturity"] = pd.to_datetime(quotes["maturity"]).dt.date
    quotes = quotes[quotes["date"] <= pd.Timestamp(opts.end).date()]
    jobs = [(str(day), frame, market, width) for day, frame in quotes.groupby("date", sort=True)]
    print(f"{opts.market}: {len(jobs)} quote days, band width {width}, {opts.processes} processes", flush=True)
    started = time.time()
    import multiprocessing as mp
    days, bands, excluded = [], [], []
    with mp.Pool(opts.processes) as pool:
        for done, (day, band_table, dropped) in enumerate(pool.imap(run_day, jobs), 1):
            if len(band_table):
                band_table.insert(0, "date", day["date"])
                bands.append(band_table)
            if len(dropped):
                dropped.insert(0, "date", day["date"])
                excluded.append(dropped)
            days.append(day)
            if done % 250 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] {time.time() - started:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if opts.width is None else f"_w{opts.width:g}"
    stem = f"{opts.market}{suffix}"
    day_table = pd.DataFrame(days).sort_values("date")
    band_table = pd.concat(bands, ignore_index=True).sort_values(["date", "band"])
    excluded_table = pd.concat(excluded, ignore_index=True).sort_values(["date", "tau"])
    day_table.to_csv(OUT / f"{stem}_days.csv", index=False, float_format="%.10g")
    band_table.to_csv(OUT / f"{stem}_bands.csv", index=False, float_format="%.10g")
    excluded_table.to_csv(OUT / f"{stem}_excluded.csv", index=False, float_format="%.10g")
    with_cross_section = day_table["m"].fillna(0) > 0
    for column in ("error", "flags"):                     # a day that raised carries neither
        if column not in day_table:
            day_table[column] = ""
        day_table[column] = day_table[column].fillna("")
    for column in ("n_selected", "match_share"):
        if column not in day_table:
            day_table[column] = np.nan
        day_table[column] = day_table[column].fillna(0)
    reasons = excluded_table.groupby(["date", "reason"]).size().groupby("reason").agg(["mean", "max", "sum"])
    errors = {str(row["date"]): row["error"] for _, row in day_table[day_table["error"].ne("")].iterrows()}
    summary = {
        "market": opts.market, "quote_days": len(jobs), "first": str(day_table["date"].iloc[0]),
        "end": opts.end, "band_width": width, "days_with_cross_section": int(with_cross_section.sum()),
        "errors": errors,
        "days_without_cross_section": [
            {"date": str(row["date"]), "selected": int(row["n_selected"]), "share": float(row["match_share"]),
             "flags": row["flags"]}
            for _, row in day_table[~with_cross_section].iterrows()],
        "selected_bonds": {k: float(v) for k, v in day_table.loc[with_cross_section, "n_selected"].describe().items()},
        "settlement_rule_disagreements": int(day_table["flags"].str.contains("yields suggest").sum()),
        "low_yield_agreement_days": int(day_table["flags"].str.contains("yields agree").sum()),
        "few_bond_days": int(day_table["flags"].str.contains("only").sum()),
        "dirty_price_flags": int(day_table["flags"].str.contains("different accrual day").sum()),
        "exclusions": {reason: {"per_day_mean": float(r["mean"]), "per_day_max": int(r["max"]), "total": int(r["sum"])}
                       for reason, r in reasons.iterrows()},
        "seconds": round(time.time() - started, 1),
    }
    (OUT / f"{stem}_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()

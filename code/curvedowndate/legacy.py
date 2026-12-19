"""Frozen October-2026 snapshot: 43 German Federal bonds quoted on three dates.

The sources are copied unchanged from the original reproduction package into
data/raw/legacy_oct2026 and serve as the reference of the regression tests.

One column of that package is unusable: prices_three_dates.csv carries a corrupted `isin`
column (the script wrote the pandas method `DataFrame.isin` instead of the column). The
price columns are intact. This module therefore takes the ISINs and the 9 Oct prices from
bund_curve_selected_2026-10-09.csv and the 19 and 26 Oct prices from the list literals of
the frozen research.py, which are parsed as source text and never executed.
"""
import ast
import os
from datetime import date
from pathlib import Path

import pandas as pd

from .design import Bond, CrossSection, build_cross_section
from .grid import CurveGrid, DEFAULT_GRID

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "legacy_oct2026"
QUOTES = ("2026-10-09", "2026-10-19", "2026-10-26")
SETTLEMENT = {"2026-10-09": "2026-10-13", "2026-10-19": "2026-10-21", "2026-10-26": "2026-10-28"}


def legacy_dir() -> Path:
    return Path(os.environ.get("CDD_LEGACY_DIR", DEFAULT_DIR))


def price_literals(research_py) -> dict:
    """Dirty-price lists assigned to SOURCES in research.py, by quote date."""
    tree = ast.parse(Path(research_py).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SOURCES" for t in node.targets
        ):
            return {
                ast.literal_eval(k): ast.literal_eval(v)
                for k, v in zip(node.value.keys, node.value.values)
                if isinstance(v, ast.List)
            }
    raise ValueError("SOURCES not found")


def legacy_table(root=None) -> pd.DataFrame:
    """ISIN, maturity, coupon and dirty prices of the snapshot, one row per bond."""
    root = legacy_dir() if root is None else Path(root)
    sel = pd.read_csv(root / "bund_curve_selected_2026-10-09.csv")
    lit = price_literals(root / "research.py")
    tab = pd.DataFrame(
        {"isin": sel["isin"], "maturity": sel["maturity"], "coupon_pct": sel["coupon_pct"]}
    )
    tab["dirty_2026-10-09"] = sel["dirty_price"].astype(float)
    for day in ("2026-10-19", "2026-10-26"):
        if len(lit[day]) != len(tab):
            raise ValueError(f"{len(lit[day])} prices for {day}, expected {len(tab)}")
        tab["dirty_" + day] = lit[day]
    return tab


def load_snapshot(root=None, grid: CurveGrid = DEFAULT_GRID) -> dict:
    """Cross-sections of the three quote dates, keyed by quote date."""
    tab = legacy_table(root)
    bonds = [
        Bond(str(r["isin"]), float(r["coupon_pct"]), date.fromisoformat(str(r["maturity"])))
        for _, r in tab.iterrows()
    ]
    return {
        day: build_cross_section(
            bonds, tab["dirty_" + day].to_numpy(float), date.fromisoformat(SETTLEMENT[day]), grid
        )
        for day in QUOTES
    }


def read_reference(root=None):
    """Frozen outputs of the original study: per-scenario and per-date tables."""
    root = legacy_dir() if root is None else Path(root)
    return (
        pd.read_csv(root / "results_by_band.csv"),
        pd.read_csv(root / "dates_and_lambda.csv"),
    )

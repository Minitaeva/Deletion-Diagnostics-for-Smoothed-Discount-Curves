"""The ten one-year-band deletions of the original protocol, as a reusable function."""
import numpy as np
import pandas as pd

from .deletion import band_rows, diagnose
from .estimators import fit, loocv_lambda, zero_rates


def band_protocol(cs, lam, width=1.0, bands=range(10)):
    """Delete every band [low, low + width) in turn and evaluate at the band midpoint."""
    base = fit(cs.A, cs.target, lam, cs.L)
    rows_out = []
    for low in bands:
        rows = band_rows(cs.maturity_years, low, width)
        if len(rows) == 0:
            continue
        t = low + width / 2
        j = int(round(t / cs.grid.step)) - 1
        d = diagnose(cs.A, cs.target, cs.L, lam, rows, cs.grid.node(t), base=base)
        rows_out.append({
            "band": f"{low}-{low + width:g}",
            "n_removed": d.b,
            "t_years": t,
            "lambda": lam,
            "F": d.F,
            "variance_added": d.variance_added,
            "eta_max": d.eta,
            "F_uniform_bound": d.uniform_bound,
            "shift_D_abs": abs(d.shift_q),
            "shift_bound": d.certificate,
            "bound_ratio": d.certificate / abs(d.shift_q),
            "heldout_price_RMSE": d.heldout_pricing_error,
            "cos": d.cos,
            "model_yield_full_pct": zero_rates(d.d_hat, cs.grid)[j],
            "model_yield_deleted_pct": zero_rates(d.d_minus, cs.grid)[j],
        })
    return pd.DataFrame(rows_out)


def snapshot_tables(snapshot, lam_by_date=None):
    """Per-scenario and per-date tables for a {date: CrossSection} mapping."""
    results, dates = [], []
    for day, cs in snapshot.items():
        if lam_by_date is None:
            lam, cv = loocv_lambda(cs.A, cs.target, cs.L)
        else:
            lam, cv = lam_by_date[day], np.nan
        _, d_hat = fit(cs.A, cs.target, lam, cs.L)
        table = band_protocol(cs, lam)
        table.insert(0, "date", day)
        results.append(table)
        dates.append({
            "date": day, "lambda": lam, "loocv": cv,
            "full_train_RMSE": float(np.sqrt(np.mean((cs.A @ d_hat - cs.target) ** 2))),
            "rank": int(np.linalg.matrix_rank(cs.A)),
            "maturity0": float(cs.maturity_years.min()),
            "maturitymax": float(cs.maturity_years.max()),
        })
    return pd.concat(results, ignore_index=True), pd.DataFrame(dates)


SHARED_COLUMNS = [
    "band", "n_removed", "t_years", "lambda", "F", "variance_added", "eta_max",
    "F_uniform_bound", "shift_D_abs", "shift_bound", "bound_ratio", "heldout_price_RMSE",
    "model_yield_full_pct", "model_yield_deleted_pct",
]


def max_relative_deviation(new, frozen):
    """Largest relative difference over the shared columns, by column."""
    out = {}
    for col in SHARED_COLUMNS:
        if col in ("band",):
            assert (new[col].to_numpy() == frozen[col].to_numpy()).all()
            continue
        a, b = new[col].to_numpy(float), frozen[col].to_numpy(float)
        out[col] = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
    return out

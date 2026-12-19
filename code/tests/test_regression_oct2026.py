"""Refactored code must reproduce the frozen October-2026 tables.

The reference CSV files store 10 significant digits, hence the 2e-9 relative tolerance.
"""
import numpy as np
import pytest

from curvedowndate.deletion import band_rows, diagnose
from curvedowndate.estimators import fit, loocv_lambda, zero_rates
from curvedowndate.grid import DEFAULT_GRID
from curvedowndate.legacy import QUOTES, load_snapshot, read_reference

RTOL = 2e-9
COLUMNS = (
    "F", "variance_added", "eta_max", "F_uniform_bound", "shift_D_abs", "shift_bound",
    "bound_ratio", "heldout_price_RMSE", "model_yield_full_pct", "model_yield_deleted_pct",
)


@pytest.fixture(scope="module")
def snapshot():
    return load_snapshot()


@pytest.fixture(scope="module")
def reference():
    return read_reference()


def test_snapshot_shape(snapshot):
    for day in QUOTES:
        cs = snapshot[day]
        assert cs.A.shape == (43, 21)
        assert np.linalg.matrix_rank(cs.A) == 20
        assert cs.maturity_years.min() > 0.1
        assert cs.maturity_years.max() < DEFAULT_GRID.t_max


def test_lambda_and_full_fit_per_date(snapshot, reference):
    _, dates = reference
    for day in QUOTES:
        cs = snapshot[day]
        lam, cv = loocv_lambda(cs.A, cs.target, cs.L)
        ref = dates[dates["date"] == day].iloc[0]
        assert lam == pytest.approx(ref["lambda"], rel=RTOL), day
        assert cv == pytest.approx(ref["loocv"], rel=RTOL), day
        _, d_hat = fit(cs.A, cs.target, lam, cs.L)
        rmse = np.sqrt(np.mean((cs.A @ d_hat - cs.target) ** 2))
        assert rmse == pytest.approx(ref["full_train_RMSE"], rel=RTOL), day


def test_30_scenarios(snapshot, reference):
    results, dates = reference
    assert len(results) == 30
    seen = 0
    for day in QUOTES:
        cs = snapshot[day]
        lam = float(dates.loc[dates["date"] == day, "lambda"].iloc[0])
        base = fit(cs.A, cs.target, lam, cs.L)
        for low in range(10):
            rows = band_rows(cs.maturity_years, low)
            if len(rows) == 0:
                continue
            ref = results[(results["date"] == day) & (results["band"] == f"{low}-{low + 1}")].iloc[0]
            j = 2 * low  # knot t = low + 0.5
            d = diagnose(cs.A, cs.target, cs.L, lam, rows, DEFAULT_GRID.node(low + 0.5), base=base)
            got = {
                "F": d.F,
                "variance_added": d.variance_added,
                "eta_max": d.eta,
                "F_uniform_bound": d.uniform_bound,
                "shift_D_abs": abs(d.shift_q),
                "shift_bound": d.certificate,
                "bound_ratio": d.certificate / abs(d.shift_q),
                "heldout_price_RMSE": d.heldout_pricing_error,
                "model_yield_full_pct": zero_rates(d.d_hat, cs.grid)[j],
                "model_yield_deleted_pct": zero_rates(d.d_minus, cs.grid)[j],
            }
            assert d.b == int(ref["n_removed"]), (day, low)
            for key in COLUMNS:
                assert got[key] == pytest.approx(ref[key], rel=RTOL), (day, low, key, got[key], ref[key])
            assert 1.0 <= d.F <= d.uniform_bound, (day, low)
            assert abs(d.shift_q) <= d.certificate * (1 + 1e-9), (day, low)
            seen += 1
    assert seen == 30

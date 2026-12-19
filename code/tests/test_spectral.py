"""The spectral evaluation of the LOO curve must match the direct one and the exact one."""
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from curvedowndate.deletion import band_rows
from curvedowndate.estimators import LAMBDA_GRID, loocv_curve, loocv_lambda
from curvedowndate.legacy import QUOTES, load_snapshot
from curvedowndate.spectral import loocv_curve_fast, loocv_lambda_fast

from conftest import scenario


def assert_same_curve(A, z, L):
    direct = loocv_curve(A, z, L, LAMBDA_GRID)
    fast = loocv_curve_fast(A, z, L, LAMBDA_GRID)
    assert_array_equal(np.isnan(fast), np.isnan(direct))
    # the spectral evaluation is accurate to about 1e-10 absolute far from its reference value
    assert_allclose(fast, direct, rtol=1e-8, atol=1e-11, equal_nan=True)
    lam_d, cv_d = loocv_lambda(A, z, L)
    lam_f, cv_f = loocv_lambda_fast(A, z, L)
    assert lam_f == lam_d
    assert cv_f == pytest.approx(cv_d, rel=1e-9)


def exact_solve(M, rhs):
    """Gaussian elimination over the rationals; the float inputs are taken exactly."""
    n = len(rhs)
    a = [[Fraction(float(M[i, j])) for j in range(n)] + [Fraction(float(rhs[i]))] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if a[r][c] != 0)
        a[c], a[p] = a[p], a[c]
        for r in range(n):
            if r != c and a[r][c] != 0:
                f = a[r][c] / a[c][c]
                a[r] = [x - f * y for x, y in zip(a[r], a[c])]
    return np.array([float(a[i][n] / a[i][i]) for i in range(n)])


def exact_loocv(A, z, L, lam):
    H = A.T @ A + lam * L
    e = z - A @ exact_solve(H, A.T @ z)
    h = np.array([a @ exact_solve(H, a) for a in A])
    return float(np.sqrt(np.mean((e / (1 - h)) ** 2)))


@pytest.mark.parametrize("seed", range(4))
def test_random_problems(seed):
    s = scenario(seed, random_lam=False)
    assert_same_curve(s.A, s.A @ s.d_star + s.eps, s.L)


def test_snapshot_designs_full_and_reduced():
    snap = load_snapshot()
    for day in QUOTES:
        cs = snap[day]
        assert_same_curve(cs.A, cs.target, cs.L)
        for low in range(10):
            rows = band_rows(cs.maturity_years, low)
            keep = np.setdiff1d(np.arange(cs.m), rows)
            assert_same_curve(cs.A[keep], cs.target[keep], cs.L)


def test_full_rank_design_admits_lambda_zero():
    rng = np.random.default_rng(11)
    A = rng.normal(size=(30, 8))
    L = np.diag([0.0, 1, 2, 3, 4, 5, 6, 0.0])
    z = rng.normal(size=30)
    assert np.isfinite(loocv_curve_fast(A, z, L)[0])
    assert_same_curve(A, z, L)


def test_singular_unpenalised_fit_is_skipped():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(20, 6))
    A[:, 5] = A[:, 4]  # rank 5 of 6: the unpenalised fit does not exist
    L = np.diag([0, 1, 2, 3, 4, 0.0])
    z = rng.normal(size=20)
    fast = loocv_curve_fast(A, z, L)
    assert_array_equal(np.isnan(fast), np.isnan(loocv_curve(A, z, L)))
    assert np.isnan(fast[0])
    assert np.isfinite(fast[1:]).all()


@pytest.mark.parametrize("lam", [1e-4, 1.0, 1e2, 1e4, 1e6, 1e8])
def test_accuracy_against_exact_rational_solution(lam):
    rng = np.random.default_rng(3)
    A = rng.uniform(0, 5, size=(16, 6))
    A[np.arange(16), rng.integers(0, 6, 16)] += 100.0
    L = np.diag([0.0, 1, 2, 3, 4, 0.0])
    L[2, 3] = L[3, 2] = 0.5
    z = rng.uniform(90, 110, 16)
    reference = exact_loocv(A, z, L, lam)
    assert loocv_curve_fast(A, z, L, np.array([lam]))[0] == pytest.approx(reference, rel=1e-11, abs=1e-13)
    assert loocv_curve(A, z, L, np.array([lam]))[0] == pytest.approx(reference, rel=1e-11, abs=1e-13)

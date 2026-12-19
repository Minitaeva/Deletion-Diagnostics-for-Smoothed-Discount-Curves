"""Machine checks of the identities behind Theorems T1-T7, on random problems and real data.
"""
import numpy as np
import pytest
from numpy.linalg import eigh, eigvalsh, inv, solve
from numpy.testing import assert_allclose

from curvedowndate.deletion import (
    band_rows, block_gram, diagnose, refit, retuned_shift, shift_decomposition,
)
from curvedowndate.estimators import loocv_lambda, normal_matrix
from curvedowndate.grid import DEFAULT_GRID
from curvedowndate.legacy import QUOTES, load_snapshot

from conftest import scenario

SEEDS = range(6)


def set_up(s):
    z = s.A @ s.d_star + s.eps
    return z, diagnose(s.A, z, s.L, s.lam, s.rows, s.q)


@pytest.mark.parametrize("seed", SEEDS)
def test_exact_shift_identity_and_woodbury(seed):
    s = scenario(seed)
    _, d = set_up(s)
    assert_allclose(d.shift, -solve(d.H_minus, d.U.T @ d.r_B), rtol=1e-11, atol=1e-14)
    assert_allclose(d.shift, -solve(d.H, d.U.T @ solve(d.M, d.r_B)), rtol=1e-11, atol=1e-14)
    Hinv, Hminv = inv(d.H), inv(d.H_minus)
    downdate = Hinv @ d.U.T @ solve(d.M, d.U @ Hinv)
    assert_allclose(Hminv - Hinv, downdate, rtol=1e-10, atol=1e-13)
    assert eigvalsh(Hminv - Hinv).min() > -1e-12


@pytest.mark.parametrize("seed", SEEDS)
def test_information_factor_bounds_and_attainment(seed):
    s = scenario(seed)
    z, d = set_up(s)
    assert 0 < d.eta < 1
    assert 1 - 1e-12 <= d.F <= d.uniform_bound * (1 + 1e-12)
    # attained at q* = H^{1/2} v_max, v_max the top eigenvector of S = H^{-1/2} U' U H^{-1/2}
    w, V = eigh(d.H)
    Hh, Hmh = (V * np.sqrt(w)) @ V.T, (V / np.sqrt(w)) @ V.T
    _, W = eigh(Hmh @ d.U.T @ d.U @ Hmh)
    dstar = diagnose(s.A, z, s.L, s.lam, s.rows, Hh @ W[:, -1], base=(d.H, d.d_hat))
    assert dstar.F == pytest.approx(dstar.uniform_bound, rel=1e-10)


@pytest.mark.parametrize("seed", SEEDS)
def test_three_factor_shift_identity(seed):
    # The multiplier is sqrt(F^2 - 1), not F.
    s = scenario(seed)
    _, d = set_up(s)
    rhs = -np.sqrt(d.F ** 2 - 1) * np.sqrt(d.v) * np.sqrt(d.budget) * d.cos
    assert -1 - 1e-12 <= d.cos <= 1 + 1e-12
    assert d.shift_q == pytest.approx(rhs, rel=1e-10, abs=1e-14)
    assert abs(d.shift_q) <= d.certificate * (1 + 1e-12)
    wrong = -d.F * np.sqrt(d.v) * np.sqrt(d.budget) * d.cos
    if abs(d.cos) > 1e-6 and d.F > 1.01:
        assert abs(d.shift_q - wrong) > 1e-3 * abs(d.shift_q)


@pytest.mark.parametrize("seed", SEEDS)
def test_single_row_deletion_attains_certificate(seed):
    s = scenario(seed)
    z = s.A @ s.d_star + s.eps
    row = s.rows[:1]
    d = diagnose(s.A, z, s.L, s.lam, row, s.q)
    assert abs(abs(d.cos) - 1) < 1e-10
    assert abs(d.shift_q) == pytest.approx(d.certificate, rel=1e-10)
    a = s.A[s.rows[0]]
    h = float(a @ inv(d.H) @ a)
    expected = np.sqrt(d.v * (d.F ** 2 - 1)) * abs(d.r_B[0]) / np.sqrt(1 - h)
    assert abs(d.shift_q) == pytest.approx(expected, rel=1e-10)
    leverage = float(a @ inv(d.H) @ s.q) ** 2 / ((1 - h) * d.v)
    assert d.F ** 2 - 1 == pytest.approx(leverage, rel=1e-10)


@pytest.mark.parametrize("seed", SEEDS)
def test_block_leave_out_residuals(seed):
    s = scenario(seed)
    _, d = set_up(s)
    assert_allclose(d.z_B - d.U @ d.d_minus, solve(d.M, d.r_B), rtol=1e-11, atol=1e-14)


@pytest.mark.parametrize("seed", SEEDS)
def test_bias_part_of_shift(seed):
    # The expected shift carries a minus sign.
    s = scenario(seed)
    z0 = s.A @ s.d_star
    d0 = diagnose(s.A, z0, s.L, s.lam, s.rows, s.q)
    sd = shift_decomposition(s.A, s.L, d0, d_star=s.d_star)
    assert_allclose(d0.r_B, sd.r_bias, rtol=1e-7, atol=1e-12)
    assert_allclose(d0.r_B, s.lam * s.A[s.rows] @ inv(d0.H) @ s.L @ s.d_star, rtol=1e-7, atol=1e-12)
    assert_allclose(d0.shift, sd.predicted, atol=1e-14)
    right = -s.lam * (inv(d0.H_minus) - inv(d0.H)) @ s.L @ s.d_star
    assert_allclose(sd.predicted, right, rtol=1e-10, atol=1e-15)
    wrong = s.lam * (inv(d0.H_minus) - inv(d0.H)) @ s.L @ s.d_star
    assert np.linalg.norm(sd.predicted - wrong) > 1e-3 * np.linalg.norm(sd.predicted)


@pytest.mark.parametrize("seed", SEEDS)
def test_noise_part_of_shift(seed):
    s = scenario(seed)
    z0 = s.A @ s.d_star
    d0 = diagnose(s.A, z0, s.L, s.lam, s.rows, s.q)
    d1 = diagnose(s.A, z0 + s.eps, s.L, s.lam, s.rows, s.q)
    sd = shift_decomposition(s.A, s.L, d1, d_star=s.d_star)
    assert_allclose(d1.r_B, sd.r_bias + sd.W_B @ s.eps, rtol=1e-7, atol=1e-12)
    assert_allclose(d1.shift, sd.predicted + sd.noise_op @ s.eps, rtol=1e-10, atol=1e-14)
    assert_allclose(d1.shift - d0.shift, sd.noise_op @ s.eps, atol=1e-14)


@pytest.mark.parametrize("seed", SEEDS)
def test_noise_operator_is_dominated_by_M(seed):
    # E[r_B' M^{-1} r_B] <= sigma^2 b holds for the noise part only; the bias part adds its own
    # term.
    s = scenario(seed)
    _, d = set_up(s)
    sd = shift_decomposition(s.A, s.L, d, d_star=s.d_star)
    WW = sd.W_B @ sd.W_B.T
    assert_allclose(
        WW, d.M - s.lam * d.U @ inv(d.H) @ s.L @ inv(d.H) @ d.U.T, rtol=1e-10, atol=1e-13
    )
    assert eigvalsh(d.M - WW).min() > -1e-12
    assert np.trace(solve(d.M, WW)) <= d.b + 1e-12
    # Var(q' shift) <= sigma^2 q' (H_-^{-1} - H^{-1}) q: the very quantity F is built from
    C = sd.noise_cov_operator
    assert eigvalsh(inv(d.H_minus) - inv(d.H) - C).min() > -1e-12


@pytest.mark.parametrize("seed", SEEDS)
def test_plugin_predictor_uses_only_residuals(seed):
    s = scenario(seed)
    z, d = set_up(s)
    e = z - s.A @ d.d_hat
    # price-sized entries of A put the rounding floor of both sides near 1e-11
    assert_allclose(s.lam * s.L @ d.d_hat, s.A.T @ e, rtol=1e-8, atol=1e-9)
    plug = shift_decomposition(s.A, s.L, d)
    assert_allclose(plug.predicted, -(inv(d.H_minus) - inv(d.H)) @ s.A.T @ e, rtol=1e-10, atol=1e-15)


@pytest.mark.parametrize("seed", range(4))
def test_retuning_identity(seed):
    s = scenario(seed)
    z = s.A @ s.d_star + s.eps
    _, dm_old = refit(s.A, z, s.lam, s.L, s.rows)
    for factor in (0.37, 2.7):
        r = retuned_shift(s.A, z, s.L, s.lam, s.lam * factor, s.rows)
        assert_allclose(r.total, r.deletion_effect + r.retuning_effect, rtol=1e-9, atol=1e-12)
        _, dm_new = refit(s.A, z, s.lam * factor, s.L, s.rows)
        assert_allclose(r.retuning_effect, dm_new - dm_old, rtol=1e-8, atol=1e-11)


@pytest.mark.parametrize("seed", range(3))
def test_eta_is_non_increasing_in_lambda(seed):
    s = scenario(seed)
    etas = [block_gram(normal_matrix(s.A, lam, s.L), s.A[s.rows])[1]
            for lam in np.logspace(-3, 5, 121)]
    assert np.all(np.diff(etas) <= 1e-10)
    assert etas[-1] < etas[0]


@pytest.mark.parametrize("seed", range(3))
def test_weighted_problem_by_substitution(seed):
    s = scenario(seed)
    z = s.A @ s.d_star + s.eps
    sw = np.sqrt(s.rng.uniform(0.2, 5.0, size=s.A.shape[0]))
    dw = diagnose(sw[:, None] * s.A, sw * z, s.L, s.lam, s.rows, s.q)
    assert_allclose(dw.shift, -solve(dw.H_minus, dw.U.T @ dw.r_B), rtol=1e-11, atol=1e-14)
    assert_allclose(dw.z_B - dw.U @ dw.d_minus, solve(dw.M, dw.r_B), rtol=1e-11, atol=1e-14)
    assert abs(dw.shift_q) <= dw.certificate * (1 + 1e-12)


def test_yield_shift_bound_on_snapshot():
    snap = load_snapshot()
    for day in QUOTES:
        cs = snap[day]
        lam, _ = loocv_lambda(cs.A, cs.target, cs.L)
        for low in range(10):
            rows = band_rows(cs.maturity_years, low)
            if not len(rows):
                continue
            t = low + 0.5
            d = diagnose(cs.A, cs.target, cs.L, lam, rows, DEFAULT_GRID.node(t))
            dy = (np.log(d.d_hat[2 * low]) - np.log(d.d_minus[2 * low])) / t
            bound = abs(d.shift_q) / (t * min(d.d_hat[2 * low], d.d_minus[2 * low]))
            assert abs(dy) <= bound * (1 + 1e-12), (day, low)

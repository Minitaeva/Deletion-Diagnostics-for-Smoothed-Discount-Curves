"""Nelson-Siegel curve on the knots: the family is recovered without noise, the fit is a
minimum of the price error, and the stage B engine keeps the estimators comparable."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from curvedowndate import simulation as sim
from curvedowndate.parametric import NS_TAU, NS_TAU_GRID, fit_ns, nss_zero_rate, ns_discount


def design(truth="nss_normal"):
    setup = sim.CellSetup(truth)
    return setup.A, setup.grid.knots


def price_error(A, z, knots, beta, tau):
    return float(np.sum((z - A @ ns_discount(knots, beta, tau)) ** 2))


def test_nelson_siegel_zero_rate_ends():
    beta = (3.0, -1.5, 2.0)
    assert nss_zero_rate(0.0, beta) == pytest.approx(beta[0] + beta[1])  # the slope loading is 1 at 0
    assert nss_zero_rate(1e6, beta) == pytest.approx(beta[0], abs=1e-4)
    assert nss_zero_rate(np.inf, beta) == pytest.approx(beta[0])
    assert_allclose(nss_zero_rate([0.5, 2.0, 7.0], (2.5, 0.0, 0.0)), 2.5)
    # the pricing of the simulation and the fit read the same function
    for name in sim.NS_BETAS:
        assert_allclose(sim.zero_rate_curve(name, [0.5, 2.0, 7.0]), nss_zero_rate([0.5, 2.0, 7.0], sim.NS_BETAS[name]))


@pytest.mark.parametrize("name", sorted(sim.NS_BETAS))
def test_fit_recovers_a_curve_of_the_family_without_noise(name):
    A, knots = design()
    beta = np.array(sim.NS_BETAS[name])
    d_star = ns_discount(knots, beta, NS_TAU)
    z = A @ d_star
    d_fixed, beta_fixed, tau_fixed = fit_ns(A, z, knots, tau=NS_TAU)
    assert tau_fixed == NS_TAU
    assert_allclose(d_fixed, d_star, rtol=1e-9, atol=1e-13)
    assert_allclose(beta_fixed, beta, rtol=1e-6, atol=1e-10)
    d_free, beta_free, tau_free = fit_ns(A, z, knots)
    assert_allclose(d_free, d_star, rtol=1e-9, atol=1e-13)  # tau and the curvature trade off
    assert_allclose(beta_free, beta, atol=1e-6)
    assert tau_free == pytest.approx(NS_TAU, rel=1e-3)


def test_free_fit_is_a_minimum_of_the_price_error():
    A, knots = design()
    rng = np.random.default_rng(3)
    z = A @ ns_discount(knots, sim.NS_BETAS["nss_inverted"], NS_TAU) + rng.normal(0.0, 0.05, len(A))
    d, beta, tau = fit_ns(A, z, knots)
    best = price_error(A, z, knots, beta, tau)
    assert best == pytest.approx(float(np.sum((z - A @ d) ** 2)), rel=1e-12)
    # no candidate of the grid does better after its own linear fit
    on_grid = [price_error(A, z, knots, fit_ns(A, z, knots, tau=c)[1], c) for c in NS_TAU_GRID]
    assert best <= min(on_grid) * (1 + 1e-9)
    # the parameters and the decay parameter are at a local minimum
    directions = rng.normal(size=(60, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    for step in (1e-3, 1e-2, 1e-1):
        assert min(price_error(A, z, knots, beta + step * u, tau) for u in directions) >= best - 1e-14
    for factor in (np.exp(-1e-3), np.exp(1e-3), 0.9, 1.1):
        tau_try = tau * factor
        assert price_error(A, z, knots, fit_ns(A, z, knots, tau=tau_try)[1], tau_try) >= best - 1e-14


def test_stage_b_replicate_keeps_the_estimators_comparable():
    setup = sim.CellSetup("hump")
    first = sim.run_estimator_replicate(setup, "gauss05", np.random.default_rng(0))
    again = sim.run_estimator_replicate(setup, "gauss05", np.random.default_rng(0))
    counts = np.array([len(sim.band_rows(setup.taus, low)) for low in sim.BANDS])
    filled = counts > 0
    assert filled.any()
    tau, shift, retuned, error, error_retuned = (sim.STAGE_B_COLUMNS.index(c) for c in
                                                 ("tau", "shift_bp_fixed", "shift_bp", "lbo_rmse_fixed", "lbo_rmse"))
    for name in sim.ESTIMATORS:
        out = first[name]
        assert out.shape == (len(sim.BANDS), len(sim.STAGE_B_COLUMNS))
        assert np.array_equal(out, again[name], equal_nan=True)
        assert np.array_equal(np.isnan(out[:, 0]), ~filled)  # a band without bonds stays empty
        assert np.isnan(out[~filled]).all()
        assert (out[filled, 0] == counts[filled]).all()
        values = out[filled, 1:]
        if name == "tikhonov":
            assert np.isfinite(np.delete(values, tau - 1, axis=1)).all()
            assert np.isnan(values[:, tau - 1]).all()
            assert (values[:, shift - 1] != values[:, retuned - 1]).any()
        else:
            assert np.isfinite(values).all()
            assert (values[:, shift - 1] == values[:, retuned - 1]).all()
            assert (values[:, error - 1] == values[:, error_retuned - 1]).all()
    assert (first["ns_fixed"][filled, tau] == NS_TAU).all()
    assert (first["ns_free"][filled, tau] > 0).all()


def test_stage_b_tikhonov_reproduces_stage_a_on_the_same_data():
    # the comparison with the Nelson-Siegel curves must start from the stage A estimate
    setup = sim.CellSetup("nss_flat")
    stage_a, _ = sim.run_replicate(setup, "hetero", "full", "loocv", np.random.default_rng(7))
    stage_b = sim.run_estimator_replicate(setup, "hetero", np.random.default_rng(7))["tikhonov"]
    stage_a = stage_a[~np.isnan(stage_a[:, sim.COLUMNS.index("n_b")])]
    stage_b = stage_b[~np.isnan(stage_b[:, 0])]
    for name_a, name_b in (("n_b", "n_b"), ("shift_bp_node", "shift_bp_fixed"), ("lbo_rmse", "lbo_rmse_fixed")):
        assert_allclose(stage_a[:, sim.COLUMNS.index(name_a)], stage_b[:, sim.STAGE_B_COLUMNS.index(name_b)],
                        rtol=1e-9, atol=1e-12)

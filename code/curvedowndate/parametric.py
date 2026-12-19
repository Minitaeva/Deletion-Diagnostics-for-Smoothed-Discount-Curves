"""Nelson-Siegel curve fitted on the knots of the pricing grid.

Both estimators of the comparison are priced through the same design matrix: the curve
supplies the discount factors at the knots and the linear interpolation between the knots
prices the bonds.  The comparison therefore isolates the restriction of the curve (a
roughness penalty against a three-parameter family) from the pricing operator.
"""
import numpy as np
from scipy.optimize import minimize_scalar

NS_TAU = 2.0
#: candidates of the decay parameter when it is estimated (0.32 to 50 years)
NS_TAU_GRID = np.logspace(-0.5, np.log10(50.0), 45)


def nss_zero_rate(t, beta, tau=NS_TAU):
    """Nelson-Siegel zero rate in percent; beta = (level, slope, curvature)."""
    x = np.asarray(t, float) / tau
    b1 = np.where(x > 0, -np.expm1(-x) / np.where(x > 0, x, 1.0), 1.0)
    return beta[0] + beta[1] * b1 + beta[2] * (b1 - np.exp(-x))


def ns_discount(knots, beta, tau):
    """Discount factors of the Nelson-Siegel curve at the knots."""
    return np.exp(-nss_zero_rate(knots, beta, tau) * np.asarray(knots, float) / 100.0)


def _gauss_newton(A, z, knots, tau, beta):
    """(d, beta, sse): the curve at the knots minimising ||z - A d|| for a fixed tau, by
    Gauss-Newton steps with backtracking from `beta`."""
    knots = np.asarray(knots, float)
    time = knots / 100.0
    x = knots / tau
    e = np.exp(-x)
    b1 = np.where(x > 0, -np.expm1(-x) / np.where(x > 0, x, 1.0), 1.0)
    factors = np.c_[np.ones_like(x), b1, b1 - e]
    beta = np.asarray(beta, float)
    d = np.exp(-(factors @ beta) * time)
    sse = float(np.sum((z - A @ d) ** 2))
    for _ in range(40):
        jacobian = -(A * (d * time)[None, :]) @ factors
        step, *_ = np.linalg.lstsq(jacobian, z - A @ d, rcond=None)
        scale, accepted = 1.0, False
        while scale > 1e-6:
            trial = beta + scale * step
            d_trial = np.exp(-(factors @ trial) * time)
            sse_trial = float(np.sum((z - A @ d_trial) ** 2))
            if np.isfinite(sse_trial) and sse_trial < sse:
                accepted = True
                break
            scale *= 0.5
        if not accepted or sse - sse_trial <= 1e-13 * sse:
            break
        beta, d, sse = trial, d_trial, sse_trial
    return d, beta, sse


def fit_ns(A, z, knots, tau=None, start=(3.0, 0.0, 0.0)):
    """(d, beta, tau): the Nelson-Siegel estimate on the knots; `tau` is estimated when None."""
    start = np.asarray(start, float)
    if tau is not None:
        d, beta, _ = _gauss_newton(A, z, knots, tau, start)
        return d, beta, float(tau)
    grid = NS_TAU_GRID
    errors = np.array([_gauss_newton(A, z, knots, candidate, start)[2] for candidate in grid])
    best = int(np.argmin(errors))
    lo = np.log(grid[max(best - 1, 0)])
    hi = np.log(grid[min(best + 1, len(grid) - 1)])

    def profile(log_tau):
        return _gauss_newton(A, z, knots, float(np.exp(log_tau)), start)[2]

    result = minimize_scalar(profile, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    tau_hat = float(np.exp(result.x)) if result.fun < errors[best] else float(grid[best])
    d, beta, _ = _gauss_newton(A, z, knots, tau_hat, start)
    return d, beta, tau_hat

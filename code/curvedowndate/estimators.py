"""Tikhonov estimate and LOOCV choice of the smoothing parameter."""
import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve

#: Candidate smoothing parameters. Zero is kept so that an unpenalised fit stays admissible
#: whenever the design has full column rank; it is skipped otherwise (see MAX_COND).
LAMBDA_GRID = np.r_[0.0, np.logspace(-4, 9, 90)]
MAX_COND = 1e13
MIN_LOO_DENOM = 1e-5


def normal_matrix(A, lam, L):
    return A.T @ A + lam * L


def solve_spd(H, B):
    """Solve H X = B for symmetric positive definite H (Cholesky)."""
    c, low = cho_factor(H, lower=True, check_finite=False)
    return cho_solve((c, low), B, check_finite=False)


def fit(A, target, lam, L):
    """Return (H, d_hat) of the Tikhonov estimate at a fixed smoothing parameter."""
    H = normal_matrix(A, lam, L)
    return H, solve_spd(H, A.T @ target)


def loocv_curve(A, target, L, grid=LAMBDA_GRID):
    """Leave-one-out RMSE for every admissible candidate; NaN marks a skipped candidate."""
    G = A.T @ A
    h = A.T @ target
    cv = np.full(len(grid), np.nan)
    for k, lam in enumerate(grid):
        H = G + lam * L
        if np.linalg.cond(H) > MAX_COND:
            continue
        try:
            HinvAT = solve_spd(H, A.T)
            d = solve_spd(H, h)
        except LinAlgError:
            continue
        denom = 1.0 - np.einsum('ij,ji->i', A, HinvAT)
        if np.min(denom) < MIN_LOO_DENOM:
            continue
        cv[k] = np.sqrt(np.mean(((target - A @ d) / denom) ** 2))
    return cv


def loocv_lambda(A, target, L, grid=LAMBDA_GRID):
    """Smoothing parameter minimising the leave-one-out RMSE, computed exactly through leverages."""
    cv = loocv_curve(A, target, L, grid)
    k = int(np.nanargmin(cv))
    return float(grid[k]), float(cv[k])


def zero_rates(d, grid):
    """Continuously compounded zero rates (percent) at the knots."""
    return -np.log(d) / grid.knots * 100.0

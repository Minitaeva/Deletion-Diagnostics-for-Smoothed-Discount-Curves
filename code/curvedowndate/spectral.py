"""The whole lambda grid at the price of a few eigen-decompositions.

For a reference value lam_ref > 0 write C C' = H(lam_ref) and Q diag(nu) Q' = C^{-1} L C^{-T}.
Then H(lam) = P diag(1 + (lam - lam_ref) nu) P' with P = C Q, so
H(lam)^{-1} = W diag(1 / (1 + (lam - lam_ref) nu)) W' with W = C^{-T} Q, and leverages and
fitted values for every lam follow from two matrix products.

The identity is exact, but its floating-point evaluation loses accuracy when lam is far from
lam_ref (the error in the estimate grows roughly like eps * lam / lam_ref). The grid is
therefore split into windows, each evaluated with its own reference value REFS.
"""
import numpy as np
from scipy.linalg import cho_factor, solve_triangular

from .estimators import LAMBDA_GRID, MAX_COND, MIN_LOO_DENOM

REFS = (1e-3, 1.0, 1e3, 1e6, 1e9)


def spectral_basis(A, L, lam_ref):
    """(W, nu, cond_ref): H(lam)^{-1} = W diag(1 / (1 + (lam - lam_ref) nu)) W'."""
    n = A.shape[1]
    C = np.tril(cho_factor(A.T @ A + lam_ref * L, lower=True, check_finite=False)[0])
    Cinv = solve_triangular(C, np.eye(n), lower=True, check_finite=False)
    nu, Q = np.linalg.eigh(Cinv @ L @ Cinv.T)
    W = solve_triangular(C, Q, lower=True, trans="T", check_finite=False)
    return W, np.maximum(nu, 0.0), float(np.linalg.cond(C)) ** 2


def _reference_for(lam):
    if lam <= REFS[0]:
        return REFS[0]
    return REFS[int(np.argmin(np.abs(np.log(lam) - np.log(REFS))))]


def _block(A, target, L, lam, lam_ref):
    """LOO RMSE for the candidates lam (all close to lam_ref); NaN when a candidate is skipped."""
    W, nu, cond_ref = spectral_basis(A, L, lam_ref)
    denom = 1.0 + (lam - lam_ref)[None, :] * nu[:, None]  # (knot, candidate)
    with np.errstate(divide="ignore", invalid="ignore"):
        dmin = denom.min(axis=0)
        ratio = denom.max(axis=0) / dmin
    # H(lam) is positive definite iff all denominators are; then its condition number
    # lies between ratio / cond_ref and ratio * cond_ref.
    decision = np.zeros(len(lam))
    upper = ratio * cond_ref
    pd = dmin > 0
    decision[pd & (upper <= MAX_COND)] = 1.0
    gray = pd & (upper > MAX_COND) & (ratio / cond_ref <= MAX_COND)
    for k in np.where(gray)[0]:
        decision[k] = float(np.linalg.cond(A.T @ A + lam[k] * L) <= MAX_COND)
    ok = decision > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        Dinv = np.where(ok[None, :] & (denom > 0), 1.0 / denom, 0.0)
    AW = A @ W
    lev = (AW * AW) @ Dinv  # leverages
    d_all = W @ (Dinv * (W.T @ (A.T @ target))[:, None])  # estimates
    resid = target[:, None] - A @ d_all
    loo_denom = 1.0 - lev
    usable = ok & (loo_denom.min(axis=0) >= MIN_LOO_DENOM)
    cv = np.full(len(lam), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        value = np.sqrt(np.mean((resid / loo_denom) ** 2, axis=0))
    cv[usable] = value[usable]
    return cv


def loocv_curve_fast(A, target, L, grid=LAMBDA_GRID):
    """Same result as estimators.loocv_curve: leave-one-out RMSE per candidate, NaN if skipped."""
    lam = np.atleast_1d(np.asarray(grid, float))
    cv = np.full(len(lam), np.nan)
    for lam_ref in sorted({_reference_for(v) for v in lam}):
        sel = np.array([_reference_for(v) == lam_ref for v in lam])
        cv[sel] = _block(A, target, L, lam[sel], lam_ref)
    return cv


def loocv_lambda_fast(A, target, L, grid=LAMBDA_GRID):
    cv = loocv_curve_fast(A, target, L, grid)
    if not np.isfinite(cv).any():
        raise RuntimeError("No CV lambda")
    k = int(np.nanargmin(cv))
    return float(np.asarray(grid)[k]), float(cv[k])

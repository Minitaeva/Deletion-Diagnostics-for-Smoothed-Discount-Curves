"""Shared fixture: a synthetic bond-pricing problem with a known truth."""
from types import SimpleNamespace

import numpy as np

from curvedowndate.grid import CurveGrid


def scenario(seed, m=40, n=12, b=4, noise=0.05, random_lam=True):
    """Rows of A mimic coupon streams: 1-4 consecutive coupons, principal on the last one."""
    rng = np.random.default_rng(seed)
    grid = CurveGrid(0.5, n)
    t = grid.knots
    d_star = np.exp(-0.03 * t - 0.01 * (1 - np.exp(-t)))
    A = np.zeros((m, n))
    for i in range(m):
        k = int(rng.integers(1, 5))
        s = int(rng.integers(0, n - k + 1))
        A[i, s:s + k] = rng.uniform(0, 5)
        A[i, s + k - 1] += 100.0
    tau = np.array([t[np.nonzero(row)[0][-1]] for row in A])
    lam = float(np.exp(rng.uniform(np.log(0.5), np.log(500)))) if random_lam else 7.3
    return SimpleNamespace(
        rng=rng, grid=grid, A=A, L=grid.L, d_star=d_star, tau=tau,
        eps=noise * rng.normal(size=m), rows=np.sort(rng.choice(m, size=b, replace=False)),
        lam=lam, q=rng.normal(size=n),
    )

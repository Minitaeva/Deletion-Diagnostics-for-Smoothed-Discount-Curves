from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass
class CurveGrid:
    """Knots t_j = j*step, j = 1..n, for the discount factor; D(0) = 1 is fixed, not a parameter.

    D is linearly interpolated between 0 and t_1 and between consecutive knots.
    """

    step: float = 0.5
    n: int = 21

    @cached_property
    def knots(self) -> np.ndarray:
        return self.step * np.arange(1, self.n + 1)

    @property
    def t_max(self) -> float:
        return self.step * self.n

    @cached_property
    def R(self) -> np.ndarray:
        """Second-difference operator, shape (n-2, n)."""
        return np.diff(np.eye(self.n), 2, axis=0)

    @cached_property
    def L(self) -> np.ndarray:
        """Penalty matrix R' R, shape (n, n), rank n-2."""
        R = self.R
        return R.T @ R

    def factor_loadings(self, t: float) -> tuple[float, np.ndarray]:
        """Split D(t) into `const + weights @ d`."""
        if not 0 <= t <= self.t_max:
            raise ValueError(f"outside grid {t}")
        knots = self.knots
        w = np.zeros(self.n)
        if t == 0:
            return 1.0, w
        idx = int(np.searchsorted(knots, t))
        if idx == 0:
            f = t / knots[0]
            w[0] = f
            return 1 - f, w
        if idx == self.n:
            w[-1] = 1.0
            return 0.0, w
        lo, hi = idx - 1, idx
        r = (t - knots[lo]) / (knots[hi] - knots[lo])
        w[lo], w[hi] = 1 - r, r
        return 0.0, w

    def node(self, t: float) -> np.ndarray:
        """Unit vector selecting the knot at time t (t must coincide with a knot)."""
        j = int(round(t / self.step)) - 1
        if not (0 <= j < self.n) or abs((j + 1) * self.step - t) > 1e-9:
            raise ValueError(f"{t} is not a knot")
        q = np.zeros(self.n)
        q[j] = 1.0
        return q


DEFAULT_GRID = CurveGrid(0.5, 21)

from dataclasses import dataclass
from datetime import date

import numpy as np

from .calendar import future_cashflows
from .grid import CurveGrid


@dataclass(frozen=True)
class Bond:
    isin: str
    coupon_pct: float
    maturity: date


@dataclass
class CrossSection:
    """One quote date: prices, cash-flow design and settlement date of a set of bonds.

    The pricing model is  y = b + A d + eps  with d the unknown discount factors at the knots
    and b the part contributed by the known value D(0) = 1.
    """

    bonds: list[Bond]
    settlement: date
    grid: CurveGrid
    A: np.ndarray
    b: np.ndarray
    y: np.ndarray
    maturity_years: np.ndarray

    @property
    def m(self) -> int:
        return len(self.bonds)

    @property
    def target(self) -> np.ndarray:
        return self.y - self.b

    @property
    def L(self) -> np.ndarray:
        return self.grid.L


def build_cross_section(bonds, prices, settlement: date, grid: CurveGrid) -> CrossSection:
    rows, consts, taus = [], [], []
    for bond, price in zip(bonds, prices):
        taus.append((bond.maturity - settlement).days / 365.0)
        ts, amounts = future_cashflows(bond.maturity, bond.coupon_pct, settlement, grid.t_max)
        row = np.zeros(grid.n)
        const = 0.0
        for t, amount in zip(ts, amounts):
            c, w = grid.factor_loadings(t)
            row += amount * w
            const += amount * c
        rows.append(row)
        consts.append(const)
    return CrossSection(
        list(bonds), settlement, grid, np.array(rows), np.array(consts),
        np.array(prices, float), np.array(taus),
    )

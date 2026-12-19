"""Daily cross-sections of one sovereign bond market from a table of parsed quotes.

Selection rule (the rule of the October-2026 snapshot, made precise on the archive):

* conventional nominal issues: no green issues, no inflation-linked issues;
* complete quote; remaining maturity to settlement in (0, 10.5] years;
* the published yield and the published clean price describe one and the same cash-flow
  schedule up to SCHEDULE_TOLERANCE price points.  Coupon-bearing issues are priced on the
  annual schedule from the maturity date (ICMA period fractions, ACT/ACT accrued interest;
  on German quote days before 29 July 2024 a single remaining payment is discounted at
  simple interest); a failure flags a misprinted price or a coupon field that does not
  belong to the bond.
  Discount papers are priced on ISDA ACT/ACT time, with simple ACT/365 interest inside the
  last year (the convention of the Bundesbank until August 2023);
* dirty price = clean price + accrued interest to the settlement day; a dirty price printed
  by the source is not used.

Germany.  Issues in their first coupon period carry a long first coupon: the dirty price
of the source accrues from the issue date, the yield of the source prices the regular annual
schedule from the clean price plus regular accrued interest.  The two readings value the
clean price alike up to the discounting of the first-coupon excess (below 0.02 price
points), so the regular schedule is used throughout.

The settlement day is inferred from the published yields on every quote day and compared
with the rule of the market: T+2 calendar days rolled forward to the next TARGET business
day for Germany up to 31 July 2024 and T+2 business days afterwards, T+2 business days for
the Netherlands throughout.  A day whose yields do not confirm the settlement day for at
least MIN_MATCH_SHARE of the coupon bonds inside the curve range whose dirty price accrues
on the regular schedule, at the tolerance of the source's published precision, has no
cross-section; nor has a day with fewer than MIN_BONDS selected bonds.
"""
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd

from .calendar import accrued_coupon
from .conventions import (
    GERMAN_YIELD_SWITCH, LOOSE_PRICE_TOLERANCE, PRICE_TOLERANCE, SETTLEMENT_RULES, Settlement,
    infer_settlement, schedule_mismatch, zero_coupon_mismatch,
)
from .deletion import band_rows, diagnose, retuned_shift, shift_decomposition
from .design import Bond, CrossSection, build_cross_section
from .estimators import fit, loocv_lambda, solve_spd, zero_rates
from .grid import DEFAULT_GRID, CurveGrid

RULE_SWITCH = date(2024, 8, 1)
SCHEDULE_TOLERANCE = 0.03
ACCRUED_ON_ZERO_COUPON_TOLERANCE = 0.001
ACCRUAL_TOLERANCE = 0.002
MIN_MATCH_SHARE = 0.6
MIN_BONDS = 10

#: Green loans of the Netherlands (Green DSL 2040 and Green DSL 2044; DSTA green bond pages).
DUTCH_GREEN_LOANS = frozenset({"NL0013552060", "NL0015001RG8"})


def settlement_rule(quote_day: date) -> str:
    """Name of the dating rule of a German quote day."""
    return "cal2" if quote_day < RULE_SWITCH else "bus2"


@dataclass(frozen=True)
class Market:
    """Selection and dating rules of one market and the width of its maturity bands."""
    name: str
    band_width: float
    rule: callable                                   # quote day -> name of the dating rule
    candidates: tuple[str, ...] = ("cal2", "bus2")   # rules the yields may confirm
    green_loans: frozenset[str] = frozenset()
    match_tolerance: float = PRICE_TOLERANCE         # yield-price agreement that confirms the settlement day
    min_bonds: int = MIN_BONDS                       # selected bonds a day needs for a cross-section
    yield_switch: date | None = None                 # from this quote day on, the last payment is compounded


def dutch_settlement_rule(quote_day: date) -> str:
    """Name of the dating rule of a Dutch quote day: T+2 business days throughout."""
    return "bus2"


GERMANY = Market("de", 1.0, settlement_rule, yield_switch=GERMAN_YIELD_SWITCH)
NETHERLANDS = Market("nl", 2.0, dutch_settlement_rule, ("bus2", "bus1"), DUTCH_GREEN_LOANS, LOOSE_PRICE_TOLERANCE)
MARKETS = {market.name: market for market in (GERMANY, NETHERLANDS)}


@dataclass
class DayScreen:
    """Selection result of one quote day."""
    quote_day: date
    settlement: date
    rule: str
    inferred: Settlement
    kept: pd.DataFrame
    excluded: pd.DataFrame
    min_bonds: int = MIN_BONDS

    @property
    def confirmed(self) -> bool:
        """Whether the yields confirm the settlement day for MIN_MATCH_SHARE of the coupon
        bonds inside the curve range and at least MIN_BONDS bonds are selected."""
        return (self.inferred.day == self.settlement and self.inferred.scores[self.rule] >= MIN_MATCH_SHARE
                and len(self.kept) >= self.min_bonds)

    @property
    def flags(self) -> list[str]:
        """Data-quality remarks on the day."""
        out = []
        if self.inferred.day != self.settlement:
            out.append(f"yields suggest settlement {self.inferred.day} ({self.inferred.rule}), rule gives {self.settlement}")
        elif self.inferred.scores[self.rule] < MIN_MATCH_SHARE:
            out.append(f"yields agree with the settlement day for {self.inferred.scores[self.rule]:.0%} of the coupon bonds")
        elif not self.confirmed:
            out.append(f"only {len(self.kept)} bonds inside the curve range")
        published = (self.kept["price_dirty"] - self.kept["dirty"]).dropna()
        if len(published) and float(np.median(np.abs(published))) > 0.002:
            out.append("published dirty prices carry a different accrual day")
        return out


def _to_date(value) -> date:
    """date from a date, a pandas Timestamp or an ISO string."""
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    return date.fromisoformat(value) if isinstance(value, str) else value


def dsta_quotes(fixings: pd.DataFrame) -> pd.DataFrame:
    """Quotes of the Dutch fixings in the column layout `screen_day` reads."""
    green = fixings["isin"].isin(DUTCH_GREEN_LOANS)
    return pd.DataFrame({
        "date": fixings["date"], "isin": fixings["isin"], "coupon_pct": fixings["coupon_pct"],
        "description": fixings["description"], "maturity": fixings["maturity"],
        "price_clean": fixings["price_clean"], "price_dirty": np.nan, "yield_pct": fixings["yield_pct"],
        "is_green": green, "is_inflation_linked": False, "is_twin": False, "is_conventional": ~green,
    })


def screen_day(quotes: pd.DataFrame, market: Market = GERMANY, grid: CurveGrid = DEFAULT_GRID) -> DayScreen:
    """Apply the selection rule to the quotes of one day."""
    quote_day = _to_date(quotes["date"].iloc[0])
    rule = market.rule(quote_day)
    settlement = SETTLEMENT_RULES[rule](quote_day)
    rows = [(r.isin, r.description, r.coupon_pct, _to_date(r.maturity), r.price_clean, r.price_dirty, r.yield_pct,
             r.is_conventional, r.is_green) for r in quotes.itertuples(index=False)]
    complete = [r for r in rows if not any(pd.isna(x) for x in (r[2], r[3], r[4], r[6]))]
    simple = market.yield_switch is not None and quote_day < market.yield_switch
    # Coupon bonds inside the curve range whose published dirty price accrues on the regular
    # schedule confirm the settlement day; issues in their first coupon period accrue from
    # the issue date and their yield does not price the regular schedule exactly.
    seasoned = [(m, c, p, y) for _, _, c, m, p, dirty, y, conventional, _ in complete
                if conventional and c > 0 and m > settlement and (m - settlement).days / 365.0 <= grid.t_max
                and (pd.isna(dirty) or abs(dirty - p - accrued_coupon(m, c, settlement)) <= ACCRUAL_TOLERANCE)]
    inferred = infer_settlement(quote_day, seasoned, market.candidates, market.match_tolerance, simple)
    kept, dropped = [], []
    for isin, description, coupon_pct, maturity, price_clean, price_dirty, yield_pct, conventional, green in complete:
        tau = (maturity - settlement).days / 365.0
        reason = detail = None
        if not conventional:
            reason = "green issue" if green else "inflation-linked"
        elif maturity <= settlement:
            reason, detail = "matures on or before settlement", f"{maturity}"
        elif tau > grid.t_max:
            reason, detail = "longer than the curve range", f"tau={tau:.3f}"
        else:
            if coupon_pct == 0.0:
                if pd.notna(price_dirty) and abs(price_dirty - price_clean) > ACCRUED_ON_ZERO_COUPON_TOLERANCE:
                    reason = "zero coupon printed, accrued interest charged"
                mismatch = zero_coupon_mismatch(settlement, maturity, price_clean, yield_pct)
                failure = "zero-coupon price and yield disagree"
            else:
                mismatch = schedule_mismatch(maturity, coupon_pct, settlement, price_clean, yield_pct, simple)
                failure = "no annual coupon schedule from maturity"
            if reason is None and abs(mismatch) > SCHEDULE_TOLERANCE:
                reason = failure
            if reason is not None:
                detail = f"{mismatch:+.4f}"
        if reason is None:
            kept.append({
                "isin": isin, "description": description, "coupon_pct": coupon_pct, "maturity": maturity,
                "price_clean": price_clean, "yield_pct": yield_pct, "price_dirty": price_dirty,
                "dirty": price_clean + accrued_coupon(maturity, coupon_pct, settlement), "tau": tau,
            })
        else:
            dropped.append({"isin": isin, "description": description, "coupon_pct": coupon_pct,
                            "maturity": maturity, "tau": tau, "reason": reason, "detail": detail})
    columns = ["isin", "description", "coupon_pct", "maturity", "price_clean", "yield_pct", "price_dirty", "dirty", "tau"]
    return DayScreen(quote_day, settlement, rule, inferred,
                     pd.DataFrame(kept, columns=columns).sort_values("tau").reset_index(drop=True),
                     pd.DataFrame(dropped, columns=["isin", "description", "coupon_pct", "maturity", "tau", "reason", "detail"])
                     .sort_values("tau").reset_index(drop=True), min_bonds=market.min_bonds)


def cross_section(screen: DayScreen, grid: CurveGrid = DEFAULT_GRID) -> CrossSection:
    """Pricing cross-section of a screened day (dirty price against the cash-flow design)."""
    kept = screen.kept
    bonds = [Bond(str(r.isin), float(r.coupon_pct), _to_date(r.maturity)) for r in kept.itertuples(index=False)]
    return build_cross_section(bonds, kept["dirty"].to_numpy(float), screen.settlement, grid)


def daily_cross_sections(quotes: pd.DataFrame, market: Market = GERMANY, grid: CurveGrid = DEFAULT_GRID):
    """(DayScreen, CrossSection) for every quote day with at least one selected bond."""
    for _, day in quotes.groupby("date", sort=True):
        screen = screen_day(day, market, grid)
        if len(screen.kept):
            yield screen, cross_section(screen, grid)


BAND_COLUMNS = [
    "band", "t_years", "n_removed", "lam", "F", "eta", "variance_added", "shift_D", "shift_bp",
    "max_abs_shift_bp", "certificate", "bound_ratio", "cos", "budget", "heldout_price_RMSE",
    "plug_q", "noise_sd_bound", "lam_new", "deletion_q", "retune_q", "total_q",
]


def day_diagnostics(cs: CrossSection, width: float = 1.0) -> tuple[pd.DataFrame, dict]:
    """Band deletions of one cross-section at the LOO-chosen smoothing parameter.

    Per band [low, low + width), low = 0, width, 2 width, ... up to the end of the grid: the
    shift of the discount factor and of the zero rate at the band midpoint (on the grid's
    linear interpolation when the midpoint is not a knot), the certificate
    with its factors, the plug-in bias prediction with the noise bound, and the shift after
    retuning the smoothing parameter on the reduced sample.  The day-level dictionary carries
    the smoothing parameter, the noise level sigma^2 = RSS / (m - edf) and the sizes.
    """
    A, z, L, grid = cs.A, cs.target, cs.L, cs.grid
    lam, cv = loocv_lambda(A, z, L)
    H, d_hat = fit(A, z, lam, L)
    edf = float(np.trace(solve_spd(H, A.T @ A)))
    resid = z - A @ d_hat
    sigma = float(np.sqrt(np.sum(resid ** 2) / (cs.m - edf)))
    y_full = zero_rates(d_hat, grid)
    out = []
    for low in width * np.arange(int(round(grid.t_max / width))):
        t = float(low + width / 2)
        # The discount factor at the band midpoint, on the grid's own interpolation: a unit
        # vector when the midpoint is a knot, otherwise the linear weights between knots.
        const, q_t = grid.factor_loadings(t)
        row = {name: np.nan for name in BAND_COLUMNS}
        rows = band_rows(cs.maturity_years, low, width)
        row.update(band=float(low), t_years=t, n_removed=int(len(rows)), lam=lam)
        if len(rows):
            d = diagnose(A, z, L, lam, rows, q_t, base=(H, d_hat))
            predicted = shift_decomposition(A, L, d).predicted
            y_minus = zero_rates(d.d_minus, grid)
            keep = np.setdiff1d(np.arange(cs.m), rows)
            lam_new, _ = loocv_lambda(A[keep], z[keep], L)
            retuned = retuned_shift(A, z, L, lam, lam_new, rows)
            q = d.q
            rate_full = -np.log(const + q_t @ d_hat) / t * 100.0
            rate_minus = -np.log(const + q_t @ d.d_minus) / t * 100.0
            row.update(
                F=d.F, eta=d.eta, variance_added=d.variance_added, shift_D=d.shift_q,
                shift_bp=(rate_minus - rate_full) * 100.0,
                max_abs_shift_bp=float(np.max(np.abs(y_minus - y_full)) * 100.0),
                certificate=d.certificate, cos=d.cos, budget=d.budget,
                heldout_price_RMSE=d.heldout_pricing_error, plug_q=float(q @ predicted),
                noise_sd_bound=sigma * np.sqrt(max(d.variance_added, 0.0)), lam_new=lam_new,
                deletion_q=float(q @ retuned.deletion_effect), retune_q=float(q @ retuned.retuning_effect),
                total_q=float(q @ retuned.total),
            )
            row["bound_ratio"] = d.certificate / abs(d.shift_q) if d.shift_q != 0 else np.inf
        out.append(row)
    day = {
        "lam": lam, "loocv": cv, "sigma_hat": sigma, "edf": edf, "m": cs.m,
        "rank": int(np.linalg.matrix_rank(A)), "train_rmse": float(np.sqrt(np.mean(resid ** 2))),
        "tau_min": float(cs.maturity_years.min()), "tau_max": float(cs.maturity_years.max()),
    }
    return pd.DataFrame(out, columns=BAND_COLUMNS), day

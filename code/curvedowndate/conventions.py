"""Market conventions used to screen the Bundesbank quotes.

The published yield is computed by the ICMA (Moosmüller) convention: annual compounding,
time to a cash flow measured in coupon periods, the current period counted as
    (days from settlement to the next coupon) / (days in that coupon period).
Accrued interest is ACT/ACT inside the coupon period.  Quotes settle two days after the
trade; the Bundesbank changed the dating rule inside the sample (calendar days rolled
forward, later business days), so the settlement date of a quote day is inferred from the
yields rather than assumed (`infer_settlement`).
"""
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
from dateutil.relativedelta import relativedelta
from scipy.optimize import brentq

from .calendar import ONE_YEAR, accrued_coupon, coupon_dates

#: Price tolerance for "yield and price describe the same cash-flow schedule": the clean
#: price is published to three decimals, the yield to five decimals in percent.
PRICE_TOLERANCE = 0.0015
#: Tolerance for the Dutch fixings: the yields are published to three or four decimals in
#: percent, and the discrepancy grows with duration.
LOOSE_PRICE_TOLERANCE = 0.01
#: Quote days from this one on have the last payment of a coupon bond compounded annually;
#: before, the Bundesbank discounted a single remaining payment at simple interest.
GERMAN_YIELD_SWITCH = date(2024, 7, 29)
MIN_MATCH_SHARE = 0.6


# ---- business-day calendar of TARGET -----------------------------------------------------------------

def easter_sunday(year: int) -> date:
    """Gregorian Easter (anonymous algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e, f = b // 4, b % 4, (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    j = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * j) // 451
    return date(year, (h + j - 7 * m + 114) // 31, (h + j - 7 * m + 114) % 31 + 1)


def target_holidays(year: int) -> set[date]:
    easter = easter_sunday(year)
    return {date(year, 1, 1), easter - timedelta(days=2), easter + timedelta(days=1),
            date(year, 5, 1), date(year, 12, 25), date(year, 12, 26)}


def is_business_day(day: date) -> bool:
    return day.weekday() < 5 and day not in target_holidays(day.year)


def roll_forward(day: date) -> date:
    while not is_business_day(day):
        day += timedelta(days=1)
    return day


def add_business_days(day: date, count: int) -> date:
    while count > 0:
        day += timedelta(days=1)
        if is_business_day(day):
            count -= 1
    return day


#: Candidate dating rules of a quote: name -> function quote day -> settlement day.
SETTLEMENT_RULES = {
    "cal2": lambda day: roll_forward(day + timedelta(days=2)),
    "bus2": lambda day: add_business_days(day, 2),
    "bus1": lambda day: add_business_days(day, 1),
}


# ---- price-yield relations under the annual-coupon schedule --------------------------------------------

def period_fractions(dates: list[date], settlement: date) -> np.ndarray:
    """Time to each cash flow in coupon periods (ICMA); `dates` from `coupon_dates`."""
    before, after = dates[0] - ONE_YEAR, dates[0]
    stub = (after - settlement).days / (after - before).days
    return stub + np.arange(len(dates))


def cashflows(dates: list[date], coupon_pct: float) -> np.ndarray:
    amounts = np.repeat(float(coupon_pct), len(dates))
    amounts[-1] += 100.0
    return amounts


def price_from_yield(dates: list[date], coupon_pct: float, settlement: date, yield_pct: float,
                     simple_last_period: bool = False) -> float:
    """Dirty price per 100 nominal at a yield to maturity in percent, annual compounding;
    a single remaining payment is discounted at simple interest when asked for."""
    fractions = period_fractions(dates, settlement)
    amounts = cashflows(dates, coupon_pct)
    if simple_last_period and len(dates) == 1:
        return float(amounts[0] / (1 + yield_pct / 100 * fractions[0]))
    return float(np.sum(amounts / (1 + yield_pct / 100) ** fractions))


def yield_from_price(dates: list[date], coupon_pct: float, settlement: date, dirty: float) -> float:
    """Yield to maturity in percent that reproduces a dirty price."""
    fractions = period_fractions(dates, settlement)
    amounts = cashflows(dates, coupon_pct)

    def excess(yield_pct):
        return price_from_yield(dates, coupon_pct, settlement, yield_pct) - dirty

    return float(brentq(excess, -90.0, 500.0, xtol=1e-12, rtol=1e-14))


# ---- screening of one quote day ------------------------------------------------------------------------

def schedule_mismatch(maturity: date, coupon_pct: float, settlement: date, price_clean: float,
                      yield_pct: float, simple_last_period: bool = False) -> float:
    """Price implied by the published yield under the annual-coupon schedule, minus the
    published clean price plus accrued interest to the settlement day."""
    dates = coupon_dates(maturity, settlement)
    return price_from_yield(dates, coupon_pct, settlement, yield_pct, simple_last_period) - price_clean \
        - accrued_coupon(maturity, coupon_pct, settlement)


def act_act_isda(start: date, end: date) -> float:
    """Years between two dates, each calendar year counted with its own length (ISDA ACT/ACT)."""
    def length(year):
        leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
        return 366.0 if leap else 365.0
    return sum((min(end, date(year + 1, 1, 1)) - max(start, date(year, 1, 1))).days / length(year)
               for year in range(start.year, end.year + 1))


def zero_coupon_mismatch(settlement: date, maturity: date, price: float, yield_pct: float) -> float:
    """Price implied by the published yield of a zero-coupon paper, minus the price.

    The published yields of discount papers compound annually over ISDA ACT/ACT time; inside
    the last year the Bundesbank used simple ACT/365 interest until August 2023.  The implied
    price closest to the published one is returned.
    """
    rate = yield_pct / 100
    implied = [100.0 / (1 + rate) ** act_act_isda(settlement, maturity)]
    days = (maturity - settlement).days
    if days <= 366:
        implied.append(100.0 / (1 + rate * days / 365))
    return min(implied, key=lambda value: abs(value - price)) - price


@dataclass(frozen=True)
class Settlement:
    rule: str          # name of the rule in force, or "cal2=bus2" when both give the same day
    day: date
    share: float       # share of coupon bonds whose yield and price agree under `day`
    scores: dict       # rule -> share


def infer_settlement(quote_day: date, quotes, rules=("cal2", "bus2"),
                     tolerance: float = PRICE_TOLERANCE, simple_last_period: bool = False) -> Settlement:
    """Settlement day of one quote day, inferred from the published yields.

    `quotes` are (maturity, coupon_pct, price_clean, yield_pct) of the conventional coupon
    bonds.  The rule under which the published yield and the published clean price describe
    the same annual-coupon schedule for the largest share of the bonds is the one in force;
    `tolerance` is the price tolerance, set by the precision the source publishes with.
    """
    quotes = [q for q in quotes if q[1] > 0]
    scores = {}
    for name in rules:
        settlement = SETTLEMENT_RULES[name](quote_day)
        ok = [abs(schedule_mismatch(m, c, settlement, p, y, simple_last_period)) < tolerance
              for m, c, p, y in quotes if m > settlement]
        scores[name] = float(np.mean(ok)) if ok else 0.0
    best = max(scores, key=scores.get)
    days = {name: SETTLEMENT_RULES[name](quote_day) for name in scores}
    rule = f"{rules[0]}={rules[1]}" if len(set(days.values())) == 1 and len(rules) == 2 else best
    return Settlement(rule, days[best], scores[best], scores)

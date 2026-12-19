from datetime import date

import numpy as np
from dateutil.relativedelta import relativedelta

ONE_YEAR = relativedelta(years=1)


def previous_next_coupon(maturity: date, settlement: date) -> tuple[date, date]:
    """Coupon dates bracketing the settlement date for annual coupons."""
    curr = maturity
    while curr > settlement:
        curr -= ONE_YEAR
    return curr, curr + ONE_YEAR


def accrued_coupon(maturity: date, coupon_pct: float, settlement: date) -> float:
    """Accrued interest per 100 nominal: annual coupons, ACT/ACT inside the coupon period."""
    before, after = previous_next_coupon(maturity, settlement)
    return float(coupon_pct) * (settlement - before).days / (after - before).days


def coupon_dates(maturity: date, settlement: date) -> list[date]:
    """Annual coupon dates after the settlement date, stepped back from maturity."""
    if maturity <= settlement:
        raise ValueError("bond already expired")
    dates = [maturity]
    while dates[-1] - ONE_YEAR > settlement:
        dates.append(dates[-1] - ONE_YEAR)
    return sorted(dates)


def future_cashflows(maturity: date, coupon_pct: float, settlement: date, t_max: float):
    """Times (ACT/365F, years to settlement) and amounts (per 100 nominal) of the payments
    after the settlement date."""
    dates = coupon_dates(maturity, settlement)
    ts = np.array([(d - settlement).days / 365.0 for d in dates], float)
    amounts = np.repeat(float(coupon_pct), len(ts))
    amounts[-1] += 100.0
    if np.max(ts) > t_max:
        raise ValueError("outside curve range")
    return ts, amounts

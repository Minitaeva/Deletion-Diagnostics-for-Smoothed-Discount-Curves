"""Settlement calendar and the price-yield convention used to screen the quotes."""
import datetime as dt

import numpy as np
import pytest

from curvedowndate.calendar import accrued_coupon, coupon_dates, future_cashflows
from curvedowndate.conventions import (
    PRICE_TOLERANCE, SETTLEMENT_RULES, add_business_days, easter_sunday, infer_settlement,
    is_business_day, period_fractions, price_from_yield, roll_forward, schedule_mismatch,
    target_holidays, yield_from_price,
)

D = dt.date


@pytest.mark.parametrize("year, easter", [(2021, D(2021, 4, 4)), (2023, D(2023, 4, 9)), (2024, D(2024, 3, 31)),
                                          (2025, D(2025, 4, 20)), (2026, D(2026, 4, 5)), (2038, D(2038, 4, 25))])
def test_easter_sunday(year, easter):
    assert easter_sunday(year) == easter


def test_target_calendar():
    holidays = target_holidays(2021)
    assert D(2021, 4, 2) in holidays and D(2021, 4, 5) in holidays and D(2021, 5, 1) in holidays
    assert D(2021, 12, 31) not in holidays          # no longer a TARGET closing day
    assert not is_business_day(D(2021, 4, 2)) and not is_business_day(D(2021, 3, 6))
    assert is_business_day(D(2021, 12, 31))
    assert roll_forward(D(2021, 4, 2)) == D(2021, 4, 6)
    assert add_business_days(D(2021, 3, 31), 2) == D(2021, 4, 6)
    assert add_business_days(D(2026, 10, 9), 2) == D(2026, 10, 13)


def test_two_dating_rules():
    assert SETTLEMENT_RULES["cal2"](D(2021, 3, 5)) == D(2021, 3, 8)      # Friday -> Monday
    assert SETTLEMENT_RULES["bus2"](D(2021, 3, 5)) == D(2021, 3, 9)      # Friday -> Tuesday
    assert SETTLEMENT_RULES["cal2"](D(2021, 3, 31)) == D(2021, 4, 6)     # Good Friday, Easter Monday
    assert SETTLEMENT_RULES["bus2"](D(2021, 3, 31)) == D(2021, 4, 6)
    assert SETTLEMENT_RULES["cal2"](D(2026, 10, 9)) == D(2026, 10, 12)   # Friday -> Monday ...
    assert SETTLEMENT_RULES["bus2"](D(2026, 10, 9)) == D(2026, 10, 13)   # ... versus Tuesday
    assert SETTLEMENT_RULES["cal2"](D(2026, 10, 8)) == SETTLEMENT_RULES["bus2"](D(2026, 10, 8))


def test_price_yield_round_trip():
    maturity, coupon, settlement = D(2032, 8, 15), 1.7, D(2026, 10, 21)
    dates = coupon_dates(maturity, settlement)
    assert dates[0] == D(2027, 8, 15) and dates[-1] == maturity and len(dates) == 6
    fractions = period_fractions(dates, settlement)
    assert fractions[0] == pytest.approx((D(2027, 8, 15) - settlement).days / 365)
    assert np.diff(fractions) == pytest.approx(np.ones(len(dates) - 1))
    for y in (0.5, 3.2, 7.0):
        price = price_from_yield(dates, coupon, settlement, y)
        assert yield_from_price(dates, coupon, settlement, price) == pytest.approx(y, abs=1e-9)
    # zero coupon with one payment left: P = 100 (1 + y)^(-d/365)
    one = coupon_dates(D(2027, 2, 15), settlement)
    assert price_from_yield(one, 0.0, settlement, 2.66341) == pytest.approx(
        100 / (1 + 0.0266341) ** ((D(2027, 2, 15) - settlement).days / 365))
    assert yield_from_price(one, 0.25, settlement, 99.40886301369864) == pytest.approx(2.663410, abs=1e-5)


def test_model_cashflows_share_the_convention_schedule():
    maturity, settlement = D(2028, 7, 4), D(2026, 10, 21)
    ts, amounts = future_cashflows(maturity, 4.75, settlement, 10.5)
    assert ts == pytest.approx([(d - settlement).days / 365 for d in coupon_dates(maturity, settlement)])
    assert amounts.tolist() == [4.75, 104.75]


def _quotes(settlement, count=6):
    """Consistent (maturity, coupon, clean price, yield) tuples for annual bonds."""
    out = []
    for i in range(count):
        maturity = D(2030 + i, 6 + i % 3, 15)
        dates = coupon_dates(maturity, settlement)
        price = price_from_yield(dates, 2.0 + 0.1 * i, settlement, 3.0 + 0.05 * i)
        clean = price - accrued_coupon(maturity, 2.0 + 0.1 * i, settlement)
        out.append((maturity, 2.0 + 0.1 * i, clean, 3.0 + 0.05 * i))
    return out


def test_schedule_mismatch_vanishes_for_a_consistent_quote():
    settlement = D(2026, 10, 21)
    maturity, coupon, clean, y = _quotes(settlement)[0]
    assert abs(schedule_mismatch(maturity, coupon, settlement, clean, y)) < 1e-9
    other = D(2026, 10, 22)            # a day later the same yield implies another clean price
    assert abs(schedule_mismatch(maturity, coupon, other, clean, y)) > PRICE_TOLERANCE


@pytest.mark.parametrize("day", [D(2021, 3, 5), D(2026, 10, 2), D(2026, 10, 8)])
def test_infer_settlement_picks_the_rule_that_made_the_quotes(day):
    for rule in ("cal2", "bus2"):
        settlement = SETTLEMENT_RULES[rule](day)
        found = infer_settlement(day, _quotes(settlement))
        assert found.day == settlement
        assert found.share == 1.0 and found.scores[rule] == 1.0


def test_infer_settlement_reports_when_both_rules_coincide():
    day = D(2026, 10, 5)                       # Monday: both rules give Wednesday
    found = infer_settlement(day, _quotes(D(2026, 10, 7)))
    assert found.rule == "cal2=bus2" and found.day == D(2026, 10, 7)

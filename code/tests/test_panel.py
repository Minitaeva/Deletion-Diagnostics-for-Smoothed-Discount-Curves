"""Selection rule, settlement dating and band diagnostics of the daily panel."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from curvedowndate.calendar import accrued_coupon
from dataclasses import replace

from curvedowndate.conventions import (
    GERMAN_YIELD_SWITCH, LOOSE_PRICE_TOLERANCE, PRICE_TOLERANCE, SETTLEMENT_RULES, coupon_dates, price_from_yield,
    schedule_mismatch,
)
from curvedowndate.panel import (
    GERMANY, NETHERLANDS, SCHEDULE_TOLERANCE, Market, cross_section, day_diagnostics, screen_day, settlement_rule,
)

D = dt.date
DAY = D(2026, 10, 19)
FEW_BONDS = Market("de", 1.0, settlement_rule, min_bonds=1, yield_switch=GERMAN_YIELD_SWITCH)   # few bonds


def quote(maturity, coupon, yield_pct, settlement, isin, published_accrued=None, description="DBR",
          is_green=False, is_inflation_linked=False):
    """A consistent quote: clean price and yield describe the annual-coupon schedule.  The
    published dirty price carries `published_accrued` instead of the regular accrued interest."""
    dirty = price_from_yield(coupon_dates(maturity, settlement), coupon, settlement, yield_pct)
    clean = dirty - accrued_coupon(maturity, coupon, settlement)
    regular = accrued_coupon(maturity, coupon, settlement)
    return {
        "date": DAY, "isin": isin, "coupon_pct": coupon, "description": description,
        "maturity": maturity, "price_clean": clean,
        "price_dirty": clean + (regular if published_accrued is None else published_accrued),
        "yield_pct": yield_pct, "is_green": is_green, "is_inflation_linked": is_inflation_linked,
        "is_twin": False, "is_conventional": not (is_green or is_inflation_linked),
        "layout": "new", "volume_bn_eur": 1.0, "residual_ym": "",
    }


def settlement_of(day):
    return SETTLEMENT_RULES[settlement_rule(day)](day)


def test_settlement_rule_switches_in_august_2024():
    assert settlement_rule(D(2024, 7, 31)) == "cal2" and settlement_rule(D(2024, 8, 1)) == "bus2"
    assert settlement_of(D(2021, 3, 5)) == D(2021, 3, 8)          # Friday under the calendar rule
    assert settlement_of(D(2026, 10, 9)) == D(2026, 10, 13)       # Friday under the business-day rule


def test_selection_rule_keeps_regular_and_drops_irregular_quotes():
    s = settlement_of(DAY)
    rows = [
        quote(D(2032, 8, 15), 1.7, 3.24, s, "DE0001102606", description="DBR 1.7 08/15/32"),
        quote(D(2027, 2, 15), 0.0, 2.66, s, "DE0001102523", description="DBR 0 11/15/27"),          # discount paper
        quote(D(2033, 11, 15), 3.3, 3.32, s, "DE000BU27022", description="DBR 3.3 11/15/33",
              published_accrued=3.3 * 12 / 365),                                                   # first coupon period
        quote(D(2030, 4, 15), 0.5, 0.78, s, "DE0001030559", description="DBRI 0.5 I/L",
              is_inflation_linked=True, published_accrued=33.0),
        quote(D(2027, 10, 15), 1.3, 2.96, s, "DE0001030740", description="OBL 1.3 10/15/27 G", is_green=True),
        {**quote(D(2027, 10, 20), 2.0, 2.5, s, "DE000BU22072", description="BKO 2"), "maturity": D(2026, 10, 20)},  # matures at settlement
        quote(D(2038, 5, 15), 1.0, 3.55, s, "DE0001102598", description="DBR 1 05/15/38"),           # beyond 10.5 years
        quote(D(2027, 6, 14), 0.0, 3.6, s, "DE0001104883", description="BSA 22", published_accrued=0.1),
        {**quote(D(2029, 2, 15), 0.25, 3.07, s, "DE0001102465", description="DBR 0.25 02/15/29"), "yield_pct": 3.57},
    ]
    screen = screen_day(pd.DataFrame(rows), FEW_BONDS)
    assert screen.settlement == s and screen.inferred.day == s
    assert all("yields suggest" not in flag for flag in screen.flags)
    assert list(screen.kept["isin"]) == ["DE0001102523", "DE0001102606", "DE000BU27022"]
    reasons = screen.excluded.set_index("isin")["reason"]
    assert list(reasons.index) == ["DE000BU22072", "DE0001104883", "DE0001030740", "DE0001102465",
                                   "DE0001030559", "DE0001102598"]
    assert reasons.tolist() == ["matures on or before settlement", "zero coupon printed, accrued interest charged",
                                "green issue", "no annual coupon schedule from maturity", "inflation-linked",
                                "longer than the curve range"]
    # the price used is clean + regular accrued interest, not the published dirty price
    bond = screen.kept.set_index("isin").loc["DE000BU27022"]
    assert bond["price_dirty"] == pytest.approx(bond["price_clean"] + 3.3 * 12 / 365)
    assert bond["dirty"] - bond["price_dirty"] == pytest.approx(3.3 * (340 - 12) / 365, abs=2e-3)
    assert bond["dirty"] == pytest.approx(price_from_yield(coupon_dates(D(2033, 11, 15), s), 3.3, s, 3.32), abs=1e-9)


def test_yield_inconsistent_with_the_price_is_dropped():
    s = settlement_of(DAY)
    rows = [quote(D(2032, 8, 15), 1.7, 3.24, s, "DE0001102606"), quote(D(2030, 2, 15), 0.25, 3.07, s, "DE0001102465")]
    rows[1]["yield_pct"] += 0.5                        # half a percentage point: not a rounding difference
    screen = screen_day(pd.DataFrame(rows), FEW_BONDS)
    assert list(screen.kept["isin"]) == ["DE0001102606"]
    assert screen.excluded["reason"].iloc[0] == "no annual coupon schedule from maturity"
    assert float(screen.excluded["detail"].iloc[0].lstrip("-+")) > SCHEDULE_TOLERANCE


def test_day_diagnostics_satisfy_the_certificate_identity():
    s = settlement_of(DAY)
    # one or two issues in every one-year band up to ten years, one inside the grid but beyond
    # the bands (10.2 years) and one beyond the curve range
    maturities = [D(2027, 2, 15), D(2028, 4, 13), D(2029, 2, 15), D(2030, 8, 15), D(2031, 4, 16), D(2032, 8, 15),
                  D(2033, 6, 15), D(2034, 4, 15), D(2035, 2, 15), D(2036, 2, 15), D(2037, 1, 4), D(2039, 7, 4)]
    coupons = [0.25, 2.2, 0.25, 0.0, 2.5, 1.7, 3.3, 2.6, 2.9, 2.9, 4.0, 4.25]
    yields = [2.66, 3.06, 3.07, 3.10, 3.20, 3.24, 3.32, 3.35, 3.44, 3.44, 3.44, 3.57]
    rows = [quote(m, c, y, s, f"DE000100{i:04d}") for i, (m, c, y) in enumerate(zip(maturities, coupons, yields))]
    screen = screen_day(pd.DataFrame(rows), FEW_BONDS)
    assert len(screen.kept) == len(rows) - 1            # the 2039 issue lies beyond the curve range
    bands, day = day_diagnostics(cross_section(screen))
    assert len(bands) == 10 and list(bands["band"]) == list(range(10))
    assert day["m"] == len(rows) - 1 and day["lam"] > 0 and 0 < day["edf"] < day["m"]
    assert bands["F"].notna().all()
    assert bands["n_removed"].sum() == day["m"] - 1     # the 10.2-year issue is in no one-year band
    b = {name: bands[name].to_numpy() for name in bands.columns}
    assert (b["certificate"] + 1e-12 >= np.abs(b["shift_D"])).all()
    np.testing.assert_allclose(b["certificate"] ** 2, b["variance_added"] * b["budget"], rtol=1e-8)
    np.testing.assert_allclose(b["deletion_q"], b["shift_D"], atol=1e-12)
    np.testing.assert_allclose(b["total_q"], b["deletion_q"] + b["retune_q"], atol=1e-12)
    assert (b["bound_ratio"] >= 1 - 1e-9).all()   # attained up to rounding
    assert (np.abs(b["shift_bp"]) <= b["max_abs_shift_bp"] + 1e-9).all()
    assert b["F"][0] == b["F"].max() and b["shift_bp"][0] > 5     # the short end moves most


def test_a_single_remaining_payment_is_simple_interest_before_the_german_switch():
    day = D(2024, 6, 3)
    s = settlement_of(day)
    maturity, coupon, yield_pct = D(2025, 1, 4), 6.25, 3.44
    dirty = price_from_yield(coupon_dates(maturity, s), coupon, s, yield_pct, simple_last_period=True)
    clean = dirty - accrued_coupon(maturity, coupon, s)
    assert abs(schedule_mismatch(maturity, coupon, s, clean, yield_pct)) > 0.005
    assert abs(schedule_mismatch(maturity, coupon, s, clean, yield_pct, simple_last_period=True)) < 1e-9
    rows = [{"date": day, "isin": "DE0001134922", "description": "Bund 94", "coupon_pct": coupon, "maturity": maturity,
             "price_clean": clean, "price_dirty": dirty, "yield_pct": yield_pct, "is_conventional": True},
            {**quote(D(2032, 8, 15), 1.7, 3.24, s, "DE0001102606"), "date": day}]
    screen = screen_day(pd.DataFrame(rows), FEW_BONDS)
    assert screen.inferred.scores[settlement_rule(day)] == 1.0 and screen.inferred.day == s


def test_a_day_needs_the_minimum_number_of_bonds():
    s = settlement_of(DAY)
    rows = [quote(D(2032, 8, 15), 1.7, 3.24, s, "DE0001102606"), quote(D(2029, 2, 15), 0.25, 3.07, s, "DE0001102465")]
    screen = screen_day(pd.DataFrame(rows))
    assert len(screen.kept) == 2 and not screen.confirmed
    assert screen.flags == ["only 2 bonds inside the curve range"]
    assert screen_day(pd.DataFrame(rows), FEW_BONDS).confirmed


def test_dutch_fixings_are_confirmed_at_the_precision_they_are_published_with():
    day = D(2026, 10, 15)
    s = SETTLEMENT_RULES["bus2"](day)
    rows = [{**quote(D(2032, 7, 15), 0.5, 2.18, s, "NL0015000RP1"), "date": day},
            {**quote(D(2029, 7, 15), 0.0, 2.7, s, "NL0013332430"), "date": day}]
    # a published yield a seventh of a basis point off moves the price by about 0.005
    rows[0]["yield_pct"] += 0.0007
    market = replace(NETHERLANDS, min_bonds=2)
    screen = screen_day(pd.DataFrame(rows), market)
    assert screen.confirmed and screen.inferred.scores["bus2"] == 1.0
    assert market.match_tolerance == LOOSE_PRICE_TOLERANCE and GERMANY.match_tolerance == PRICE_TOLERANCE

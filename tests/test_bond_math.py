"""Day counts, schedules and scalar bond math: exact parity with closed forms."""

from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prism.bond import Bond
from prism.daycount import DayCount, year_fraction
from prism.schedule import add_months, coupon_schedule


# ------------------------------------------------------------------ day counts
@pytest.mark.parametrize(
    "d1,d2,dc,expected",
    [
        (date(2024, 1, 1), date(2024, 7, 1), DayCount.ACT_365F, 182 / 365),
        (date(2024, 1, 1), date(2024, 7, 1), DayCount.ACT_360, 182 / 360),
        (date(2024, 1, 31), date(2024, 2, 29), DayCount.THIRTY_360, 29 / 360),  # D1 31->30; D2 stays 29
        (date(2024, 1, 30), date(2024, 3, 31), DayCount.THIRTY_360, 60 / 360),  # D1=30 so D2 31->30
        (date(2024, 1, 15), date(2024, 3, 31), DayCount.THIRTY_360, 76 / 360),  # D1<30 so D2 stays 31
        (date(2024, 1, 15), date(2024, 3, 31), DayCount.THIRTY_E_360, 75 / 360),
        (date(2023, 12, 1), date(2024, 2, 1), DayCount.ACT_ACT_ISDA, 31 / 365 + 31 / 366),
        (
            date(2020, 3, 1),
            date(2025, 3, 1),
            DayCount.ACT_ACT_ISDA,
            (date(2021, 1, 1) - date(2020, 3, 1)).days / 366 + 4 + (date(2025, 3, 1) - date(2025, 1, 1)).days / 365,
        ),
    ],
)
def test_day_count_known_values(d1, d2, dc, expected):
    assert year_fraction(dc, d1, d2) == pytest.approx(expected, abs=1e-15)


def test_icma_regular_period_is_one_over_freq():
    yf = year_fraction(
        DayCount.ACT_ACT_ICMA, date(2024, 1, 15), date(2024, 7, 15), date(2024, 1, 15), date(2024, 7, 15), 2
    )
    assert yf == pytest.approx(0.5, abs=1e-15)


def test_icma_requires_reference():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, date(2024, 1, 1), date(2024, 2, 1))


@given(
    st.dates(date(2000, 1, 1), date(2060, 1, 1)),
    st.dates(date(2000, 1, 1), date(2060, 1, 1)),
    st.sampled_from([d for d in DayCount if d is not DayCount.ACT_ACT_ICMA]),
)
def test_day_count_antisymmetric(a, b, dc):
    assert year_fraction(dc, a, b) == pytest.approx(-year_fraction(dc, b, a), abs=1e-15)


@given(st.dates(date(2000, 1, 1), date(2060, 1, 1)), st.integers(1, 400), st.integers(1, 400))
def test_act_act_isda_additive(a, k1, k2):
    b, c = a + timedelta(days=k1), a + timedelta(days=k1 + k2)
    dc = DayCount.ACT_ACT_ISDA
    assert year_fraction(dc, a, c) == pytest.approx(year_fraction(dc, a, b) + year_fraction(dc, b, c), abs=1e-12)


# ------------------------------------------------------------------- schedules
def test_schedule_regular_annual():
    s = coupon_schedule(date(2020, 6, 15), date(2025, 6, 15), 1)
    assert s == tuple(date(y, 6, 15) for y in range(2020, 2026))


def test_schedule_front_stub_and_eom():
    s = coupon_schedule(date(2024, 1, 10), date(2026, 2, 28), 2)  # Feb-28-2026 is month end -> EOM rule
    assert s[0] == date(2024, 1, 10) and s[1] == date(2024, 2, 29) and s[-1] == date(2026, 2, 28)
    assert all(x.day == {2: 29 if x.year == 2024 else 28, 8: 31}[x.month] for x in s[1:])


def test_schedule_short_stub_merged():
    s = coupon_schedule(date(2024, 6, 12), date(2027, 6, 15), 1)  # 3-day stub -> long first coupon
    assert s[1] == date(2025, 6, 15)


def test_schedule_validation():
    with pytest.raises(ValueError):
        coupon_schedule(date(2024, 1, 1), date(2023, 1, 1), 1)
    with pytest.raises(ValueError):
        coupon_schedule(date(2020, 1, 1), date(2023, 1, 1), 3)


def test_add_months_clamps():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)
    assert add_months(date(2024, 4, 30), 1, eom=True) == date(2024, 5, 31)


# ---------------------------------------------------------------- bond pricing
def closed_form_dirty(c, y, f, n, face=100.0):
    """Price on a coupon date: annuity + principal (exact closed form)."""
    r = y / f
    return face * (c / f) * (1 - (1 + r) ** -n) / r + face * (1 + r) ** -n


@pytest.mark.parametrize("freq", [1, 2, 4])
@pytest.mark.parametrize("dc", [DayCount.ACT_365F, DayCount.THIRTY_360, DayCount.ACT_ACT_ICMA, DayCount.ACT_ACT_ISDA])
def test_exact_parity_with_closed_form_on_coupon_date(freq, dc):
    b = Bond("X", "I", date(2020, 3, 15), date(2030, 3, 15), 0.0725, freq, dc)
    settle = date(2022, 3, 15)
    n = 8 * freq
    for y in (0.0, 0.03, 0.0725, 0.11):
        p = b.dirty_from_yield(y, settle)
        ref = 100 * (1 + 0.0725 * 8) if y == 0 else closed_form_dirty(0.0725, y, freq, n)
        assert p == pytest.approx(ref, rel=1e-13)
    assert b.accrued(settle) == 0.0
    assert b.clean_from_yield(0.0725, settle) == pytest.approx(100.0, abs=1e-10)  # par at coupon = yield


def test_textbook_semiannual_example():
    # 10y 5% semi-annual at 4% yield: 108.1757... (closed form)
    b = Bond("X", "I", date(2020, 1, 1), date(2030, 1, 1), 0.05, 2, DayCount.THIRTY_360)
    assert b.dirty_from_yield(0.04, date(2020, 1, 1)) == pytest.approx(108.17572, abs=1e-5)


def test_zero_coupon():
    b = Bond("Z", "I", date(2024, 1, 1), date(2029, 1, 1), 0.0, 0)
    settle = date(2024, 1, 1)
    t = (date(2029, 1, 1) - settle).days / 365
    assert b.dirty_from_yield(0.07, settle) == pytest.approx(100 / 1.07**t, rel=1e-14)
    assert b.accrued(date(2026, 5, 5)) == 0.0
    assert b.yield_from_clean(b.clean_from_yield(0.07, settle), settle) == pytest.approx(0.07, abs=1e-12)


def test_settlement_edge_cases():
    b = Bond("X", "I", date(2024, 1, 15), date(2027, 1, 15), 0.08, 1)
    with pytest.raises(ValueError):
        b.accrued(date(2024, 1, 1))  # before issue
    with pytest.raises(ValueError):
        b.dirty_from_yield(0.08, date(2027, 1, 15))  # on maturity
    assert b.cashflows(date(2027, 1, 15)) == []
    # settlement on coupon date: that coupon is NOT received
    assert b.cashflows(date(2025, 1, 15))[0][0] == date(2026, 1, 15)
    with pytest.raises(ValueError):
        Bond("X", "I", date(2024, 1, 15), date(2027, 1, 15), -0.01, 1)
    with pytest.raises(ValueError):
        Bond("X", "I", date(2024, 1, 15), date(2027, 1, 15), 0.08, 1, rating="ZZZ")


bond_strategy = st.builds(
    lambda iss, yrs, cpn, freq, dc: Bond(
        "H", "I", iss, add_months(iss, 12 * yrs + (3 if freq == 0 else 0)), cpn, freq, dc
    ),
    st.dates(date(2015, 1, 1), date(2030, 1, 1)),
    st.integers(1, 30),
    st.floats(0.0, 0.18),
    st.sampled_from([0, 1, 2, 4, 12]),
    st.sampled_from(list(DayCount)),
)


@settings(max_examples=300, deadline=None)
@given(bond_strategy, st.floats(0.0, 1.0), st.floats(-0.02, 0.4))
def test_yield_price_roundtrip_and_monotonicity(b, frac, y):
    """Invariant: YTM(price(y)) == y, and price strictly decreasing in yield."""
    span = (b.maturity - b.issue_date).days
    settle = b.issue_date + timedelta(days=int(frac * (span - 1)))
    p = b.clean_from_yield(y, settle)
    assert p > 0
    assert b.yield_from_clean(p, settle) == pytest.approx(y, abs=1e-9)
    assert b.dirty_from_yield(y + 1e-4, settle) < b.dirty_from_yield(y, settle)


@settings(max_examples=300, deadline=None)
@given(bond_strategy, st.floats(0.0, 1.0))
def test_accrued_bounds_and_clean_continuity(b, frac):
    """Invariant: 0 <= AI < period coupon; AI resets to 0 on coupon dates."""
    span = (b.maturity - b.issue_date).days
    settle = b.issue_date + timedelta(days=int(frac * (span - 1)))
    ai = b.accrued(settle)
    if b.freq == 0:
        assert ai == 0.0
        return
    i = b._period_of(settle)
    assert 0.0 <= ai < b.coupon_amounts[i] + 1e-12
    assert b.accrued(b.schedule[i]) == 0.0 or b.schedule[i] == b.issue_date


def test_duration_convexity_sane():
    b = Bond("X", "I", date(2024, 1, 1), date(2034, 1, 1), 0.08, 2, DayCount.THIRTY_360)
    md = b.modified_duration(0.08, date(2024, 1, 1))
    assert 6.5 < md < 7.0  # 10y 8% par bond
    assert b.convexity(0.08, date(2024, 1, 1)) > 0
    assert np.isfinite(md)

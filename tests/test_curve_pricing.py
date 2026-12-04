"""NSS curve and vectorised pricing: parity with scalar reference and inverses."""

from datetime import date

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prism.bond import Bond
from prism.curve import NSSCurve, fit_betas, fit_nss
from prism.daycount import DayCount
from prism.pricing import BondBook, clean_from_spread, dirty_from_spread, spread_dv01, spread_from_clean
from prism.schedule import add_months

CURVE = NSSCurve(0.07, -0.006, -0.005, 0.003, 1.8, 6.0)


def _book(n=200, seed=1):
    rng = np.random.default_rng(seed)
    bonds = []
    for i in range(n):
        iss = date(2022, int(rng.integers(1, 13)), int(rng.integers(1, 29)))
        bonds.append(
            Bond(
                f"B{i}",
                "I",
                iss,
                add_months(iss, 12 * int(rng.integers(3, 16))),
                float(rng.uniform(0.05, 0.12)),
                int(rng.choice([1, 2, 4])),
                list(DayCount)[int(rng.integers(0, 6))],
            )
        )
    return BondBook(bonds)


def test_nss_short_end_limit_and_df():
    assert CURVE.zero(np.array([0.0]))[0] == pytest.approx(CURVE.b0 + CURVE.b1, abs=1e-9)
    assert CURVE.df(np.array([0.0]))[0] == 1.0
    t = np.linspace(0.01, 40, 200)
    assert np.all(np.diff(CURVE.df(t)) < 0)


def test_vectorised_matches_scalar_reference():
    """Exact numerical parity: padded-array pricer vs per-cashflow scalar loop."""
    book = _book()
    settle = date(2024, 6, 17)
    idx = np.arange(len(book.bonds))
    fb = book.flows(idx, settle)
    s = np.linspace(10, 900, len(idx))
    vec = dirty_from_spread(CURVE, fb, s)
    for i, b in enumerate(book.bonds):
        ref = sum(
            a * np.exp(-(CURVE.zero(np.array([(d - settle).days / 365]))[0] + s[i] * 1e-4) * (d - settle).days / 365)
            for d, a in b.cashflows(settle)
        )
        assert vec[i] == pytest.approx(ref, rel=1e-13)
        assert fb.accrued[i] == pytest.approx(b.accrued(settle), abs=1e-14)


@settings(max_examples=50, deadline=None)
@given(st.floats(-200, 3000))
def test_spread_roundtrip(s0):
    book = _book(80)
    fb = book.flows(np.arange(80), date(2024, 9, 2))
    s = np.full(80, s0)
    px = clean_from_spread(CURVE, fb, s)
    assert np.max(np.abs(spread_from_clean(CURVE, fb, px) - s)) < 1e-6


def test_dv01_matches_finite_difference_and_monotone():
    book = _book(50)
    fb = book.flows(np.arange(50), date(2024, 9, 2))
    s = np.full(50, 150.0)
    fd = dirty_from_spread(CURVE, fb, s - 0.5) - dirty_from_spread(CURVE, fb, s + 0.5)
    assert np.allclose(spread_dv01(CURVE, fb, s), fd, rtol=1e-6)
    assert np.all(spread_dv01(CURVE, fb, s) > 0)


def test_book_rejects_invalid_settlement():
    book = _book(5)
    with pytest.raises(ValueError):
        book.flows(np.arange(5), date(2050, 1, 1))
    with pytest.raises(ValueError):
        book.flows(np.arange(5), date(2000, 1, 1))


def test_curve_fit_recovers_truth():
    gov = [
        Bond(f"G{k}", "GOI", date(2023, 1, 1), add_months(date(2024, 1, 1), int(12 * t)), 0.07, 2, DayCount.THIRTY_360)
        for k, t in enumerate((1.5, 2, 3, 5, 7, 10, 14, 20, 30))
    ]
    gb = BondBook(gov)
    fb = gb.flows(np.arange(len(gov)), date(2024, 1, 1))
    dirty = dirty_from_spread(CURVE, fb, np.zeros(len(gov)))
    fit = fit_nss(fb.T, fb.CF, dirty)
    t = np.linspace(1, 25, 50)
    assert np.max(np.abs(fit.zero(t) - CURVE.zero(t))) < 2e-5
    shifted = NSSCurve(0.072, -0.006, -0.004, 0.003, 1.8, 6.0)
    fast = fit_betas(fb.T, fb.CF, dirty_from_spread(shifted, fb, np.zeros(len(gov))), CURVE)
    assert np.max(np.abs(fast.zero(t) - shifted.zero(t))) < 1e-9

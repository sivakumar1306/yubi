"""Fixed-rate bond term sheet + scalar (reference) bond math.

This module is the *reference implementation*: readable, scalar, exact. The
vectorised engine in :mod:`prism.pricing` is tested for numerical parity
against it.

Conventions
-----------
* Prices are per 100 face. ``clean = dirty - accrued``.
* Accrued interest accrues linearly *within* each coupon period under the
  bond's day count: ``AI = C_k * yf(start, settle) / yf(start, end)``. This
  guarantees ``0 <= AI < C_k`` and continuity, and equals the ICMA rule for
  ACT/ACT-ICMA.
* Street-convention yield: ``dirty = sum CF_k / (1 + y/f)^(w + k)``, with the
  fractional first period ``w = yf(settle, next) / yf(prev, next)``. Zero
  coupon bonds use annual compounding on ACT/365F time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from functools import cached_property, lru_cache
from itertools import pairwise

from scipy.optimize import brentq

from .daycount import DayCount, year_fraction
from .schedule import add_months, coupon_schedule, is_month_end

RATINGS = ("AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-")
RATING_GRADE = {r: i for i, r in enumerate(RATINGS)}


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issuer_id: str
    issue_date: date
    maturity: date
    coupon: float  # annual coupon rate, decimal (0.0825 == 8.25%)
    freq: int  # coupons per year; 0 == zero coupon
    day_count: DayCount = DayCount.ACT_365F
    face: float = 100.0
    sector: str = "Manufacturing"
    rating: str = "AA"
    secured: bool = False
    issue_size_cr: float = 500.0
    eom: bool | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.coupon < 0:
            raise ValueError("coupon must be non-negative")
        if self.rating not in RATING_GRADE:
            raise ValueError(f"unknown rating {self.rating}")
        if self.face <= 0:
            raise ValueError("face must be positive")
        coupon_schedule(self.issue_date, self.maturity, self.freq)  # validates

    # ------------------------------------------------------------------ schedule
    @cached_property
    def schedule(self) -> tuple[date, ...]:
        return coupon_schedule(self.issue_date, self.maturity, self.freq, self.eom)

    @property
    def grade(self) -> int:
        return RATING_GRADE[self.rating]

    def _ref_period(self, start: date, end: date) -> tuple[date, date]:
        """Notional regular period ending at ``end`` (ICMA reference period)."""
        step = 12 // self.freq
        eom = self.eom if self.eom is not None else is_month_end(self.maturity)
        return add_months(end, -step, eom), end

    def _yf(self, a: date, b: date, start: date, end: date) -> float:
        if self.day_count is DayCount.ACT_ACT_ICMA:
            rs, re = self._ref_period(start, end)
            return year_fraction(self.day_count, a, b, rs, re, self.freq)
        return year_fraction(self.day_count, a, b)

    @cached_property
    def coupon_amounts(self) -> tuple[float, ...]:
        """Coupon cash amount for each accrual period ``(sched[i], sched[i+1])``."""
        s = self.schedule
        if self.freq == 0:
            return (0.0,)
        out = []
        for start, end in pairwise(s):
            rs, _ = self._ref_period(start, end)
            if rs == start:  # regular period
                out.append(self.face * self.coupon / self.freq)
            else:  # irregular (stub)
                out.append(self.face * self.coupon * self._yf(start, end, start, end))
        return tuple(out)

    def cashflows(self, settle: date) -> list[tuple[date, float]]:
        """Remaining cash flows strictly after ``settle`` (coupon + principal)."""
        if settle >= self.maturity:
            return []
        s = self.schedule
        flows: list[tuple[date, float]] = []
        for end, amt in zip(s[1:], self.coupon_amounts, strict=True):
            if end > settle:
                flows.append((end, amt))
        d, a = flows[-1]
        flows[-1] = (d, a + self.face)
        return flows

    def _period_of(self, settle: date) -> int:
        """Index i such that sched[i] <= settle < sched[i+1]."""
        s = self.schedule
        if settle < s[0]:
            raise ValueError(f"settlement {settle} before issue {s[0]}")
        if settle >= s[-1]:
            raise ValueError(f"settlement {settle} on/after maturity {s[-1]}")
        lo, hi = 0, len(s) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if s[mid] <= settle:
                lo = mid
            else:
                hi = mid
        return lo

    def accrued(self, settle: date) -> float:
        return _accrued_cached(self, settle)

    # --------------------------------------------------------------- yield math
    def _yield_times(self, settle: date) -> tuple[list[float], list[float]]:
        """Return (exponents in periods, amounts) for street-convention yield."""
        flows = self.cashflows(settle)
        if not flows:
            raise ValueError("bond has matured")
        if self.freq == 0:
            t = year_fraction(DayCount.ACT_365F, settle, self.maturity)
            return [t], [flows[0][1]]
        i = self._period_of(settle)
        start, end = self.schedule[i], self.schedule[i + 1]
        w = self._yf(settle, end, start, end) / self._yf(start, end, start, end)
        return [w + k for k in range(len(flows))], [a for _, a in flows]

    def dirty_from_yield(self, y: float, settle: date) -> float:
        ex, amts = self._yield_times(settle)
        f = self.freq if self.freq else 1
        base = 1.0 + y / f
        if base <= 0:
            raise ValueError("yield below -frequency is undefined")
        return sum(a / base**e for e, a in zip(ex, amts, strict=True))

    def clean_from_yield(self, y: float, settle: date) -> float:
        return self.dirty_from_yield(y, settle) - self.accrued(settle)

    def yield_from_clean(self, clean: float, settle: date) -> float:
        """Solve street-convention YTM with safeguarded Newton, Brent fallback."""
        if clean <= 0:
            raise ValueError("price must be positive")
        target = clean + self.accrued(settle)
        ex, amts = self._yield_times(settle)
        f = self.freq if self.freq else 1
        y = self.coupon if self.coupon > 0 else 0.05
        for _ in range(50):
            base = 1.0 + y / f
            if base <= 0:
                break
            p = sum(a / base**e for e, a in zip(ex, amts, strict=True))
            dp = sum(-e * a / (f * base ** (e + 1)) for e, a in zip(ex, amts, strict=True))
            step = (p - target) / dp
            y_new = y - step
            if abs(step) < 1e-14:
                return y_new
            if not (-0.99 * f < y_new < 10.0):
                break
            y = y_new
        g = lambda yy: self.dirty_from_yield(yy, settle) - target  # noqa: E731
        return brentq(g, -0.5 * f, 10.0, xtol=1e-15, maxiter=200)

    def modified_duration(self, y: float, settle: date) -> float:
        h = 1e-6
        p0 = self.dirty_from_yield(y, settle)
        return -(self.dirty_from_yield(y + h, settle) - self.dirty_from_yield(y - h, settle)) / (2 * h * p0)

    def convexity(self, y: float, settle: date) -> float:
        h = 1e-4
        p0 = self.dirty_from_yield(y, settle)
        return (self.dirty_from_yield(y + h, settle) - 2 * p0 + self.dirty_from_yield(y - h, settle)) / (h * h * p0)

    def years_to_maturity(self, d: date) -> float:
        return max((self.maturity - d).days / 365.0, 0.0)


@lru_cache(maxsize=500_000)
def _accrued_cached(bond: Bond, settle: date) -> float:
    if bond.freq == 0 or settle == bond.issue_date:
        return 0.0
    i = bond._period_of(settle)
    s = bond.schedule
    start, end = s[i], s[i + 1]
    frac = bond._yf(start, settle, start, end) / bond._yf(start, end, start, end)
    return bond.coupon_amounts[i] * frac

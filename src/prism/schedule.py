"""Coupon schedule generation (unadjusted accrual dates).

Schedules are generated *backwards* from maturity, which is the market convention:
any irregular period ends up as a front stub. A front stub shorter than
``MIN_STUB_DAYS`` is merged into the following period (long first coupon).
"""

from __future__ import annotations

import calendar
from datetime import date, timedelta

VALID_FREQS = (0, 1, 2, 4, 12)
MIN_STUB_DAYS = 7


def is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, n: int, eom: bool = False) -> date:
    """Shift ``d`` by ``n`` months, clamping the day; with ``eom`` snap to month end."""
    y, m = divmod(d.month - 1 + n, 12)
    y += d.year
    m += 1
    last = calendar.monthrange(y, m)[1]
    return date(y, m, last if eom else min(d.day, last))


def coupon_schedule(issue: date, maturity: date, freq: int, eom: bool | None = None) -> tuple[date, ...]:
    """Return accrual boundaries ``(issue, c1, c2, ..., maturity)``.

    ``freq == 0`` denotes a zero-coupon bond: the schedule is ``(issue, maturity)``.
    """
    if freq not in VALID_FREQS:
        raise ValueError(f"frequency must be one of {VALID_FREQS}, got {freq}")
    if maturity <= issue:
        raise ValueError("maturity must be after issue date")
    if freq == 0:
        return (issue, maturity)
    step = 12 // freq
    if eom is None:
        eom = is_month_end(maturity)
    dates = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -step * k, eom)
        if d <= issue:
            break
        dates.append(d)
        k += 1
    dates.append(issue)
    dates.reverse()
    if len(dates) > 2 and (dates[1] - dates[0]) < timedelta(days=MIN_STUB_DAYS):
        del dates[1]
    return tuple(dates)

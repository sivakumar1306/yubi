"""Day-count conventions.

All functions are pure and deterministic. Every convention returns a signed year
fraction: ``year_fraction(dc, a, b) == -year_fraction(dc, b, a)``.

Conventions implemented
-----------------------
* ACT/365F  - actual days / 365 (fixed). Common for INR money-market & discounting.
* ACT/360   - actual days / 360.
* 30/360    - ISDA 2006 s4.16(f) "Bond Basis".
* 30E/360   - ISDA 2006 s4.16(g) "Eurobond Basis".
* ACT/ACT-ISDA - days in leap years / 366 + days in non-leap years / 365
                 (the SEBI convention for Indian corporate bond interest).
* ACT/ACT-ICMA - days / (frequency * days in reference period). Needs a reference
                 coupon period.
"""

from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCount(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"


def _days_30_360(d1: date, d2: date) -> int:
    dd1, dd2 = d1.day, d2.day
    if dd1 == 31:
        dd1 = 30
    if dd2 == 31 and dd1 == 30:
        dd2 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _days_30e_360(d1: date, d2: date) -> int:
    dd1, dd2 = min(d1.day, 30), min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _act_act_isda(d1: date, d2: date) -> float:
    if d1.year == d2.year:
        return (d2 - d1).days / (366.0 if calendar.isleap(d1.year) else 365.0)
    yf = (date(d1.year + 1, 1, 1) - d1).days / (366.0 if calendar.isleap(d1.year) else 365.0)
    yf += d2.year - d1.year - 1
    yf += (d2 - date(d2.year, 1, 1)).days / (366.0 if calendar.isleap(d2.year) else 365.0)
    return yf


def day_count_days(dc: DayCount, d1: date, d2: date) -> int:
    """Day count numerator (signed) under the convention."""
    if dc in (DayCount.THIRTY_360,):
        return _days_30_360(d1, d2) if d2 >= d1 else -_days_30_360(d2, d1)
    if dc is DayCount.THIRTY_E_360:
        return _days_30e_360(d1, d2) if d2 >= d1 else -_days_30e_360(d2, d1)
    return (d2 - d1).days


def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int | None = None,
) -> float:
    """Signed year fraction between ``d1`` and ``d2``."""
    dc = DayCount(dc)
    if d2 < d1:
        return -year_fraction(dc, d2, d1, ref_start, ref_end, freq)
    if d1 == d2:
        return 0.0
    if dc is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if dc is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if dc is DayCount.THIRTY_360:
        return _days_30_360(d1, d2) / 360.0
    if dc is DayCount.THIRTY_E_360:
        return _days_30e_360(d1, d2) / 360.0
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not freq:
            raise ValueError("ACT/ACT-ICMA requires ref_start, ref_end and freq")
        ref_days = (ref_end - ref_start).days
        if ref_days <= 0:
            raise ValueError("ICMA reference period must be positive")
        return (d2 - d1).days / (freq * ref_days)
    raise ValueError(f"unsupported day count {dc}")  # pragma: no cover

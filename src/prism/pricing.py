"""Vectorised curve + z-spread pricing over a book of bonds.

``BondBook`` pre-materialises every bond's full cash-flow ladder once into
padded NumPy arrays (dates as proleptic ordinals). Pricing any (bond, settle)
batch is then pure array arithmetic with no Python loop over cash flows.

Z-spread convention: continuously compounded, added to the NSS zero rate,
``DF_spread(t) = exp(-(z(t) + s) * t)``, with ``s`` quoted in basis points.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .bond import Bond
from .curve import NSSCurve

BP = 1e-4


@dataclass
class FlowBatch:
    T: np.ndarray  # (n, m) years from settlement, 0 where padded
    CF: np.ndarray  # (n, m) cash amounts, 0 where padded / already paid
    accrued: np.ndarray  # (n,)


class BondBook:
    def __init__(self, bonds: list[Bond]):
        self.bonds = list(bonds)
        self.index = {b.bond_id: i for i, b in enumerate(self.bonds)}
        m = max(len(b.schedule) - 1 for b in self.bonds) if self.bonds else 1
        n = len(self.bonds)
        self.dates = np.full((n, m), np.iinfo(np.int64).min, dtype=np.int64)
        self.amts = np.zeros((n, m))
        for i, b in enumerate(self.bonds):
            ends = b.schedule[1:]
            amts = list(b.coupon_amounts)
            amts[-1] += b.face
            self.dates[i, : len(ends)] = [d.toordinal() for d in ends]
            self.amts[i, : len(ends)] = amts
        self.maturity_ord = np.array([b.maturity.toordinal() for b in self.bonds], dtype=np.int64)
        self.issue_ord = np.array([b.issue_date.toordinal() for b in self.bonds], dtype=np.int64)

    def flows(self, idx: np.ndarray, settle: date | np.ndarray) -> FlowBatch:
        """Cash flows for bonds ``idx`` at ``settle`` (scalar date or per-row ordinals)."""
        idx = np.asarray(idx, dtype=np.int64)
        if isinstance(settle, date):
            s_ord = np.full(idx.shape, settle.toordinal(), dtype=np.int64)
            settles = [settle] * len(idx)
        else:
            s_ord = np.asarray(settle, dtype=np.int64)
            settles = [date.fromordinal(int(o)) for o in s_ord]
        if np.any(s_ord >= self.maturity_ord[idx]):
            raise ValueError("settlement on/after maturity in batch")
        if np.any(s_ord < self.issue_ord[idx]):
            raise ValueError("settlement before issue in batch")
        D = self.dates[idx]
        live = D > s_ord[:, None]
        T = np.where(live, (D - s_ord[:, None]) / 365.0, 0.0)
        CF = np.where(live, self.amts[idx], 0.0)
        ai = np.array([self.bonds[i].accrued(s) for i, s in zip(idx, settles, strict=True)])
        return FlowBatch(T, CF, ai)


def dirty_from_spread(curve: NSSCurve, fb: FlowBatch, s_bps: np.ndarray) -> np.ndarray:
    s = np.asarray(s_bps, float)[:, None] * BP
    return (fb.CF * np.exp(-(curve.zero(fb.T) + s) * fb.T)).sum(1)


def clean_from_spread(curve: NSSCurve, fb: FlowBatch, s_bps: np.ndarray) -> np.ndarray:
    return dirty_from_spread(curve, fb, s_bps) - fb.accrued


def spread_dv01(curve: NSSCurve, fb: FlowBatch, s_bps: np.ndarray) -> np.ndarray:
    """Price change (per 100) for a 1bp move in z-spread (positive number)."""
    s = np.asarray(s_bps, float)[:, None] * BP
    return (fb.CF * fb.T * np.exp(-(curve.zero(fb.T) + s) * fb.T)).sum(1) * BP


def spread_from_clean(
    curve: NSSCurve, fb: FlowBatch, clean: np.ndarray, tol: float = 1e-10, max_iter: int = 60
) -> np.ndarray:
    """Vectorised z-spread solve (bps).

    Price is strictly decreasing and convex in spread, so Newton converges
    monotonically after at most one overshoot; we additionally clamp to
    [-5000, 50000] bps. Bonds whose price exceeds the zero-spread-limit
    (``s -> -5000``) return the clamp, flagged by callers as non-finite input.
    """
    target = np.asarray(clean, float) + fb.accrued
    z = curve.zero(fb.T)
    s = np.zeros(len(target))
    lo, hi = -0.5, 5.0
    for _ in range(max_iter):
        disc = fb.CF * np.exp(-(z + s[:, None]) * fb.T)
        p = disc.sum(1)
        dp = -(disc * fb.T).sum(1)
        step = (p - target) / np.where(dp == 0, -1e-12, dp)
        s_new = np.clip(s - step, lo, hi)
        if np.max(np.abs(s_new - s)) < tol:
            s = s_new
            break
        s = s_new
    return s / BP

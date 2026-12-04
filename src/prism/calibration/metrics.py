"""Probabilistic forecast scoring."""

from __future__ import annotations

import numpy as np
from scipy.stats import kstest, norm


def coverage(y, lo, hi) -> float:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi))) if len(y) else float("nan")


def interval_score(y, lo, hi, alpha: float) -> float:
    """Winkler / Gneiting-Raftery interval score (lower is better)."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    s = (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
    return float(np.mean(s)) if len(y) else float("nan")


def crps_gaussian(y, mu, sd) -> float:
    y, mu, sd = map(np.asarray, (y, mu, sd))
    z = (y - mu) / sd
    c = sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    return float(np.mean(c)) if len(y) else float("nan")


def pit_ks(y, mu, sd) -> tuple[np.ndarray, float]:
    """Probability-integral-transform values and KS distance to U(0,1)."""
    u = norm.cdf((np.asarray(y) - np.asarray(mu)) / np.asarray(sd))
    return u, float(kstest(u, "uniform").statistic) if len(u) else float("nan")

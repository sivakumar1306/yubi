"""Nelson-Siegel-Svensson risk-free (G-Sec) zero curve: evaluation and fitting.

Zero rates are continuously compounded, time in ACT/365F years.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

_SMALL = 1e-6


def _loadings(t: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.maximum(t, _SMALL) / lam
    ex = np.exp(-x)
    l1 = np.where(t < _SMALL, 1.0 - x / 2.0, (1.0 - ex) / x)
    return l1, l1 - ex


@dataclass(frozen=True)
class NSSCurve:
    b0: float
    b1: float
    b2: float
    b3: float
    lam1: float
    lam2: float

    @property
    def params(self) -> np.ndarray:
        return np.array([self.b0, self.b1, self.b2, self.b3, self.lam1, self.lam2])

    @classmethod
    def from_params(cls, p) -> "NSSCurve":
        return cls(*[float(v) for v in p])

    def zero(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        l1a, l2a = _loadings(t, self.lam1)
        _, l2b = _loadings(t, self.lam2)
        return self.b0 + self.b1 * l1a + self.b2 * l2a + self.b3 * l2b

    def df(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero(t) * t)


def fit_betas(T: np.ndarray, CF: np.ndarray, dirty: np.ndarray, init: NSSCurve, iters: int = 8) -> NSSCurve:
    """Fast daily refit: Gauss-Newton on the 4 level/slope/curvature betas with
    the decay parameters held at ``init`` (they are re-estimated periodically).
    Jacobian is analytic: dP/db_k = -sum CF * DF * T * L_k(T)."""
    T, CF, dirty = (np.asarray(x, float) for x in (T, CF, dirty))
    l1a, l2a = _loadings(T, init.lam1)
    _, l2b = _loadings(T, init.lam2)
    L = np.stack([np.ones_like(T), l1a, l2a, l2b], -1)  # (n, m, 4)
    dur = np.maximum((CF * T).sum(1) / np.maximum(CF.sum(1), _SMALL), 0.1)
    w = 1.0 / (dirty * dur)
    b = init.params[:4].copy()
    for _ in range(iters):
        z = L @ b
        disc = CF * np.exp(-z * T)
        r = (disc.sum(1) - dirty) * w
        J = -(disc[..., None] * T[..., None] * L).sum(1) * w[:, None]
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    return NSSCurve(b[0], b[1], b[2], b[3], init.lam1, init.lam2)


def fit_nss(
    T: np.ndarray,
    CF: np.ndarray,
    dirty: np.ndarray,
    init: NSSCurve | None = None,
) -> NSSCurve:
    """Full 6-parameter NSS fit to (padded) cash-flow matrices of benchmark bonds.

    Residuals are price errors divided by (approximate) duration, i.e. yield
    errors, so long bonds are not over-weighted.
    """
    T = np.asarray(T, float)
    CF = np.asarray(CF, float)
    dirty = np.asarray(dirty, float)
    p0 = init.params if init is not None else np.array([0.07, -0.005, -0.005, 0.0, 1.5, 6.0])
    dur = np.maximum((CF * T).sum(1) / np.maximum(CF.sum(1), _SMALL), 0.1)

    def resid(p):
        c = NSSCurve.from_params(p)
        model = (CF * c.df(T)).sum(1)
        return (model - dirty) / (dirty * dur) * 1e4  # in bps of yield

    lb = [0.0, -0.15, -0.3, -0.3, 0.1, 2.0]
    ub = [0.3, 0.15, 0.3, 0.3, 5.0, 30.0]
    p0 = np.clip(p0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)
    res = least_squares(
        resid, p0, bounds=(lb, ub), method="trf", x_scale="jac", xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=200
    )
    return NSSCurve.from_params(res.x)

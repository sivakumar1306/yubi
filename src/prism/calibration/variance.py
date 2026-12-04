"""Calibrating the *latent* fair-value variance from observable prints.

The model's posterior variance of today's fair spread cannot be checked against
the truth: fair value is never observed. But it can be checked indirectly. Two
prints of the same bond on the same day share the valuation error, and their
print noises are independent:

    e_k = y_k - m = (fair - m) + diffusion + noise_k,      k = 1, 2

    E[e_1 * e_2] = Var(fair - m) + Var(diffusion)

So the average cross-product of same-bond, same-day residuals is a model-free
estimate of the true fair-value error variance. The noise does not need to be
modelled correctly, only to be independent between tickets. Comparing it with
the model's own variance gives a scale factor

    kappa = sum_pairs (e_1 e_2 - step) / sum_pairs var_fair_model

which is applied to the published fair-value variance.

Only low-noise prints are used. A log-spread is a non-linear function of price,
so very noisy prints (short-dated, low-DV01 bonds) carry a shared Jensen bias of
order Var(noise) / 2, which would contaminate the cross-product. Every quantity
used is known at scoring time, so the calibration stays strictly causal.
"""

from __future__ import annotations

import numpy as np


class PairVarianceCalibrator:
    def __init__(
        self,
        halflife_days: float = 60.0,
        prior_pairs: float = 150.0,
        max_noise_sd: float = 0.08,
        z_clip: float = 4.0,
        bounds: tuple[float, float] = (0.5, 4.0),
    ):
        self.decay = 0.5 ** (1.0 / halflife_days)
        self.prior_pairs = prior_pairs
        self.max_noise_sd = max_noise_sd
        self.z_clip = z_clip
        self.bounds = bounds
        self.num = 0.0  # decayed sum of (e1 e2 - step) over pairs
        self.den = 0.0  # decayed sum of model fair variance over pairs
        self.pairs = 0.0  # decayed pair count
        self.n_pairs_total = 0
        self._last_day: int | None = None

    def update(
        self,
        day: int,
        bond: np.ndarray,
        e: np.ndarray,
        var_fair: np.ndarray,
        var_noise: np.ndarray,
        step: float,
        z: np.ndarray,
    ) -> None:
        """Ingest one day of scored prints: residuals ``e`` against yesterday's snapshot,
        that snapshot's *model* fair variance, its print-noise variance and one-day
        diffusion ``step``. ``z`` is the normalised score, used to trim fat-fingers."""
        if self._last_day is not None and day > self._last_day:
            f = self.decay ** (day - self._last_day)
            self.num *= f
            self.den *= f
            self.pairs *= f
        self._last_day = day
        ok = (
            np.isfinite(e)
            & np.isfinite(z)
            & (np.abs(z) < self.z_clip)
            & (np.sqrt(np.maximum(var_noise, 0.0)) < self.max_noise_sd)
        )
        if ok.sum() < 2:
            return
        b, e, vf = bond[ok], e[ok], var_fair[ok]
        order = np.argsort(b, kind="stable")
        b, e, vf = b[order], e[order], vf[order]
        ub, start, cnt = np.unique(b, return_index=True, return_counts=True)
        multi = cnt >= 2
        if not multi.any():
            return
        s1 = np.add.reduceat(e, start)
        s2 = np.add.reduceat(e * e, start)
        cross = 0.5 * (s1 * s1 - s2)  # sum over pairs of e_i e_j within the bond-day
        npr = 0.5 * cnt * (cnt - 1)
        vfb = vf[start]
        self.num += float((cross[multi] - npr[multi] * step).sum())
        self.den += float((npr[multi] * vfb[multi]).sum())
        self.pairs += float(npr[multi].sum())
        self.n_pairs_total += int(npr[multi].sum())

    @property
    def kappa(self) -> float:
        """Shrunk ratio estimate: ``prior_pairs`` pseudo-pairs at kappa = 1."""
        if self.pairs <= 0 or self.den <= 0:
            return 1.0
        vbar = self.den / self.pairs
        k = (self.num + self.prior_pairs * vbar) / (self.den + self.prior_pairs * vbar)
        return float(np.clip(k, *self.bounds))

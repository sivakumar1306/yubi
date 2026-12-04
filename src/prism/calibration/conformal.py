"""Distribution-free calibration of predictive intervals.

Two layers on top of the Bayesian posterior:

1. **Normalised split-conformal, Mondrian by liquidity regime.** Score
   ``z = |y - m| / sd`` where ``sd`` is the model's own predictive sd. The
   finite-sample quantile ``ceil((n+1)(1-a))``-th order statistic gives
   coverage ``>= 1-a`` under exchangeability *within each group*, so illiquid
   bonds cannot be under-covered by averaging them with liquid ones.

2. **Adaptive Conformal Inference** (Gibbs & Candes, 2021). Each (group,
   level) keeps its own working miscoverage ``a_t`` updated online,
   ``a_{t+1} = a_t + gamma (a - err_t)``. Without *any* distributional
   assumption the long-run miscoverage satisfies the deterministic bound
   ``|mean(err) - a| <= (max(a_1, 1-a_1) + gamma) / (gamma T)``, which is what
   rescues coverage across regime breaks (e.g. a credit shock).

Reported intervals are nested across levels (quantiles made monotone), which
can only widen intervals, so coverage of reported intervals is >= the ACI-tracked one.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

DEFAULT_LEVELS = (0.5, 0.8, 0.9, 0.95)


def conformal_quantile(sorted_scores: np.ndarray, miscoverage: float) -> float:
    """Finite-sample conformal quantile (returns +inf when not attainable)."""
    n = len(sorted_scores)
    if miscoverage <= 0.0:
        return math.inf
    if miscoverage >= 1.0:
        return 0.0
    k = math.ceil((n + 1) * (1.0 - miscoverage))
    if k > n:
        return math.inf
    return float(sorted_scores[k - 1])


@dataclass
class _GroupState:
    scores: deque
    alpha_t: dict
    errs: dict = field(default_factory=dict)
    n_seen: int = 0


class MondrianACI:
    def __init__(
        self,
        groups,
        levels=DEFAULT_LEVELS,
        window: int = 2000,
        gamma: float = 0.005,
        min_group: int = 40,
        adaptive: bool = True,
    ):
        self.levels = tuple(sorted(levels))
        self.window, self.gamma, self.min_group, self.adaptive = window, gamma, min_group, adaptive
        self.groups = tuple(groups)
        self.state = {
            g: _GroupState(deque(maxlen=window), {lv: 1.0 - lv for lv in self.levels}, {lv: [] for lv in self.levels})
            for g in self.groups
        }
        self.pooled: deque = deque(maxlen=window)
        self._sorted_cache: dict = {}

    # ---------------------------------------------------------------- queries
    def _sorted(self, g) -> tuple[np.ndarray, str]:
        st = self.state[g]
        if len(st.scores) >= self.min_group:
            return np.sort(np.fromiter(st.scores, float)), "group"
        if len(self.pooled) >= self.min_group:
            return np.sort(np.fromiter(self.pooled, float)), "pooled"
        return np.zeros(0), "gaussian"

    def raw_quantiles(self, g) -> tuple[dict, str]:
        """Per-level quantiles at the *working* ACI miscoverage (not yet nested)."""
        arr, src = self._sorted(g)
        out = {}
        for lv in self.levels:
            a = self.state[g].alpha_t[lv] if self.adaptive else 1.0 - lv
            if src == "gaussian":
                out[lv] = math.inf if a <= 0 else (0.0 if a >= 1 else float(norm.ppf(1 - a / 2)))
            else:
                out[lv] = conformal_quantile(arr, a)
        return out, src

    @staticmethod
    def nest(q: dict) -> dict:
        out, run = {}, 0.0
        for lv in sorted(q):
            run = max(run, q[lv])
            out[lv] = run
        return out

    def quantiles(self, g) -> dict:
        q, _ = self.raw_quantiles(g)
        return self.nest(q)

    # ---------------------------------------------------------------- updates
    def update(self, g, score: float, raw_q: dict | None = None) -> None:
        """Feed one realised score. ``raw_q`` should be the raw quantiles used
        when the prediction was issued (default: current ones)."""
        st = self.state[g]
        if raw_q is None:
            raw_q, _ = self.raw_quantiles(g)
        for lv in self.levels:
            err = 1.0 if score > raw_q[lv] else 0.0
            st.errs[lv].append(err)
            if self.adaptive:
                st.alpha_t[lv] += self.gamma * ((1.0 - lv) - err)
        st.scores.append(float(score))
        st.n_seen += 1
        self.pooled.append(float(score))

    def summary(self) -> dict:
        out = {}
        for g, st in self.state.items():
            out[g] = {
                "n": st.n_seen,
                "alpha_t": {str(k): round(v, 5) for k, v in st.alpha_t.items()},
                "coverage": {str(lv): (1 - float(np.mean(e))) if e else None for lv, e in st.errs.items()},
            }
        return out

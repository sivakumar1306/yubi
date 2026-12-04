"""Calibration invariants: finite-sample conformal validity and the ACI bound."""

import math
from itertools import pairwise

import numpy as np
import pytest

from prism.calibration.conformal import MondrianACI, conformal_quantile
from prism.calibration.metrics import coverage, crps_gaussian, interval_score, pit_ks


def test_conformal_quantile_edges():
    s = np.sort(np.arange(1, 20, dtype=float))  # n = 19
    assert conformal_quantile(s, 0.0) == math.inf
    assert conformal_quantile(s, 1.0) == 0.0
    assert conformal_quantile(s, 0.04) == math.inf  # ceil(20*0.96)=20 > 19
    assert conformal_quantile(s, 0.1) == 18.0  # ceil(20*0.9) = 18


def test_split_conformal_marginal_validity():
    """E[coverage] in [1-a, 1-a + 1/(n+1)] for exchangeable data (Vovk/Lei et al.)."""
    rng = np.random.default_rng(0)
    n, a, reps = 99, 0.1, 4000
    cov = []
    for _ in range(reps):
        cal = np.sort(np.abs(rng.standard_t(3, n)))
        q = conformal_quantile(cal, a)
        cov.append(abs(rng.standard_t(3)) <= q)
    m = np.mean(cov)
    se = np.sqrt(0.09 / reps)
    assert 1 - a - 4 * se <= m <= 1 - a + 1 / (n + 1) + 4 * se


@pytest.mark.parametrize("gamma", [0.005, 0.02])
def test_aci_deterministic_bound_under_adversarial_shift(gamma):
    """Gibbs & Candes (2021) Prop. 4.1: |mean err - a| <= (max(a1,1-a1)+gamma)/(gamma T)
    holds for ANY score sequence - here a scale shock x10, then a drift, then a crash."""
    rng = np.random.default_rng(1)
    T = 6000
    scale = np.concatenate([np.ones(2000), 10 * np.ones(1500), np.linspace(10, 0.1, 1500), 0.1 * np.ones(1000)])
    scores = np.abs(rng.standard_normal(T)) * scale
    cal = MondrianACI(("g",), levels=(0.9,), window=500, gamma=gamma, min_group=1)
    for s in scores:
        cal.update("g", float(s))
    errs = np.array(cal.state["g"].errs[0.9])
    bound = (max(0.1, 0.9) + gamma) / (gamma * T)
    assert abs(errs.mean() - 0.1) <= bound + 1e-12


def test_mondrian_groups_are_independently_calibrated():
    """Two regimes with 5x different noise: pooled conformal under-covers the
    noisy one; Mondrian covers both."""
    rng = np.random.default_rng(2)
    mond = MondrianACI(("liq", "illiq"), levels=(0.9,), window=5000, adaptive=False, min_group=20)
    pooled = MondrianACI(("all",), levels=(0.9,), window=5000, adaptive=False, min_group=20)
    hits = {"m": {"liq": [], "illiq": []}, "p": {"liq": [], "illiq": []}}
    for i in range(8000):
        g = "illiq" if i % 4 == 0 else "liq"
        s = abs(rng.standard_normal()) * (5.0 if g == "illiq" else 1.0)
        hits["m"][g].append(s <= mond.quantiles(g)[0.9])
        hits["p"][g].append(s <= pooled.quantiles("all")[0.9])
        mond.update(g, s)
        pooled.update("all", s)
    assert abs(np.mean(hits["m"]["illiq"][200:]) - 0.9) < 0.03
    assert abs(np.mean(hits["m"]["liq"][200:]) - 0.9) < 0.02
    assert np.mean(hits["p"]["illiq"][200:]) < 0.75  # pooled fails the illiquid regime


def test_quantiles_nested_and_fallbacks():
    cal = MondrianACI(("a", "b"), min_group=10)
    q = cal.quantiles("a")  # no data -> Gaussian fallback
    assert q[0.9] == pytest.approx(1.6448536, abs=1e-6)
    rng = np.random.default_rng(3)
    for _ in range(50):
        cal.update("b", float(abs(rng.standard_normal())))
    q_a, src = cal.raw_quantiles("a")
    assert src == "pooled"
    for g in ("a", "b"):
        qs = cal.quantiles(g)
        vals = [qs[k] for k in sorted(qs)]
        assert all(x <= y for x, y in pairwise(vals))  # nested intervals
    assert cal.nest({0.5: 2.0, 0.9: 1.0}) == {0.5: 2.0, 0.9: 2.0}


def test_metrics():
    y = np.array([0.0, 1.0, 5.0])
    assert coverage(y, y - 1, y + 1) == 1.0
    assert interval_score(np.array([2.0]), np.array([0.0]), np.array([1.0]), 0.1) == pytest.approx(1 + 20)
    assert crps_gaussian(np.zeros(1), np.zeros(1), np.ones(1)) == pytest.approx(0.2336949, abs=1e-6)
    u, ks = pit_ks(np.random.default_rng(0).standard_normal(5000), np.zeros(5000), np.ones(5000))
    assert ks < 0.03

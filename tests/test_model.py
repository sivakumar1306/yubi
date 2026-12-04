"""GMRF spread model: recovery, information monotonicity, robustness, determinism."""

from datetime import date

import numpy as np
import pytest

from prism.bond import RATINGS, Bond
from prism.models.gmrf import Hyper, Observations, SpreadGMRF
from prism.schedule import add_months

SECT = ("NBFC", "Bank")


def _universe(n_iss=30, per=4, seed=0):
    rng = np.random.default_rng(seed)
    bonds = []
    for k in range(n_iss):
        g = int(rng.integers(0, 8))
        for j in range(per):
            iss = date(2022, 1, 15)
            bonds.append(
                Bond(
                    f"B{k}_{j}",
                    f"I{k}",
                    iss,
                    add_months(iss, 12 * int(rng.integers(3, 12))),
                    0.08,
                    1,
                    sector=SECT[k % 2],
                    rating=RATINGS[g],
                    issue_size_cr=float(rng.uniform(100, 1000)),
                )
            )
    return bonds


def _obs_from_truth(model, truth_log, n_obs, val_day, rng, sd=0.02, days=60):
    j = rng.integers(0, model.nB, n_obs)
    d = rng.integers(val_day - days, val_day + 1, n_obs)
    y = truth_log[j] + rng.normal(0, sd, n_obs)
    dv01 = np.full(n_obs, 0.04)
    s = np.exp(y)
    # translate sd (log) into price noise for the model's delta method: sig_p = sd * dv01 * s
    return Observations(j, d, s, dv01, np.zeros(n_obs, bool), np.full(n_obs, 5.0)), sd


def _truth(model, rng):
    iss_eff = rng.normal(0, 0.2, model.nI)
    base = np.log(60) + 0.25 * model.statics[:, 0]
    return base + iss_eff[model.bond_issuer] + rng.normal(0, 0.05, model.nB)


def test_recovers_planted_spreads():
    rng = np.random.default_rng(0)
    m = SpreadGMRF(_universe(), SECT)
    truth = _truth(m, rng)
    obs, _ = _obs_from_truth(m, truth, 1500, 100, rng)
    post = m.fit(obs, 100, Hyper(sig_inst=0.02 * 0.04 * 150, rho_issuer=1e-8, q_factor=1e-8, rho_drift=1e-9))
    pr = m.predict_bonds(post, np.arange(m.nB), np.full(m.nB, 5.0))
    err = pr["mean"] - truth
    assert np.mean(np.abs(err)) < 0.03
    z = err / np.sqrt(pr["var"])
    assert 0.5 < np.std(z) < 2.0  # uncertainty on the right scale


def test_more_information_never_increases_posterior_variance():
    """Invariant (Gaussian conditioning): adding observations cannot increase
    the posterior variance of any linear functional."""
    rng = np.random.default_rng(1)
    m = SpreadGMRF(_universe(), SECT, irls_iters=1)
    truth = _truth(m, rng)
    obs, _ = _obs_from_truth(m, truth, 400, 100, rng)
    h = Hyper()
    v_small = m.predict_bonds(m.fit(_slice(obs, 200), 100, h), np.arange(m.nB), np.full(m.nB, 5.0))["var"]
    v_big = m.predict_bonds(m.fit(obs, 100, h), np.arange(m.nB), np.full(m.nB, 5.0))["var"]
    assert np.all(v_big <= v_small + 1e-12)


def _slice(o, n):
    return Observations(*(getattr(o, f)[:n] for f in ("bond", "day", "s_bps", "dv01", "retail", "tenor")))


def test_unseen_issuer_and_bond_have_wider_uncertainty():
    rng = np.random.default_rng(2)
    m = SpreadGMRF(_universe(), SECT)
    truth = _truth(m, rng)
    obs, _ = _obs_from_truth(m, truth, 1500, 100, rng)
    post = m.fit(obs, 100)
    st = m.statics[:1]
    known = m.predict_rows(post, st, np.array([5.0]), np.array([m.bond_issuer[0]]), np.array([0]))["var"][0]
    new_bond = m.predict_rows(post, st, np.array([5.0]), np.array([m.bond_issuer[0]]), np.array([-1]))["var"][0]
    new_iss = m.predict_rows(post, st, np.array([5.0]), np.array([-1]), np.array([-1]))["var"][0]
    assert known < new_bond < new_iss


def test_no_observations_returns_prior():
    m = SpreadGMRF(_universe(5, 2), SECT)
    post = m.fit(Observations.empty(), 10)
    pr = m.predict_bonds(post, np.arange(m.nB), np.full(m.nB, 5.0))
    assert np.all(np.isfinite(pr["mean"])) and np.all(pr["var"] > 0.03)  # honest, wide uncertainty


def test_student_t_downweights_fat_finger_prints():
    rng = np.random.default_rng(3)
    m = SpreadGMRF(_universe(), SECT)
    truth = _truth(m, rng)
    obs, _ = _obs_from_truth(m, truth, 1500, 100, rng)
    h = Hyper(sig_inst=0.02 * 0.04 * 150)
    clean = m.predict_bonds(m.fit(obs, 100, h), [0], [5.0])["mean"][0]
    # inject one absurd print on bond 0 (+150% spread), the freshest print it has
    bad = Observations(
        np.r_[obs.bond, [0]],
        np.r_[obs.day, [100]],
        np.r_[obs.s_bps, [np.exp(truth[0]) * 2.5]],
        np.r_[obs.dv01, [0.04]],
        np.r_[obs.retail, [False]],
        np.r_[obs.tenor, [5.0]],
    )
    post = m.fit(bad, 100, h)
    dirty = m.predict_bonds(post, [0], [5.0])["mean"][0]
    assert abs(dirty - clean) < 0.1  # vs log(2.5)=0.92 if the print were trusted
    assert post.weights[-1] < 0.05


def test_negative_and_zero_spread_prints_do_not_break_fit():
    rng = np.random.default_rng(4)
    m = SpreadGMRF(_universe(), SECT)
    obs, _ = _obs_from_truth(m, _truth(m, rng), 500, 100, rng)
    obs.s_bps[:10] = -50.0
    obs.s_bps[10:20] = 0.0
    post = m.fit(obs, 100)
    assert np.all(np.isfinite(post.theta))


def test_fit_is_deterministic_and_order_invariant():
    rng = np.random.default_rng(5)
    m = SpreadGMRF(_universe(), SECT)
    obs, _ = _obs_from_truth(m, _truth(m, rng), 800, 100, rng)
    perm = rng.permutation(len(obs))
    obs_p = Observations(*(getattr(obs, f)[perm] for f in ("bond", "day", "s_bps", "dv01", "retail", "tenor")))
    a = m.predict_bonds(m.fit(obs, 100), np.arange(m.nB), np.full(m.nB, 5.0))
    b = m.predict_bonds(m.fit(obs_p, 100), np.arange(m.nB), np.full(m.nB, 5.0))
    np.testing.assert_allclose(a["mean"], b["mean"], atol=1e-9)
    np.testing.assert_allclose(a["var"], b["var"], atol=1e-9)


def test_empirical_bayes_improves_marginal_likelihood():
    rng = np.random.default_rng(6)
    m = SpreadGMRF(_universe(), SECT)
    obs, _ = _obs_from_truth(m, _truth(m, rng), 1200, 100, rng)
    h0 = Hyper(tau_issuer=0.9, tau_bond=0.5)
    p0 = m.fit(obs, 100, h0)
    p1 = m.fit(obs, 100, h0, optimize_hyper=True)
    assert p1.log_marginal > p0.log_marginal
    assert 0.08 < p1.hyper.tau_issuer < 0.4  # truth 0.2


def test_stale_prints_rolled_forward_by_sector_factor():
    """A sector-wide widening seen in liquid bonds must move an illiquid bond
    whose only print predates the move."""
    rng = np.random.default_rng(7)
    m = SpreadGMRF(_universe(), SECT, irls_iters=2)
    truth = _truth(m, rng)
    nbfc = np.array([s == 0 for s in m.bond_sector])
    jump = 0.3
    rows_b, rows_d, rows_y = [], [], []
    for d in range(0, 101):
        for j in range(1, m.nB):
            if rng.random() < 0.15:
                rows_b.append(j)
                rows_d.append(d)
                rows_y.append(truth[j] + (jump if (nbfc[j] and d >= 60) else 0) + rng.normal(0, 0.02))
    rows_b.append(0)
    rows_d.append(30)
    rows_y.append(truth[0])  # bond 0 printed once, before the move
    n = len(rows_b)
    obs = Observations(
        np.array(rows_b), np.array(rows_d), np.exp(rows_y), np.full(n, 0.04), np.zeros(n, bool), np.full(n, 5.0)
    )
    post = m.fit(obs, 100, Hyper(sig_inst=0.02 * 0.04 * 150, q_factor=2e-4))
    est = m.predict_bonds(post, [0], [5.0])["mean"][0]
    expected = truth[0] + (jump if nbfc[0] else 0.0)
    assert abs(est - expected) < 0.08


# --------------------------------------------------------------------------- v2 model
def test_marginal_likelihood_matches_dense_gaussian():
    """The sparse closed-form log marginal likelihood used for empirical Bayes equals
    the brute-force multivariate-normal log density y ~ N(X mu0, X Lambda^-1 X' + W^-1)."""
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(10)
    m = SpreadGMRF(_universe(4, 2), SECT)
    obs, _ = _obs_from_truth(m, _truth(m, rng), 25, 100, rng, days=150)
    h = Hyper(q_factor=1e-4, rho_issuer=5e-5)
    X = m.design(obs, 100)
    y = np.log(obs.s_bps)
    prec = 1.0 / m.obs_variance(h, obs, np.full(len(obs), 120.0), 100)
    wi = rng.uniform(0.3, 1.0, (m.nI, m.nKI - 1))
    wf = rng.uniform(0.3, 1.0, (m.nS, m.nK - 1))
    _, _, lml = m._solve(X, y, prec, h, wi, wf)
    mu0, lam, _ = m.prior(h, wi, wf)
    Xd = X.toarray()
    cov = Xd @ np.linalg.inv(lam.toarray()) @ Xd.T + np.diag(1.0 / prec)
    ref = multivariate_normal(Xd @ mu0, cov, allow_singular=False).logpdf(y)
    assert lml == pytest.approx(ref, abs=1e-5)


def test_prior_logdet_and_stacked_chains():
    from prism.models.gmrf import _chain_precision, _stacked_chains

    rng = np.random.default_rng(11)
    m = SpreadGMRF(_universe(3, 2), SECT)
    h = Hyper()
    wi = rng.uniform(0.2, 1.0, (m.nI, m.nKI - 1))
    wf = rng.uniform(0.2, 1.0, (m.nS, m.nK - 1))
    _, lam, logdet = m.prior(h, wi, wf)
    sign, ref = np.linalg.slogdet(lam.toarray())
    assert sign > 0 and logdet == pytest.approx(ref, rel=1e-9)
    sp = rng.uniform(1, 5, (3, 4))
    blocks = [_chain_precision(5, sp[i], 2.0).toarray() for i in range(3)]
    stacked = _stacked_chains(sp, 2.0).toarray()
    from scipy.linalg import block_diag

    np.testing.assert_allclose(stacked, block_diag(*blocks))


def test_knot_interpolation_is_exact_partition_of_unity():
    m = SpreadGMRF(_universe(2, 1), SECT)
    ages = np.linspace(0, 200, 401)
    for grid in (m.ages_F, m.ages_I):
        k0, k1, frac = m._interp(ages, grid)
        assert np.all((frac >= 0) & (frac <= 1)) and np.all(k1 == k0 + 1)
        recon = grid[k0] * (1 - frac) + grid[k1] * frac
        np.testing.assert_allclose(recon, np.minimum(ages, grid[-1]), atol=1e-12)
    with pytest.raises(ValueError):
        SpreadGMRF(_universe(2, 1), SECT, sector_knot_ages=(0, 5, 3))


def test_liquidity_multiplier_and_beyond_horizon_variance():
    m = SpreadGMRF(_universe(3, 2), SECT)
    h = Hyper(eta_liq=0.6)
    mult = m.liq_multiplier(h, np.array([0, 1, 5, 10, 50, 200]))
    assert np.all(np.diff(mult) < 0) and mult[3] == pytest.approx(1.0)
    obs = Observations(
        np.array([0, 0, 0]),
        np.array([100 - 50, 100 - m.horizon, 100 - 250]),
        np.full(3, 120.0),
        np.full(3, 0.04),
        np.zeros(3, bool),
        np.full(3, 5.0),
    )
    v = m.obs_variance(h, obs, np.full(3, 120.0), 100)
    assert v[0] < v[1] < v[2]
    gap = v[2] - v[1]
    expected = (250 - m.horizon) * (h.rho_drift + h.rho_issuer + h.q_factor)
    assert gap == pytest.approx(expected, rel=1e-9)


def test_bond_noise_scale_learns_erratic_dealer():
    """Two bonds with the same number of prints; one has 6x noisier quotes. The model
    must learn a larger noise scale for it and therefore be *less* certain about it."""
    rng = np.random.default_rng(12)
    m = SpreadGMRF(_universe(), SECT)
    truth = _truth(m, rng)
    obs, _ = _obs_from_truth(m, truth, 1500, 100, rng)
    for j, sd in ((0, 0.01), (1, 0.06)):
        sel = obs.bond == j
        obs.s_bps[sel] = np.exp(truth[j] + rng.normal(0, sd, sel.sum()))
    # give both bonds the same, large number of prints
    extra = 30
    for j, sd in ((0, 0.01), (1, 0.06)):
        obs = Observations(
            np.r_[obs.bond, [j] * extra],
            np.r_[obs.day, rng.integers(60, 101, extra)],
            np.r_[obs.s_bps, np.exp(truth[j] + rng.normal(0, sd, extra))],
            np.r_[obs.dv01, [0.04] * extra],
            np.r_[obs.retail, [False] * extra],
            np.r_[obs.tenor, [5.0] * extra],
        )
    post = m.fit(obs, 100, Hyper(sig_inst=0.02 * 0.04 * 150))
    lam = post.meta["bond_noise_scale"]
    assert lam[1] > 4 * lam[0]
    v = m.predict_bonds(post, [0, 1], [5.0, 5.0])["var"]
    assert v[1] > v[0]


def test_student_t_increments_track_a_sector_jump():
    """A +0.4 sector jump 3 days before valuation; one issuer went quiet *before* the
    jump, so only the sector factor can carry the news to its bonds. A Gaussian random
    walk smears the jump over the knots and misses by ~5 sd (overconfident); heavy-tailed
    (Student-t, EM) increments let the factor jump and stay calibrated."""
    res = {}
    for nu_rw in (None, 3.0):
        m = SpreadGMRF(_universe(), SECT, nu_rw=nu_rw, irls_iters=4)
        r2 = np.random.default_rng(13)
        truth = _truth(m, r2)
        nbfc = m.bond_sector == 0
        quiet = m.bond_issuer == m.bond_issuer[0]
        assert nbfc[0]
        rb, rd, ry = [], [], []
        for d in range(0, 101):
            for j in range(m.nB):
                if quiet[j] and d >= 80:
                    continue
                if r2.random() < 0.15:
                    rb.append(j)
                    rd.append(d)
                    ry.append(truth[j] + (0.4 if (nbfc[j] and d >= 97) else 0) + r2.normal(0, 0.02))
        n = len(rb)
        obs = Observations(np.array(rb), np.array(rd), np.exp(ry), np.full(n, 0.04), np.zeros(n, bool), np.full(n, 5.0))
        post = m.fit(obs, 100, Hyper(sig_inst=0.02 * 0.04 * 150, q_factor=3e-5, rho_issuer=1e-6))
        idx = np.nonzero(quiet)[0]
        pr = m.predict_bonds(post, idx, np.full(len(idx), 5.0))
        err = pr["mean"] - (truth[idx] + 0.4)
        res[nu_rw] = (np.mean(np.abs(err)), np.mean(np.abs(err) / np.sqrt(pr["var"])))
    assert res[None][1] > 3.0  # Gaussian RW: confidently wrong
    assert res[3.0][1] < 1.0  # Student-t RW: error within its own uncertainty
    assert res[3.0][0] < 0.25 * res[None][0]

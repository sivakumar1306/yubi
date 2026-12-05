"""Hierarchical latent-Gaussian (GMRF) model for corporate log z-spreads.

Observation model (one row per trade ``i`` of bond ``j`` on business day ``d``)::

    y_i = log s_i = x_j(d)' beta          # rating ladder, sector, tenor, structure
                  + u_issuer(j)(d)        # issuer credit random walk, u(T) ~ N(0, tau_I^2)
                  + v_j                   # bond premium               ~ N(0, tau_B^2)
                  + F_sector(j)(d)        # sector random-walk factor, F(T) := 0
                  + eps_i

    eps_i: Gaussian core, robust tail  (IRLS weight w = min(1, (c/|z|)^2), c = 3: exact
           for |z| <= 3, influence c^2/z beyond, so a fat-finger print's pull vanishes)
    sigma_i^2 = lambda_j * L(n_j) * (sigma_P(ticket) / (DV01_i s_hat_i))^2   # print noise, delta method
              + (sigma_curve / s_hat_i)^2                                    # curve-fit error that day
              + rho_bond * age_i                                             # bond drift since print
              + rho_issuer * (age_i - H_I)^+ + q * (age_i - H_F)^+           # drift beyond knot horizon
              + J_k^2 f_i (1 - f_i)              # print at fraction f_i of a knot gap holding a jump J_k

    L(n_j)   = exp(eta * (log 11 - log(1 + n_j)))  observable illiquidity: fewer prints -> noisier quotes
    lambda_j = per-bond noise scale, conjugate-shrunk EM estimate (erratic dealers are trusted less)

Random walks live on *non-uniform* knot grids (daily near the valuation date,
sparse further back) with exact-gap increment variances. Their increments get
the same robust IRLS weights as prints (Gaussian within c sd, so the volatility
is fitted unbiased; down-weighted beyond), so a sector or issuer can *jump*
(credit event, contagion) without the Gaussian smoothing that makes a plain
random walk confidently wrong for days after a shock. A print inside a knot gap
that holds a jump also gets the jump's bridge variance (``jump_bridge_variance``).
Anchoring the sector factor at the valuation date to zero makes the static terms
the *current* level: stale prints are rolled forward by the sector's estimated move.

Given the IRLS weights everything is jointly Gaussian, so the posterior is exact:
``A = X'WX + Lambda``, ``theta = mu0 + A^{-1} X'W(y - X mu0)`` via a sparse
symmetric factorisation (P ~ 2.5e3, ~0.5% dense). The 9 hyper-parameters are set
by type-II maximum likelihood (empirical Bayes) on the closed-form marginal
likelihood, which the tests verify against a brute-force dense Gaussian density.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import splu

from ..bond import RATINGS, Bond

LOG_SPREAD_FLOOR_BPS = 5.0
ANCHOR_PRECISION = 1e8
LIQ_REF = float(np.log1p(10.0))


@dataclass
class Hyper:
    tau_issuer: float = 0.20  # sd of issuer effect (log-spread)
    tau_bond: float = 0.08  # sd of bond effect
    q_factor: float = 4e-5  # daily variance of sector factor
    rho_drift: float = 2e-6  # daily variance of bond idiosyncratic drift
    sig_inst: float = 0.15  # price noise (per 100) institutional prints
    sig_retail: float = 0.35  # price noise retail odd-lot prints
    rho_issuer: float = 1e-5  # daily variance of issuer credit random walk
    eta_liq: float = 0.5  # elasticity of print-noise variance to bond illiquidity
    sig_curve_bp: float = 1.0  # day-to-day risk-free curve-fit error, in bp of spread

    NAMES = (
        "tau_issuer",
        "tau_bond",
        "q_factor",
        "rho_drift",
        "sig_inst",
        "sig_retail",
        "rho_issuer",
        "eta_liq",
        "sig_curve_bp",
    )
    LOWER = np.log([0.01, 0.005, 1e-7, 1e-9, 0.01, 0.01, 1e-8, 1e-3, 0.01])
    UPPER = np.log([1.5, 0.8, 5e-3, 5e-3, 3.0, 5.0, 5e-3, 3.0, 25.0])

    def vec(self) -> np.ndarray:
        return np.log([getattr(self, n) for n in self.NAMES])

    @classmethod
    def from_vec(cls, v) -> "Hyper":
        return cls(*np.exp(np.asarray(v, float)).tolist())

    def as_dict(self) -> dict:
        return {n: float(getattr(self, n)) for n in self.NAMES}


@dataclass
class Observations:
    bond: np.ndarray  # int index into model.bonds
    day: np.ndarray  # business-day index
    s_bps: np.ndarray  # observed z-spread (may be <= 0 for bad prints)
    dv01: np.ndarray  # price change per bp at the observation
    retail: np.ndarray  # bool
    tenor: np.ndarray  # years to maturity at observation

    def __len__(self) -> int:
        return len(self.bond)

    @classmethod
    def empty(cls) -> "Observations":
        z = np.zeros(0)
        return cls(z.astype(int), z.astype(int), z, z, z.astype(bool), z)


class FeatureMap:
    """Fixed-effect design: rating ladder (smooth + partially pooled dummies),
    sector, tenor shape (rating-dependent slope), security and issue size."""

    def __init__(self, bonds: list[Bond], sectors: tuple[str, ...]):
        self.sectors = tuple(sectors)
        self.n_rating = len(RATINGS)
        logsize = np.log([b.issue_size_cr for b in bonds])
        self.size_mu = float(logsize.mean()) if len(bonds) else 0.0
        self.size_sd = float(logsize.std()) if len(bonds) > 1 and logsize.std() > 0 else 1.0
        self.names = (
            ["intercept", "grade", "grade2"]
            + [f"rating:{r}" for r in RATINGS]
            + [f"sector:{s}" for s in self.sectors]
            + ["logT", "logT2", "grade_x_logT", "secured", "log_size"]
        )
        self.p = len(self.names)
        groups = {
            "rating": [0, 1, 2] + list(range(3, 3 + self.n_rating)),
            "sector": list(range(3 + self.n_rating, 3 + self.n_rating + len(self.sectors))),
        }
        o = 3 + self.n_rating + len(self.sectors)
        groups["tenor"] = [o, o + 1, o + 2]
        groups["structure"] = [o + 3, o + 4]
        self.groups = groups
        # weakly-informative prior (log-spread units): a rough rating ladder
        mu = np.zeros(self.p)
        mu[0], mu[1] = np.log(60.0), 0.25
        sd = np.ones(self.p)
        sd[3 : 3 + self.n_rating] = 0.15  # rating dummies pooled to smooth ladder
        sd[3 + self.n_rating : o] = 0.30  # sector effects
        sd[o : o + 3] = 1.0
        sd[o + 3 :] = 0.5
        self.prior_mu, self.prior_sd = mu, sd

    def static(self, bond: Bond) -> tuple[float, int, int, float, float]:
        sec = self.sectors.index(bond.sector) if bond.sector in self.sectors else -1
        zsize = (np.log(bond.issue_size_cr) - self.size_mu) / self.size_sd
        return float(bond.grade), bond.grade, sec, float(bond.secured), float(zsize)

    def rows(self, statics: np.ndarray, tenor: np.ndarray) -> np.ndarray:
        """statics: (n, 5) [grade, rating_idx, sector_idx, secured, zsize]."""
        n = len(tenor)
        X = np.zeros((n, self.p))
        g = statics[:, 0]
        lt = np.log(np.maximum(tenor, 0.25) / 3.0)
        X[:, 0] = 1.0
        X[:, 1] = g
        X[:, 2] = g * g / 10.0
        X[np.arange(n), 3 + statics[:, 1].astype(int)] = 1.0
        sec = statics[:, 2].astype(int)
        ok = sec >= 0
        X[np.nonzero(ok)[0], 3 + self.n_rating + sec[ok]] = 1.0
        o = 3 + self.n_rating + len(self.sectors)
        X[:, o] = lt
        X[:, o + 1] = lt * lt
        X[:, o + 2] = g * lt / 10.0
        X[:, o + 3] = statics[:, 3]
        X[:, o + 4] = statics[:, 4]
        return X


@dataclass
class Posterior:
    theta: np.ndarray
    chol: "_Factor"  # sparse factor of the posterior precision
    hyper: Hyper
    val_day: int
    n_obs: int
    weights: np.ndarray  # robust IRLS weights per observation (diagnostic)
    sigma_obs: np.ndarray
    resid_z: np.ndarray
    log_marginal: float
    meta: dict = field(default_factory=dict)
    bond_counts: np.ndarray | None = None  # prints per bond in the fitting window (illiquidity proxy)


def _chain_precision(n: int, step_prec, node0_prec: float) -> sparse.csr_matrix:
    """Precision of a random walk x_0 ~ N(0, 1/node0_prec), x_{k+1}-x_k ~ N(0, 1/step_prec[k]).

    ``step_prec`` may be a scalar or a length n-1 vector (non-uniform knot spacing)."""
    return _stacked_chains(np.broadcast_to(np.asarray(step_prec, float), (1, max(n - 1, 0))), node0_prec)


def _stacked_chains(step_prec: np.ndarray, node0_prec: float) -> sparse.csr_matrix:
    """Block-diagonal precision of m independent random-walk chains of n knots.

    ``step_prec`` is (m, n-1): one precision per increment, so each increment can
    carry its own IRLS weight (robust increments = jump-robust random walk)."""
    m, nm1 = step_prec.shape
    n = nm1 + 1
    main = np.zeros((m, n))
    main[:, 0] = node0_prec
    main[:, :-1] += step_prec
    main[:, 1:] += step_prec
    off = np.zeros((m, n))
    off[:, :-1] = -step_prec  # last entry of each block is a zero separator
    off = off.ravel()[:-1]
    return sparse.diags([off, main.ravel(), off], [-1, 0, 1], format="csr")


# Knot grids (ages in business days back from the valuation date). Dense near
# "today", where the current level is identified and fresh prints arrive; sparse
# further back, where old prints are already down-weighted by drift. Each random
# walk increment's variance equals rate x (exact gap), so the prior is the exact
# marginal of a continuous-time random walk at the knots.
SECTOR_KNOT_AGES = (0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26, 33, 42, 53, 66, 82, 100, 115)
ISSUER_KNOT_AGES = (0, 1, 2, 4, 7, 11, 16, 23, 32, 44, 60, 80, 100, 115)


class _Factor:
    """Sparse LU of an SPD matrix with symmetric permutation (no pivoting)."""

    def __init__(self, A: sparse.csc_matrix):
        self.A = A
        self.lu = splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        self.logdet = float(np.log(np.abs(self.lu.U.diagonal())).sum())

    def solve(self, b: np.ndarray) -> np.ndarray:
        return self.lu.solve(b)

    def __getstate__(self):  # SuperLU objects are not picklable: store A, refactor on load
        return {"A": self.A}

    def __setstate__(self, st):
        self.__init__(st["A"])


class SpreadGMRF:
    def __init__(
        self,
        bonds: list[Bond],
        sectors: tuple[str, ...],
        sector_knot_ages=SECTOR_KNOT_AGES,
        issuer_knot_ages=ISSUER_KNOT_AGES,
        robust_c: float = 3.0,
        irls_iters: int = 3,
        rw_robust_c: float | None = 3.0,
        bond_noise_prior: float | None = 8.0,
        jensen_cap: float | None = 0.25,
    ):
        self.bonds = list(bonds)
        self.features = FeatureMap(self.bonds, sectors)
        self.sectors = self.features.sectors
        issuers = sorted({b.issuer_id for b in self.bonds})
        self.issuer_ids = issuers
        self.issuer_index = {k: i for i, k in enumerate(issuers)}
        self.bond_issuer = np.array([self.issuer_index[b.issuer_id] for b in self.bonds], int)
        self.statics = np.array([self.features.static(b) for b in self.bonds], float).reshape(-1, 5)
        self.bond_sector = self.statics[:, 2].astype(int)
        self.ages_F = np.asarray(sector_knot_ages, float)
        self.ages_I = np.asarray(issuer_knot_ages, float)
        for a in (self.ages_F, self.ages_I):
            if a[0] != 0 or np.any(np.diff(a) <= 0):
                raise ValueError("knot ages must start at 0 and strictly increase")
        self.nK, self.nKI = len(self.ages_F), len(self.ages_I)
        self.horizon = int(max(self.ages_F[-1], self.ages_I[-1]))
        self.robust_c, self.irls_iters, self.rw_robust_c = robust_c, irls_iters, rw_robust_c
        self.bond_noise_prior = bond_noise_prior
        self.jensen_cap = jensen_cap
        self.p = self.features.p
        self.nI, self.nB, self.nS = len(issuers), len(self.bonds), len(self.sectors)
        self.off_u = self.p
        self.off_v = self.off_u + self.nI * self.nKI
        self.off_F = self.off_v + self.nB
        self.P = self.off_F + self.nS * self.nK

    # ------------------------------------------------------------------ design
    @staticmethod
    def _interp(age_days: np.ndarray, ages: np.ndarray):
        """Linear-interpolation loadings of an observation of given age on the knot grid."""
        a = np.clip(np.asarray(age_days, float), 0.0, ages[-1])
        k0 = np.clip(np.searchsorted(ages, a, side="right") - 1, 0, len(ages) - 2)
        k1 = k0 + 1
        frac = (a - ages[k0]) / (ages[k1] - ages[k0])
        return k0, k1, frac

    def design(self, obs: Observations, val_day: int) -> sparse.csr_matrix:
        n = len(obs)
        Xf = self.features.rows(self.statics[obs.bond], obs.tenor)
        age = (val_day - obs.day).astype(float)
        rows = np.arange(n)
        R, C, V = [np.repeat(rows, self.p)], [np.tile(np.arange(self.p), n)], [Xf.ravel()]
        # issuer random walk (dynamic issuer credit)
        i0, i1, fi = self._interp(age, self.ages_I)
        base = self.off_u + self.bond_issuer[obs.bond] * self.nKI
        R += [rows, rows]
        C += [base + i0, base + i1]
        V += [1.0 - fi, fi]
        # bond effect
        R.append(rows)
        C.append(self.off_v + obs.bond)
        V.append(np.ones(n))
        # sector factor (anchored at valuation day)
        k0, k1, frac = self._interp(age, self.ages_F)
        sec = self.bond_sector[obs.bond]
        ok = sec >= 0
        R += [rows[ok], rows[ok]]
        C += [self.off_F + sec[ok] * self.nK + k0[ok], self.off_F + sec[ok] * self.nK + k1[ok]]
        V += [1.0 - frac[ok], frac[ok]]
        return sparse.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(n, self.P))

    def prior(
        self, h: Hyper, w_iss: np.ndarray | None = None, w_fac: np.ndarray | None = None
    ) -> tuple[np.ndarray, sparse.csr_matrix, float]:
        """Return (mu0, Lambda sparse, logdet Lambda).

        ``w_iss`` (nI, nKI-1) / ``w_fac`` (nS, nK-1) are EM weights on the random-walk
        increments (1 = Gaussian; < 1 lets that increment be a jump)."""
        mu0 = np.zeros(self.P)
        mu0[: self.p] = self.features.prior_mu
        beta_prec = 1.0 / self.features.prior_sd**2
        iss_step = self.iss_base_prec(h) * (1.0 if w_iss is None else w_iss)
        iss_step = np.broadcast_to(iss_step, (self.nI, self.nKI - 1))
        f_step = self.fac_base_prec(h) * (1.0 if w_fac is None else w_fac)
        f_step = np.broadcast_to(f_step, (self.nS, self.nK - 1))
        lam = sparse.block_diag(
            [
                sparse.diags(beta_prec),
                _stacked_chains(iss_step, 1.0 / h.tau_issuer**2),
                sparse.identity(self.nB) / h.tau_bond**2,
                _stacked_chains(f_step, ANCHOR_PRECISION),
            ],
            format="csr",
        )
        logdet = float(
            np.log(beta_prec).sum()
            + self.nI * np.log(1.0 / h.tau_issuer**2)
            + np.log(iss_step).sum()
            + self.nB * np.log(1.0 / h.tau_bond**2)
            + self.nS * np.log(ANCHOR_PRECISION)
            + np.log(f_step).sum()
        )
        return mu0, lam, logdet

    def iss_base_prec(self, h: Hyper) -> np.ndarray:
        return 1.0 / (np.diff(self.ages_I) * h.rho_issuer)

    def fac_base_prec(self, h: Hyper) -> np.ndarray:
        return 1.0 / (np.diff(self.ages_F) * h.q_factor)

    def increment_weights(self, theta: np.ndarray, h: Hyper) -> tuple[np.ndarray, np.ndarray]:
        """Robust IRLS weights for the random-walk increments: ``(w_issuer, w_factor)``.

        Same weight function as for prints, for the same reason: capped Student-t(3)
        weights shrank every increment beyond 1 sd, and empirical Bayes then fitted
        the sector volatility at ~0.75x its true value (simulation-based calibration),
        which made the bands of bonds without recent prints too narrow."""
        U = theta[self.off_u : self.off_v].reshape(self.nI, self.nKI)
        F = theta[self.off_F :].reshape(self.nS, self.nK)
        zi = np.diff(U, axis=1) ** 2 * self.iss_base_prec(h)
        zf = np.diff(F, axis=1) ** 2 * self.fac_base_prec(h)
        return self.robust_weights(zi, self.rw_robust_c), self.robust_weights(zf, self.rw_robust_c)

    def robust_weights(self, z2: np.ndarray, c: float | None = None) -> np.ndarray:
        """IRLS weights: 1 inside ``c`` standard deviations, ``(c/|z|)^2`` beyond.

        The weights must leave the Gaussian core untouched. The earlier Student-t(4)
        weights (capped at 1) down-weighted every print beyond 1 sd, a third of
        perfectly normal prints. Empirical Bayes then fitted the noise variance to
        the shrunk residuals at 0.67x its true value, and every print was treated as
        carrying 1.34x its real information: the posterior was overconfident by
        exactly the factor seen out of sample. With ``c = 3`` the core is exact
        (fitted variance 0.998x for Gaussian noise), while the influence ``w z = c^2/z``
        of a print beyond ``c`` decays to zero, so fat-fingers are still rejected."""
        c2 = (self.robust_c if c is None else c) ** 2
        return np.minimum(1.0, c2 / np.maximum(z2, 1e-300))

    @staticmethod
    def liq_multiplier(h: Hyper, counts: np.ndarray) -> np.ndarray:
        """Print-noise variance multiplier from an *observable* illiquidity proxy:
        ``exp(eta * (log(1+10) - log(1+n_j)))`` with ``n_j`` the bond's prints in the
        window. Dealer quotes on rarely-traded bonds are wider and noisier; one shared
        noise level would over-trust the few prints of illiquid bonds."""
        return np.exp(h.eta_liq * (LIQ_REF - np.log1p(np.asarray(counts, float))))

    def bond_noise_scale(self, obs: Observations, z2_unit: np.ndarray, w: np.ndarray, counts: np.ndarray) -> np.ndarray:
        """Per-bond print-noise variance scale, conjugate-shrunk to 1.

        ``lambda_j = (a0 + sum_i w_i z_i^2) / (a0 + max(n_j - 1, 0))`` with ``z`` the
        residual standardised by the *unscaled* variance and ``a0`` prior pseudo-prints.
        One degree of freedom per bond is charged to its fitted bond premium. Bonds
        whose dealers quote erratically get wider noise (less trust in each print);
        bonds with few prints stay at the liquidity-based prior."""
        a0 = self.bond_noise_prior
        ss = np.bincount(obs.bond, weights=w * z2_unit, minlength=self.nB)
        lam = (a0 + ss) / (a0 + np.maximum(counts - 1, 0))
        return np.clip(lam, 0.25, 25.0)

    def print_noise_variance(
        self,
        h: Hyper,
        obs: Observations,
        s_hat: np.ndarray,
        counts: np.ndarray | None = None,
        lam_b: np.ndarray | None = None,
    ) -> np.ndarray:
        """Dealer print noise in log-spread units (delta method from price noise)."""
        sig_p = np.where(obs.retail, h.sig_retail, h.sig_inst)
        noise = (sig_p / (np.maximum(obs.dv01, 1e-6) * s_hat)) ** 2
        if counts is not None:
            noise = noise * self.liq_multiplier(h, counts[obs.bond])
        if lam_b is not None:
            noise = noise * lam_b[obs.bond]
        return noise

    def jensen_corrected(self, y_raw: np.ndarray, noise_var: np.ndarray) -> np.ndarray:
        """Second-order bias correction of log-spread prints.

        Dealer noise is symmetric in price, hence (to first order) in spread, but
        ``E[log(s + e)] = log s - Var(e / s) / 2``: the log of a noisy print sits
        below the log of the fair spread by half its relative noise variance. Left
        alone, noisy (short-dated, illiquid) bonds are valued systematically tight,
        a bias the posterior variance knows nothing about."""
        if self.jensen_cap is None:
            return y_raw
        return y_raw + 0.5 * np.minimum(noise_var, self.jensen_cap)

    def obs_variance(
        self,
        h: Hyper,
        obs: Observations,
        s_hat: np.ndarray,
        val_day: int,
        counts: np.ndarray | None = None,
        lam_b: np.ndarray | None = None,
        jumps: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        noise = self.print_noise_variance(h, obs, s_hat, counts, lam_b)
        noise = noise + (h.sig_curve_bp / s_hat) ** 2  # curve-fit error of the print's day
        age = np.maximum(val_day - obs.day, 0).astype(float)
        # prints older than the knot horizon load on the oldest knot: charge the issuer and
        # sector random-walk drift accrued beyond the horizon to the print's variance
        beyond = h.rho_issuer * np.maximum(age - self.ages_I[-1], 0) + h.q_factor * np.maximum(age - self.ages_F[-1], 0)
        var = noise + h.rho_drift * age + beyond
        if jumps is not None:
            var = var + self.jump_bridge_variance(obs, age, *jumps)
        return var

    def jump_excess(self, theta: np.ndarray, h: Hyper) -> tuple[np.ndarray, np.ndarray]:
        """Squared size of the *jump* part of every random-walk increment: the part of
        ``dU^2`` (issuer) / ``dF^2`` (sector) beyond ``c^2`` times its random-walk variance.
        Zero for an ordinary increment; about ``J^2`` for a jump of size ``J``."""
        c2 = (self.rw_robust_c or 3.0) ** 2
        U = theta[self.off_u : self.off_v].reshape(self.nI, self.nKI)
        F = theta[self.off_F :].reshape(self.nS, self.nK)
        ji = np.maximum(np.diff(U, axis=1) ** 2 - c2 / self.iss_base_prec(h), 0.0)
        jf = np.maximum(np.diff(F, axis=1) ** 2 - c2 / self.fac_base_prec(h), 0.0)
        return ji, jf

    def jump_bridge_variance(self, obs: Observations, age: np.ndarray, ji: np.ndarray, jf: np.ndarray) -> np.ndarray:
        """Variance of a print around the chord of a knot gap that holds a jump.

        Between knots a print loads on the straight line joining them. That is
        right for a random walk on average, but a jump of size ``J`` somewhere
        inside the gap puts every print in it off the chord, by ``J (1 - f)``
        before the jump and ``-J f`` after (``f`` = position in the gap). With the
        jump date unknown inside the gap the deviation has variance ``J^2 f (1-f)``.
        Without it the gap's prints, wrong by up to ``J / 2`` yet not quite outliers,
        keep pulling bond and issuer effects for as long as the jump stays inside the
        window (months, because the knots further back are sparse)."""
        i0, _, fi = self._interp(age, self.ages_I)
        out = ji[self.bond_issuer[obs.bond], i0] * fi * (1.0 - fi)
        k0, _, ff = self._interp(age, self.ages_F)
        sec = self.bond_sector[obs.bond]
        ok = sec >= 0
        return out + np.where(ok, jf[np.where(ok, sec, 0), k0] * ff * (1.0 - ff), 0.0)

    # --------------------------------------------------------------------- fit
    def _solve(self, X, y, prec, h, w_iss=None, w_fac=None):
        mu0, lam, logdet_lam = self.prior(h, w_iss, w_fac)
        yt = y - X @ mu0
        XtW = X.T.multiply(prec).tocsr()
        A = (lam + XtW @ X).tocsc()
        b = XtW @ yt
        fac = _Factor(A)
        delta = fac.solve(b)
        quad = float(yt @ (prec * yt) - b @ delta)
        n = len(y)
        lml = -0.5 * (quad + fac.logdet - logdet_lam - np.log(prec).sum() + n * np.log(2 * np.pi))
        return mu0 + delta, fac, lml

    def fit(
        self,
        obs: Observations,
        val_day: int,
        hyper: Hyper | None = None,
        optimize_hyper: bool = False,
        max_hyper_iter: int = 40,
    ) -> Posterior:
        h = hyper or Hyper()
        X = self.design(obs, val_day)
        y_raw = np.log(np.maximum(obs.s_bps, LOG_SPREAD_FLOOR_BPS))
        y = y_raw
        s_hat = np.clip(np.where(obs.s_bps > LOG_SPREAD_FLOOR_BPS, obs.s_bps, 50.0), 5.0, 5000.0)
        w = np.ones(len(obs))
        counts = np.bincount(obs.bond, minlength=self.nB) if len(obs) else np.zeros(self.nB, int)

        wi = wf = None

        lam_b = np.ones(self.nB)  # per-bond print-noise scale (EM, shrunk to 1)
        jumps = None  # squared jump sizes per random-walk increment (variance of prints in that gap)

        def irls(h, s_hat, w, iters):
            nonlocal wi, wf, lam_b, y, jumps
            theta = fac = lml = var = None
            for _ in range(iters):
                var = self.obs_variance(h, obs, s_hat, val_day, counts, lam_b, jumps)
                y = self.jensen_corrected(y_raw, self.print_noise_variance(h, obs, s_hat, counts, lam_b))
                theta, fac, lml = self._solve(X, y, w / var, h, wi, wf)
                if self.rw_robust_c is not None:
                    wi, wf = self.increment_weights(theta, h)
                    jumps = self.jump_excess(theta, h)
                fitted = X @ theta
                z2 = (y - fitted) ** 2 / var
                if self.bond_noise_prior is not None and len(obs):
                    lam_b = self.bond_noise_scale(obs, z2 * lam_b[obs.bond], w, counts)
                w = self.robust_weights(z2)
                s_hat = np.clip(np.exp(fitted), 5.0, 5000.0)
            return theta, fac, lml, s_hat, w, var

        theta, fac, lml, s_hat, w, var = irls(h, s_hat, w, self.irls_iters)
        if optimize_hyper and len(obs) > 50:

            def nll(v):
                hh = Hyper.from_vec(v)
                var_ = self.obs_variance(hh, obs, s_hat, val_day, counts, lam_b, jumps)
                y_ = self.jensen_corrected(y_raw, self.print_noise_variance(hh, obs, s_hat, counts, lam_b))
                try:
                    return -self._solve(X, y_, w / var_, hh, wi, wf)[2]
                except (RuntimeError, np.linalg.LinAlgError):  # pragma: no cover
                    return 1e30

            res = minimize(
                nll,
                h.vec(),
                method="L-BFGS-B",
                bounds=list(zip(Hyper.LOWER, Hyper.UPPER, strict=True)),
                options={"maxiter": max_hyper_iter},
            )
            h = Hyper.from_vec(res.x)
            theta, fac, lml, s_hat, w, var = irls(h, s_hat, w, 2)
        if len(obs):
            resid_z = (y - X @ theta) / np.sqrt(var)
            sig = np.sqrt(var)
        else:
            resid_z = sig = np.zeros(0)
        if self.rw_robust_c is not None and wi is not None:  # final solve consistent with final weights
            theta, fac, lml = self._solve(X, y, w / var, h, wi, wf)
        meta = {
            "w_issuer_increments": wi,
            "w_factor_increments": wf,
            "bond_noise_scale": lam_b,
        }
        return Posterior(theta, fac, h, val_day, len(obs), w, sig, resid_z, float(lml), meta, bond_counts=counts)

    # ----------------------------------------------------------------- predict
    def predict_rows(
        self, post: Posterior, statics: np.ndarray, tenor: np.ndarray, issuer_idx: np.ndarray, bond_idx: np.ndarray
    ) -> dict:
        """Posterior of the *current* log-spread for arbitrary rows.

        ``issuer_idx`` / ``bond_idx`` of -1 denote a new issuer / new bond: the
        corresponding random effect is integrated out (prior variance added).
        """
        n = len(tenor)
        issuer_idx = np.asarray(issuer_idx, int)
        bond_idx = np.asarray(bond_idx, int)
        Xf = self.features.rows(statics, tenor)
        Arow = np.zeros((n, self.P))
        Arow[:, : self.p] = Xf
        known_i = issuer_idx >= 0
        known_b = bond_idx >= 0
        Arow[np.nonzero(known_i)[0], self.off_u + issuer_idx[known_i] * self.nKI] = 1.0
        Arow[np.nonzero(known_b)[0], self.off_v + bond_idx[known_b]] = 1.0
        sec = statics[:, 2].astype(int)
        ok = sec >= 0
        Arow[np.nonzero(ok)[0], self.off_F + sec[ok] * self.nK] = 1.0
        mean = Arow @ post.theta
        Z = post.chol.solve(np.ascontiguousarray(Arow.T)) if n else np.zeros((self.P, 0))
        var = np.maximum((Arow.T * Z).sum(0), 0.0)
        h = post.hyper
        var = var + np.where(known_i, 0.0, h.tau_issuer**2) + np.where(known_b, 0.0, h.tau_bond**2)
        th = post.theta
        g = self.features.groups
        comps = {
            "rating": Xf[:, g["rating"]] @ th[g["rating"]],
            "sector": Xf[:, g["sector"]] @ th[g["sector"]],
            "tenor": Xf[:, g["tenor"]] @ th[g["tenor"]],
            "structure": Xf[:, g["structure"]] @ th[g["structure"]],
            "issuer": np.where(known_i, th[self.off_u + np.maximum(issuer_idx, 0) * self.nKI], 0.0),
            "bond": np.where(known_b, th[self.off_v + np.maximum(bond_idx, 0)], 0.0),
        }
        return {"mean": mean, "var": var, "components": comps}

    def predict_bonds(self, post: Posterior, bond_idx: np.ndarray, tenor: np.ndarray) -> dict:
        bond_idx = np.asarray(bond_idx, int)
        return self.predict_rows(post, self.statics[bond_idx], tenor, self.bond_issuer[bond_idx], bond_idx)

    def sector_factor_path(self, post: Posterior) -> dict[str, np.ndarray]:
        """Posterior mean sector factor at each knot (age 0 == valuation day)."""
        return {
            name: post.theta[self.off_F + s * self.nK : self.off_F + (s + 1) * self.nK].copy()
            for s, name in enumerate(self.sectors)
        }

    def issuer_path(self, post: Posterior, issuer_idx: int) -> np.ndarray:
        o = self.off_u + issuer_idx * self.nKI
        return post.theta[o : o + self.nKI].copy()

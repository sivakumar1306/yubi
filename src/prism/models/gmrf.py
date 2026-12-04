"""Hierarchical latent-Gaussian (GMRF) model for corporate log z-spreads.

Observation model (one row per trade ``i`` of bond ``j`` on business day ``d``)::

    y_i = log s_i = x_j(d)' beta              # rating ladder, sector, tenor, structure
                  + u_issuer(j)(d)            # issuer credit random walk, u(T) ~ N(0, tau_I^2)
                  + v_j                       # bond random effect       ~ N(0, tau_B^2)
                  + F_sector(j)(d)            # sector random-walk factor, F(T) := 0
                  + eps_i

    eps_i ~ Student-t_nu(0, sigma_i^2)
    sigma_i^2 = (sigma_P(size_i) / (DV01_i * s_hat_i))^2   # price noise -> log-spread (delta method)
              + rho * (T - d_i)                            # bond-level idiosyncratic drift since print

The sector factor lives on weekly knots (linear interpolation) with a
random-walk prior; anchoring the knot at the valuation date to zero makes the
static terms the *current* spread level, so stale prints are rolled forward
by the sector's estimated move ("matrix roll-forward", done jointly).

Everything is jointly Gaussian given the Student-t EM weights, so the posterior
is exact: ``A = X'WX + Lambda``, ``theta = mu0 + A^{-1} X'W(y - X mu0)`` via a
sparse symmetric factorisation (P ~ 2.5e3, ~0.5% dense). Hyper-parameters are set by type-II maximum
likelihood (empirical Bayes) using the closed-form marginal likelihood.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.optimize import minimize

from ..bond import RATINGS, Bond

LOG_SPREAD_FLOOR_BPS = 5.0
ANCHOR_PRECISION = 1e8


@dataclass
class Hyper:
    tau_issuer: float = 0.20  # sd of issuer effect (log-spread)
    tau_bond: float = 0.08  # sd of bond effect
    q_factor: float = 4e-5  # daily variance of sector factor
    rho_drift: float = 2e-6  # daily variance of bond idiosyncratic drift
    sig_inst: float = 0.15  # price noise (per 100) institutional prints
    sig_retail: float = 0.35  # price noise retail odd-lot prints
    rho_issuer: float = 1e-5  # daily variance of issuer credit random walk

    NAMES = ("tau_issuer", "tau_bond", "q_factor", "rho_drift", "sig_inst", "sig_retail", "rho_issuer")
    LOWER = np.log([0.01, 0.005, 1e-7, 1e-9, 0.01, 0.01, 1e-8])
    UPPER = np.log([1.5, 0.8, 5e-3, 5e-3, 3.0, 5.0, 5e-3])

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
        g = np.array([b.grade for b in bonds], float)
        logsize = np.log([b.issue_size_cr for b in bonds])
        self.size_mu = float(logsize.mean()) if len(bonds) else 0.0
        self.size_sd = float(logsize.std()) if len(bonds) > 1 and logsize.std() > 0 else 1.0
        self.names = (["intercept", "grade", "grade2"] + [f"rating:{r}" for r in RATINGS]
                      + [f"sector:{s}" for s in self.sectors]
                      + ["logT", "logT2", "grade_x_logT", "secured", "log_size"])
        self.p = len(self.names)
        groups = {"rating": [0, 1, 2] + list(range(3, 3 + self.n_rating)),
                  "sector": list(range(3 + self.n_rating, 3 + self.n_rating + len(self.sectors)))}
        o = 3 + self.n_rating + len(self.sectors)
        groups["tenor"] = [o, o + 1, o + 2]
        groups["structure"] = [o + 3, o + 4]
        self.groups = groups
        # weakly-informative prior (log-spread units): a rough rating ladder
        mu = np.zeros(self.p)
        mu[0], mu[1] = np.log(60.0), 0.25
        sd = np.ones(self.p)
        sd[3:3 + self.n_rating] = 0.15  # rating dummies pooled to smooth ladder
        sd[3 + self.n_rating:o] = 0.30  # sector effects
        sd[o:o + 3] = 1.0
        sd[o + 3:] = 0.5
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
    weights: np.ndarray  # Student-t EM weights per observation (diagnostic)
    sigma_obs: np.ndarray
    resid_z: np.ndarray
    log_marginal: float
    meta: dict = field(default_factory=dict)


def _chain_precision(n: int, step_prec: float, node0_prec: float) -> sparse.csr_matrix:
    """Precision of a random walk x_0 ~ N(0, 1/node0_prec), x_{k+1}-x_k ~ N(0, 1/step_prec)."""
    main = np.full(n, 2.0 * step_prec)
    main[0] = step_prec + node0_prec
    main[-1] = step_prec if n > 1 else node0_prec
    if n == 1:
        main[0] = node0_prec
    off = np.full(n - 1, -step_prec)
    return sparse.diags([off, main, off], [-1, 0, 1], format="csr")


class _Factor:
    """Sparse LU of an SPD matrix with symmetric permutation (no pivoting)."""

    def __init__(self, A: sparse.csc_matrix):
        self.A = A
        self.lu = splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                       options={"SymmetricMode": True})
        self.logdet = float(np.log(np.abs(self.lu.U.diagonal())).sum())

    def solve(self, b: np.ndarray) -> np.ndarray:
        return self.lu.solve(b)

    def __getstate__(self):  # SuperLU objects are not picklable: store A, refactor on load
        return {"A": self.A}

    def __setstate__(self, st):
        self.__init__(st["A"])


class SpreadGMRF:
    def __init__(self, bonds: list[Bond], sectors: tuple[str, ...], knot_spacing: int = 5,
                 n_knots: int = 24, nu: float = 4.0, irls_iters: int = 3,
                 issuer_knot_spacing: int = 10, issuer_knots: int = 12):
        self.bonds = list(bonds)
        self.features = FeatureMap(self.bonds, sectors)
        self.sectors = self.features.sectors
        issuers = sorted({b.issuer_id for b in self.bonds})
        self.issuer_ids = issuers
        self.issuer_index = {k: i for i, k in enumerate(issuers)}
        self.bond_issuer = np.array([self.issuer_index[b.issuer_id] for b in self.bonds], int)
        self.statics = np.array([self.features.static(b) for b in self.bonds], float).reshape(-1, 5)
        self.bond_sector = self.statics[:, 2].astype(int)
        self.K, self.nK, self.nu, self.irls_iters = knot_spacing, n_knots, nu, irls_iters
        self.KI, self.nKI = issuer_knot_spacing, issuer_knots
        self.p = self.features.p
        self.nI, self.nB, self.nS = len(issuers), len(self.bonds), len(self.sectors)
        self.off_u = self.p
        self.off_v = self.off_u + self.nI * self.nKI
        self.off_F = self.off_v + self.nB
        self.P = self.off_F + self.nS * self.nK

    # ------------------------------------------------------------------ design
    @staticmethod
    def _interp(age_days: np.ndarray, spacing: int, n: int):
        x = np.clip(age_days / spacing, 0.0, n - 1)
        k0 = np.floor(x).astype(int)
        frac = x - k0
        return k0, np.minimum(k0 + 1, n - 1), frac

    def design(self, obs: Observations, val_day: int) -> sparse.csr_matrix:
        n = len(obs)
        Xf = self.features.rows(self.statics[obs.bond], obs.tenor)
        age = (val_day - obs.day).astype(float)
        rows = np.arange(n)
        R, C, V = [np.repeat(rows, self.p)], [np.tile(np.arange(self.p), n)], [Xf.ravel()]
        # issuer random walk (dynamic issuer credit)
        i0, i1, fi = self._interp(age, self.KI, self.nKI)
        base = self.off_u + self.bond_issuer[obs.bond] * self.nKI
        R += [rows, rows]; C += [base + i0, base + i1]; V += [1.0 - fi, fi]
        # bond effect
        R.append(rows); C.append(self.off_v + obs.bond); V.append(np.ones(n))
        # sector factor (anchored at valuation day)
        k0, k1, frac = self._interp(age, self.K, self.nK)
        sec = self.bond_sector[obs.bond]
        ok = sec >= 0
        R += [rows[ok], rows[ok]]
        C += [self.off_F + sec[ok] * self.nK + k0[ok], self.off_F + sec[ok] * self.nK + k1[ok]]
        V += [1.0 - frac[ok], frac[ok]]
        return sparse.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(n, self.P))

    def prior(self, h: Hyper) -> tuple[np.ndarray, sparse.csr_matrix, float]:
        """Return (mu0, Lambda sparse, logdet Lambda)."""
        mu0 = np.zeros(self.P)
        mu0[: self.p] = self.features.prior_mu
        beta_prec = 1.0 / self.features.prior_sd**2
        iss_step = 1.0 / (self.KI * h.rho_issuer)
        iss_blk = _chain_precision(self.nKI, iss_step, 1.0 / h.tau_issuer**2)
        f_step = 1.0 / (self.K * h.q_factor)
        f_blk = _chain_precision(self.nK, f_step, ANCHOR_PRECISION)
        lam = sparse.block_diag([
            sparse.diags(beta_prec),
            sparse.kron(sparse.identity(self.nI), iss_blk),
            sparse.identity(self.nB) / h.tau_bond**2,
            sparse.kron(sparse.identity(self.nS), f_blk),
        ], format="csr")
        logdet = float(np.log(beta_prec).sum()
                       + self.nI * (np.log(1.0 / h.tau_issuer**2) + (self.nKI - 1) * np.log(iss_step))
                       + self.nB * np.log(1.0 / h.tau_bond**2)
                       + self.nS * (np.log(ANCHOR_PRECISION) + (self.nK - 1) * np.log(f_step)))
        return mu0, lam, logdet

    @staticmethod
    def obs_variance(h: Hyper, obs: Observations, s_hat: np.ndarray, val_day: int) -> np.ndarray:
        sig_p = np.where(obs.retail, h.sig_retail, h.sig_inst)
        noise = (sig_p / (np.maximum(obs.dv01, 1e-6) * s_hat)) ** 2
        return noise + h.rho_drift * np.maximum(val_day - obs.day, 0)

    # --------------------------------------------------------------------- fit
    def _solve(self, X, y, prec, h):
        mu0, lam, logdet_lam = self.prior(h)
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

    def fit(self, obs: Observations, val_day: int, hyper: Hyper | None = None,
            optimize_hyper: bool = False, max_hyper_iter: int = 40) -> Posterior:
        h = hyper or Hyper()
        X = self.design(obs, val_day)
        y = np.log(np.maximum(obs.s_bps, LOG_SPREAD_FLOOR_BPS))
        s_hat = np.clip(np.where(obs.s_bps > LOG_SPREAD_FLOOR_BPS, obs.s_bps, 50.0), 5.0, 5000.0)
        w = np.ones(len(obs))

        def irls(h, s_hat, w, iters):
            theta = fac = lml = var = None
            for _ in range(iters):
                var = self.obs_variance(h, obs, s_hat, val_day)
                theta, fac, lml = self._solve(X, y, w / var, h)
                fitted = X @ theta
                z2 = (y - fitted) ** 2 / var
                w = (self.nu + 1.0) / (self.nu + z2)
                s_hat = np.clip(np.exp(fitted), 5.0, 5000.0)
            return theta, fac, lml, s_hat, w, var

        theta, fac, lml, s_hat, w, var = irls(h, s_hat, w, self.irls_iters)
        if optimize_hyper and len(obs) > 50:
            def nll(v):
                hh = Hyper.from_vec(v)
                var_ = self.obs_variance(hh, obs, s_hat, val_day)
                try:
                    return -self._solve(X, y, w / var_, hh)[2]
                except (RuntimeError, np.linalg.LinAlgError):  # pragma: no cover
                    return 1e30
            res = minimize(nll, h.vec(), method="L-BFGS-B", bounds=list(zip(Hyper.LOWER, Hyper.UPPER)),
                           options={"maxiter": max_hyper_iter})
            h = Hyper.from_vec(res.x)
            theta, fac, lml, s_hat, w, var = irls(h, s_hat, w, 2)
        if len(obs):
            resid_z = (y - X @ theta) / np.sqrt(var)
            sig = np.sqrt(var)
        else:
            resid_z = sig = np.zeros(0)
        return Posterior(theta, fac, h, val_day, len(obs), w, sig, resid_z, float(lml))

    # ----------------------------------------------------------------- predict
    def predict_rows(self, post: Posterior, statics: np.ndarray, tenor: np.ndarray,
                     issuer_idx: np.ndarray, bond_idx: np.ndarray) -> dict:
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
        return {name: post.theta[self.off_F + s * self.nK: self.off_F + (s + 1) * self.nK].copy()
                for s, name in enumerate(self.sectors)}

    def issuer_path(self, post: Posterior, issuer_idx: int) -> np.ndarray:
        o = self.off_u + issuer_idx * self.nKI
        return post.theta[o:o + self.nKI].copy()

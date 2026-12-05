"""PRISM valuation engine: event-driven orchestration of curve, model and calibration.

Daily cycle (``on_close``), strictly causal - information at day ``d`` only:

1. Fit the risk-free NSS curve to sovereign benchmark quotes.
2. Convert today's prints into z-spreads (vectorised Newton).
3. *Score* today's prints against yesterday's published snapshot and feed the
   realised nonconformity scores to the Mondrian-ACI calibrator.
4. Refit the GMRF posterior on the rolling window (hyper-parameters re-estimated
   by empirical Bayes every ``reopt_every`` days).
5. Publish an immutable :class:`ValuationSnapshot`; the reference swap is
   atomic, so concurrent readers (the API) always see a consistent state.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .bond import Bond
from .calibration.conformal import DEFAULT_LEVELS, MondrianACI
from .calibration.variance import PairVarianceCalibrator
from .curve import NSSCurve, fit_betas, fit_nss
from .models.gmrf import Hyper, Observations, Posterior, SpreadGMRF
from .pricing import BondBook, clean_from_spread, spread_dv01, spread_from_clean

LIQ_GROUPS = ("0-7d", "8-30d", "31-90d", "90d+", "never")
# Published bands are capped at +-Z_CAP predictive sds. ACI may legitimately ask
# for an infinite quantile (a_t <= 0) after a run of misses in a thin group; a
# +-8 sd log-spread band is already "no information" economically, and the cap
# keeps prices finite for downstream risk systems. The ACI state itself is
# updated with the uncapped quantiles, so its long-run guarantee is unaffected
# except on scores beyond 8 sd (counted as misses).
Z_CAP = 8.0
MIN_DAYS_TO_MATURITY = 7


def liquidity_group(days_since: np.ndarray) -> np.ndarray:
    """Map business days since last print (-1 == never) to a Mondrian group id."""
    d = np.asarray(days_since)
    g = np.full(d.shape, 4, int)
    g[(d >= 0) & (d <= 7)] = 0
    g[(d > 7) & (d <= 30)] = 1
    g[(d > 30) & (d <= 90)] = 2
    g[d > 90] = 3
    return g


@dataclass
class EngineConfig:
    robust_c: float = 3.0  # print weights: Gaussian within c sd, redescending influence beyond
    reopt_every: int = 100
    max_hyper_iter: int = 15
    curve_full_refit_every: int = 20
    min_obs_for_reopt: int = 300
    levels: tuple = DEFAULT_LEVELS
    aci_gamma: float = 0.005
    calib_window: int = 2000
    adaptive: bool = True
    mondrian: bool = True
    # Same-day print pairs measure the latent fair-value variance model-free (kappa, always
    # reported). Applying kappa is off by default: pairs exist only for liquid bonds, and a
    # global rescale learned there would also shrink the bands of the illiquid ones.
    fair_var_calibration: bool = False


def one_day_step(h: Hyper) -> float:
    """Variance of one business day of latent diffusion: sector factor + issuer credit + drift."""
    return h.q_factor + h.rho_issuer + h.rho_drift


@dataclass
class ScoredTrades:
    """Realised prints scored against the previous day's snapshot."""

    day: int
    bond: np.ndarray
    group: np.ndarray
    retail: np.ndarray
    y: np.ndarray  # observed log-spread (nan if spread <= 0)
    s_bps: np.ndarray
    clean: np.ndarray
    m: np.ndarray
    sd: np.ndarray
    z: np.ndarray
    q: dict  # level -> array of nested quantiles used
    raw_q: dict


@dataclass(frozen=True)
class ValuationSnapshot:
    day: int
    date: date
    curve: NSSCurve
    post: Posterior
    model: SpreadGMRF
    book: BondBook
    alive: np.ndarray  # bond indices valued
    m: np.ndarray  # posterior mean log-spread (aligned with alive)
    var_fair: np.ndarray
    var_inst: np.ndarray  # executable predictive variance, institutional ticket
    var_retail: np.ndarray
    dv01: np.ndarray
    group: np.ndarray
    days_since: np.ndarray
    components: dict
    quantiles: dict  # group name -> {level: nested z-quantile}
    raw_quantiles: dict
    levels: tuple
    fit_ms: float
    pos: dict = field(default_factory=dict)  # bond idx -> row in alive
    kappa_fair: float = 1.0  # print-pair variance calibration factor applied to var_fair

    # ---------------------------------------------------------------- queries
    def row(self, bond_idx: int) -> int:
        return self.pos[bond_idx]

    def _q(self, group_name: str) -> dict:
        return self.quantiles[group_name] if group_name in self.quantiles else self.quantiles["all"]

    def _render(
        self,
        b: Bond,
        fb,
        m: float,
        var_fair: float,
        var_exec: float,
        dv01: float,
        group_name: str,
        days_since: int,
        comps: dict,
        retail: bool,
    ) -> dict:
        """Shared valuation output for listed bonds and ad-hoc term sheets."""
        s_mid = float(np.exp(m))
        clean = float(clean_from_spread(self.curve, fb, np.array([s_mid]))[0])
        q = self._q(group_name)
        sd_exec = float(np.sqrt(var_exec))
        intervals = {}
        for lv in self.levels:
            s_lo = float(np.exp(m - q[lv] * sd_exec))
            s_hi = float(np.exp(min(m + q[lv] * sd_exec, 12.0)))
            p_hi, p_lo = clean_from_spread(self.curve, fb, np.array([s_lo, s_hi]))
            intervals[str(lv)] = {
                "price_lo": round(float(p_lo), 4),
                "price_hi": round(float(p_hi), 4),
                "spread_lo_bps": round(s_lo, 2),
                "spread_hi_bps": round(s_hi, 2),
                "z_quantile": None if not np.isfinite(q[lv]) else round(float(q[lv]), 4),
            }
        try:
            ytm = b.yield_from_clean(clean, self.date)
        except ValueError:
            ytm = float("nan")
        w90 = intervals["0.9"]["price_hi"] - intervals["0.9"]["price_lo"] if "0.9" in intervals else 0.0
        grade = "A" if w90 < 0.5 else "B" if w90 < 1.5 else "C" if w90 < 3.0 else "D"
        return {
            "bond_id": b.bond_id,
            "issuer_id": b.issuer_id,
            "as_of": self.date.isoformat(),
            "rating": b.rating,
            "sector": b.sector,
            "coupon": b.coupon,
            "maturity": b.maturity.isoformat(),
            "freq": b.freq,
            "day_count": b.day_count.value,
            "clean_price": round(clean, 4),
            "accrued": round(float(fb.accrued[0]), 4),
            "dirty_price": round(clean + float(fb.accrued[0]), 4),
            "ytm": round(ytm, 6),
            "z_spread_bps": round(s_mid, 2),
            "spread_dv01": round(float(dv01), 5),
            "sd_log_spread_fair": round(float(np.sqrt(var_fair)), 5),
            "sd_log_spread_exec": round(sd_exec, 5),
            "liquidity_group": group_name,
            "days_since_last_trade": int(days_since),
            "confidence_grade": grade,
            "intervals": intervals,
            "log_spread_decomposition": {k: round(float(v), 5) for k, v in comps.items()},
            "ticket": "retail" if retail else "institutional",
        }

    def value(self, bond_idx: int, retail: bool = False) -> dict:
        r = self.row(bond_idx)
        fb = self.book.flows(np.array([bond_idx]), self.date)
        var_exec = self.var_retail[r] if retail else self.var_inst[r]
        return self._render(
            self.book.bonds[bond_idx],
            fb,
            float(self.m[r]),
            float(self.var_fair[r]),
            float(var_exec),
            float(self.dv01[r]),
            LIQ_GROUPS[self.group[r]],
            int(self.days_since[r]),
            {k: v[r] for k, v in self.components.items()},
            retail,
        )

    def value_term_sheet(self, b: Bond, retail: bool = False) -> dict:
        """Price an arbitrary (possibly never-issued) bond, e.g. a primary-market deal.

        Known issuers borrow strength from the issuer's posterior credit level;
        unknown issuers integrate the issuer effect out (prior variance)."""
        if b.maturity.toordinal() - self.date.toordinal() <= MIN_DAYS_TO_MATURITY:
            raise ValueError("bond too close to maturity")
        if b.issue_date > self.date:
            b = Bond(**{**{f: getattr(b, f) for f in b.__dataclass_fields__}, "issue_date": self.date})
        model = self.model
        statics = np.array([model.features.static(b)], float)
        tenor = np.array([(b.maturity - self.date).days / 365.0])
        iss = np.array([model.issuer_index.get(b.issuer_id, -1)])
        pr = model.predict_rows(self.post, statics, tenor, iss, np.array([-1]))
        m = float(pr["mean"][0])
        var_fair = self.kappa_fair * (float(pr["var"][0]) + (self.post.hyper.sig_curve_bp / np.exp(m)) ** 2)
        book = BondBook([b])
        fb = book.flows(np.array([0]), self.date)
        dv = float(spread_dv01(self.curve, fb, np.array([np.exp(m)]))[0])
        h = self.post.hyper
        sig = h.sig_retail if retail else h.sig_inst
        lm = float(self.model.liq_multiplier(h, np.array([0]))[0])  # never traded
        var_exec = var_fair + one_day_step(h) + lm * (sig / (dv * np.exp(m))) ** 2
        out = self._render(
            b, fb, m, var_fair, var_exec, dv, "never", -1, {k: v[0] for k, v in pr["components"].items()}, retail
        )
        out["new_issuer"] = bool(iss[0] < 0)
        return out


class ValuationEngine:
    def __init__(
        self,
        bonds: list[Bond],
        gov_bonds: list[Bond],
        sectors: tuple[str, ...],
        config: EngineConfig | None = None,
        hyper: Hyper | None = None,
    ):
        self.cfg = config or EngineConfig()
        self.book = BondBook(bonds)
        self.gbook = BondBook(gov_bonds)
        self.model = SpreadGMRF(bonds, sectors, robust_c=self.cfg.robust_c)
        groups = LIQ_GROUPS if self.cfg.mondrian else ("all",)
        self.var_calib = PairVarianceCalibrator()
        self.calib = MondrianACI(
            groups, self.cfg.levels, self.cfg.calib_window, self.cfg.aci_gamma, adaptive=self.cfg.adaptive
        )
        self.hyper = hyper or Hyper()
        self._hyper_day: int | None = None
        self._obs: list[Observations] = []
        self.last_trade_day = np.full(len(bonds), -1, int)
        self.curves: dict[int, NSSCurve] = {}
        self._snapshot: ValuationSnapshot | None = None
        self.last_ingested: Observations | None = None
        self._lock = threading.Lock()
        self.timings: dict[str, list[float]] = {"curve": [], "ingest": [], "fit": [], "predict": [], "hyper": []}

    @property
    def snapshot(self) -> ValuationSnapshot | None:
        return self._snapshot

    def _group_name(self, gid: np.ndarray) -> np.ndarray:
        if not self.cfg.mondrian:
            return np.array(["all"] * len(gid))
        return np.array([LIQ_GROUPS[i] for i in gid])

    # ----------------------------------------------------------- daily close
    def on_close(
        self,
        day: int,
        dt: date,
        gov_clean: np.ndarray,
        trade_bond: np.ndarray,
        trade_clean: np.ndarray,
        trade_retail: np.ndarray,
        publish: bool = True,
    ) -> tuple[ValuationSnapshot | None, ScoredTrades | None]:
        """Process one market close. ``publish=False`` ingests data only (warm-up / catch-up)."""
        t0 = time.perf_counter()
        prev = self.curves.get(day - 1)
        gfb = self.gbook.flows(np.arange(len(self.gbook.bonds)), dt)
        dirty = np.asarray(gov_clean) + gfb.accrued
        if prev is None or day % self.cfg.curve_full_refit_every == 0:
            curve = fit_nss(gfb.T, gfb.CF, dirty, init=prev)
        else:
            curve = fit_betas(gfb.T, gfb.CF, dirty, prev)
        self.curves[day] = curve
        t1 = time.perf_counter()

        trade_bond = np.asarray(trade_bond, int)
        scored = None
        new_obs = None
        if len(trade_bond):
            fb = self.book.flows(trade_bond, dt)
            s = spread_from_clean(curve, fb, np.asarray(trade_clean, float))
            dv = spread_dv01(curve, fb, np.maximum(s, 1.0))
            tenor = (self.book.maturity_ord[trade_bond] - dt.toordinal()) / 365.0
            new_obs = Observations(
                trade_bond, np.full(len(trade_bond), day), s, dv, np.asarray(trade_retail, bool), tenor
            )
            if self._snapshot is not None:
                scored = self._score(new_obs, np.asarray(trade_clean, float))
            self._obs.append(new_obs)
            self.last_trade_day[trade_bond] = day
        self.last_ingested = new_obs
        t2 = time.perf_counter()
        self.timings["curve"].append(t1 - t0)
        self.timings["ingest"].append(t2 - t1)
        if not publish:
            with self._lock:
                self._snapshot = None
            return None, scored
        snap = self._fit_and_publish(day, dt, curve)
        return snap, scored

    def _score(self, obs: Observations, clean: np.ndarray) -> ScoredTrades:
        snap = self._snapshot
        keep = np.array([b in snap.pos for b in obs.bond], bool)
        rows = np.array([snap.pos[b] for b in obs.bond[keep]], int)
        retail = obs.retail[keep]
        s = obs.s_bps[keep]
        y = np.where(s > 0, np.log(np.maximum(s, 1e-12)), np.nan)
        m = snap.m[rows]
        # one-day-ahead: posterior + factor/drift diffusion + print noise for this ticket size
        var_exec = np.where(retail, snap.var_retail[rows], snap.var_inst[rows])
        sd = np.sqrt(var_exec)
        # kappa is measured always (diagnostic) and applied only with cfg.fair_var_calibration
        step = one_day_step(snap.post.hyper)
        self.var_calib.update(
            snap.day + 1,
            obs.bond[keep],
            y - m,
            snap.var_fair[rows] / snap.kappa_fair,
            var_exec - snap.var_fair[rows] - step,
            step,
            (y - m) / sd,
        )
        z = np.where(np.isfinite(y), np.abs(y - m) / sd, np.inf)
        gid = snap.group[rows]
        gnames = self._group_name(gid)
        q = {lv: np.empty(len(rows)) for lv in self.cfg.levels}
        rq = {lv: np.empty(len(rows)) for lv in self.cfg.levels}
        for i, gname in enumerate(gnames):
            nested, raw = snap.quantiles[gname], snap.raw_quantiles[gname]
            for lv in self.cfg.levels:
                q[lv][i] = nested[lv]
                rq[lv][i] = raw[lv]
            self.calib.update(gname, float(z[i]), raw)
        return ScoredTrades(snap.day + 1, obs.bond[keep], gid, retail, y, s, clean[keep], m, sd, z, q, rq)

    def _window(self, day: int) -> Observations:
        if not self._obs:
            return Observations.empty()
        cat = {
            f: np.concatenate([getattr(o, f) for o in self._obs])
            for f in ("bond", "day", "s_bps", "dv01", "retail", "tenor")
        }
        horizon = self.model.horizon
        recent = cat["day"] >= day - horizon
        # keep each bond's latest print day even if older than the window
        latest = cat["day"] == self.last_trade_day[cat["bond"]]
        keep = recent | latest
        # compact storage: drop anything that can never be used again
        self._obs = [Observations(*(cat[f][keep] for f in ("bond", "day", "s_bps", "dv01", "retail", "tenor")))]
        return self._obs[0]

    @staticmethod
    def hyper_curve(post: Posterior) -> float:
        return post.hyper.sig_curve_bp

    def _fit_and_publish(self, day: int, dt: date, curve: NSSCurve) -> ValuationSnapshot:
        t0 = time.perf_counter()
        obs = self._window(day)
        reopt = len(obs) >= self.cfg.min_obs_for_reopt and (
            self._hyper_day is None or day - self._hyper_day >= self.cfg.reopt_every
        )
        post = self.model.fit(obs, day, self.hyper, optimize_hyper=reopt, max_hyper_iter=self.cfg.max_hyper_iter)
        if reopt:
            self.hyper = post.hyper
            self._hyper_day = day
            self.timings["hyper"].append(time.perf_counter() - t0)
        t1 = time.perf_counter()

        o = dt.toordinal()
        alive = np.nonzero((self.book.issue_ord <= o) & (self.book.maturity_ord - o > MIN_DAYS_TO_MATURITY))[0]
        tenor = (self.book.maturity_ord[alive] - o) / 365.0
        pr = self.model.predict_bonds(post, alive, tenor)
        m = pr["mean"]
        # today's curve-fit error moves the spread-equivalent of today's fair price
        var_fair = pr["var"] + (self.hyper_curve(post) / np.exp(m)) ** 2
        kappa = self.var_calib.kappa if self.cfg.fair_var_calibration else 1.0
        var_fair = kappa * var_fair
        fb = self.book.flows(alive, dt)
        dv = spread_dv01(curve, fb, np.exp(m))
        h = post.hyper
        s_hat = np.exp(m)
        step = one_day_step(h)
        lm = self.model.liq_multiplier(h, post.bond_counts[alive])
        lam_b = post.meta.get("bond_noise_scale")
        if lam_b is not None:
            lm = lm * lam_b[alive]
        var_inst = var_fair + step + lm * (h.sig_inst / (dv * s_hat)) ** 2
        var_retail = var_fair + step + lm * (h.sig_retail / (dv * s_hat)) ** 2
        ds = np.where(self.last_trade_day[alive] >= 0, day - self.last_trade_day[alive], -1)
        gid = liquidity_group(ds)
        quant, raw = {}, {}
        for g in self.calib.groups:
            rq, _ = self.calib.raw_quantiles(g)
            raw[g] = rq
            quant[g] = {lv: min(v, Z_CAP) for lv, v in self.calib.nest(rq).items()}
        t2 = time.perf_counter()
        snap = ValuationSnapshot(
            day,
            dt,
            curve,
            post,
            self.model,
            self.book,
            alive,
            m,
            var_fair,
            var_inst,
            var_retail,
            dv,
            gid,
            ds,
            pr["components"],
            quant,
            raw,
            self.cfg.levels,
            (t2 - t0) * 1e3,
            {int(b): i for i, b in enumerate(alive)},
            kappa,
        )
        with self._lock:
            self._snapshot = snap  # atomic publish
        self.timings["fit"].append(t1 - t0)
        self.timings["predict"].append(t2 - t1)
        return snap

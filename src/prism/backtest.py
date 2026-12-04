"""Walk-forward (strictly out-of-sample) evaluation harness.

For every business day ``d`` the engine publishes a snapshot using information
up to ``d``; every print on ``d+1`` is then scored against it *before* the
engine sees it. Ground truth from the simulator is used only for the
latent fair-value diagnostics and adversarial-print breakdowns.

Competing methods share identical inputs:

* ``last_trade`` - carry the bond's last traded z-spread (desk practice).
* ``matrix``     - 20-day median spread of prints in the same rating x tenor bucket.
* ``prism``      - GMRF posterior + Mondrian-ACI conformal calibration.

Calibration ablation (same predictions, different interval layers) is computed
from the realised scores with shadow calibrators, at zero extra model cost.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from .calibration.conformal import MondrianACI, conformal_quantile
from .calibration.metrics import coverage, crps_gaussian, interval_score, pit_ks
from .engine import LIQ_GROUPS, EngineConfig, ValuationEngine
from .market_sim import SECTORS, SimResult
from .pricing import clean_from_spread, spread_from_clean

TENOR_EDGES = np.array([0, 2, 4, 7, 100.0])


@dataclass
class BacktestResult:
    trades: dict  # column arrays, one row per scored out-of-sample print
    fair: dict  # column arrays, one row per (day, alive bond) latent-truth evaluation
    daily: dict  # per-day series
    summary: dict
    example: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


class _Baselines:
    def __init__(self, sim: SimResult):
        self.n = len(sim.bonds)
        self.grade = np.array([b.grade for b in sim.bonds])
        self.mat = np.array([b.maturity.toordinal() for b in sim.bonds])
        self.last_y = np.full(self.n, np.nan)
        self.hist: deque = deque()
        self.mx: dict = {}
        self.mx_rating: dict = {}
        self.global_med = np.log(150.0)

    def _bucket(self, idx, ordinal):
        ten = (self.mat[idx] - ordinal) / 365.0
        return np.clip(np.searchsorted(TENOR_EDGES, ten, side="right") - 1, 0, len(TENOR_EDGES) - 2)

    def ingest(self, day, ordinal, bond, s_bps):
        ok = s_bps > 0
        y = np.log(np.maximum(s_bps, 1e-9))
        for b, yy, o in zip(bond, y, ok, strict=True):
            if o:
                self.last_y[b] = yy
        if ok.any():
            self.hist.append((day, bond[ok], self._bucket(bond[ok], ordinal), y[ok]))
        while self.hist and self.hist[0][0] < day - 20:
            self.hist.popleft()
        self.mx, self.mx_rating = {}, {}
        if self.hist:
            b = np.concatenate([h[1] for h in self.hist])
            k = np.concatenate([h[2] for h in self.hist])
            yy = np.concatenate([h[3] for h in self.hist])
            g = self.grade[b]
            self.global_med = float(np.median(yy))
            for gg in np.unique(g):
                self.mx_rating[gg] = float(np.median(yy[g == gg]))
                for kk in np.unique(k[g == gg]):
                    sel = (g == gg) & (k == kk)
                    if sel.sum() >= 3:
                        self.mx[(gg, kk)] = float(np.median(yy[sel]))

    def matrix(self, idx, ordinal):
        k = self._bucket(idx, ordinal)
        out = np.empty(len(idx))
        for i, (b, kk) in enumerate(zip(idx, k, strict=True)):
            g = self.grade[b]
            out[i] = self.mx.get((g, kk), self.mx_rating.get(g, self.global_med))
        return out

    def last_trade(self, idx, ordinal):
        lt = self.last_y[idx]
        return np.where(np.isfinite(lt), lt, self.matrix(idx, ordinal))


class _RollingAbsConformal:
    """Global split-conformal on |error| for the baselines (rolling window)."""

    def __init__(self, window=2000):
        self.s: deque = deque(maxlen=window)

    def q(self, level):
        if len(self.s) < 30:
            return 0.25
        return conformal_quantile(np.sort(np.fromiter(self.s, float)), 1 - level)

    def update(self, errs):
        self.s.extend(np.asarray(errs, float).tolist())


def run_backtest(
    sim: SimResult,
    cfg: EngineConfig | None = None,
    start_day: int = 60,
    eval_from: int | None = None,
    example_bond: int | None = None,
    progress: bool = False,
) -> BacktestResult:
    cfg = cfg or EngineConfig()
    eng = ValuationEngine(sim.bonds, sim.gov_bonds, SECTORS, cfg)
    base = _Baselines(sim)
    lv = cfg.levels
    # shadow calibrators for the ablation (fed identical scores)
    shadow = {
        "gaussian": None,
        "split_global": MondrianACI(("all",), lv, cfg.calib_window, adaptive=False),
        "mondrian": MondrianACI(LIQ_GROUPS, lv, cfg.calib_window, adaptive=False),
        "mondrian_aci": eng.calib,
    }
    rc = {"last_trade": _RollingAbsConformal(cfg.calib_window), "matrix": _RollingAbsConformal(cfg.calib_window)}
    tr = sim.trades
    by_day = [np.nonzero(tr.day == d)[0] for d in range(len(sim.dates))]
    T: dict[str, list] = {
        k: []
        for k in (
            "day",
            "bond",
            "group",
            "retail",
            "flag",
            "clean",
            "fair_clean",
            "y",
            "y_true",
            "m",
            "sd",
            "z",
            "mid_px",
            "lt_px",
            "mx_px",
            "lt_y",
            "mx_y",
            "lt_lo",
            "lt_hi",
            "mx_lo",
            "mx_hi",
            *[f"lo_{lev}" for lev in lv],
            *[f"hi_{lev}" for lev in lv],
            *[f"abl_{a}_{lev}" for a in shadow for lev in lv],
        )
    }
    F: dict[str, list] = {
        k: []
        for k in (
            "day",
            "bond",
            "group",
            "err_log",
            "sd_fair",
            "lt_err_log",
            "mx_err_log",
            "px_err",
            "lt_px_err",
            "mx_px_err",
        )
    }
    daily: dict[str, list] = {k: [] for k in ("day", "n_obs", "fit_ms", "cov90", "n_scored")}
    example = {"day": [], "m": [], "sd": [], "truth": [], "trades_day": [], "trades_y": []}
    if example_bond is None:
        cnt = np.bincount(tr.bond, minlength=len(sim.bonds))
        shock_sec = set(sim.config.shock_sectors)
        cands = [
            j
            for j, b in enumerate(sim.bonds)
            if b.sector in shock_sec and 3 <= cnt[j] <= 10 and sim.alive(len(sim.dates) - 1)[j] and sim.alive(0)[j]
        ]
        example_bond = cands[0] if cands else int(np.argmax(cnt))
    eval_from = start_day + 20 if eval_from is None else eval_from
    t_start = time.perf_counter()
    snap = None
    for d, dt in enumerate(sim.dates):
        ix = by_day[d]
        if d < start_day:  # warm-up: ingest prints but don't score
            eng.on_close(
                d, dt, sim.gov_clean[d], tr.bond[ix], tr.clean[ix], tr.retail[ix], publish=(d == start_day - 1)
            )
            if eng.last_ingested is not None and len(ix):
                base.ingest(d, dt.toordinal(), eng.last_ingested.bond, eng.last_ingested.s_bps)
            continue
        o = dt.toordinal()
        prev_snap = eng.snapshot
        # baseline predictions for today's prints use yesterday's state
        lt_pred = base.last_trade(tr.bond[ix], o) if len(ix) else np.zeros(0)
        mx_pred = base.matrix(tr.bond[ix], o) if len(ix) else np.zeros(0)
        # shadow quantiles issued before update
        snap, sc = eng.on_close(d, dt, sim.gov_clean[d], tr.bond[ix], tr.clean[ix], tr.retail[ix])
        if eng.last_ingested is not None and len(ix):
            base.ingest(d, o, eng.last_ingested.bond, eng.last_ingested.s_bps)

        if sc is not None and len(sc.bond):
            keep = np.array([b in prev_snap.pos for b in tr.bond[ix]], bool)
            tix = ix[keep]
            lt_y, mx_y = lt_pred[keep], mx_pred[keep]
            fb = eng.book.flows(sc.bond, dt)
            curve = eng.curves[d]

            def px(logs, curve=curve, fb=fb):
                return clean_from_spread(curve, fb, np.exp(np.minimum(logs, 12.0)))

            gnames = [LIQ_GROUPS[g] for g in sc.group]
            # the gaussian and mondrian_aci layers are scored directly below
            for name in ("split_global", "mondrian"):
                cal = shadow[name]
                for i in range(len(sc.bond)):
                    g = "all" if name == "split_global" else gnames[i]
                    rq, _ = cal.raw_quantiles(g)
                    nq = cal.nest(rq)
                    for lev in lv:
                        T[f"abl_{name}_{lev}"].append(float(sc.z[i] <= nq[lev]))
                    cal.update(g, float(sc.z[i]), rq)
            for lev in lv:
                T[f"abl_gaussian_{lev}"].extend((sc.z <= norm.ppf(0.5 + lev / 2)).astype(float).tolist())
                T[f"abl_mondrian_aci_{lev}"].extend((sc.z <= sc.q[lev]).astype(float).tolist())
                T[f"lo_{lev}"].extend(px(sc.m + sc.q[lev] * sc.sd).tolist())
                T[f"hi_{lev}"].extend(px(sc.m - sc.q[lev] * sc.sd).tolist())
            y_true = np.log(sim.true_spread[d, sc.bond])
            for name, pred, lo_k, hi_k in (("last_trade", lt_y, "lt_lo", "lt_hi"), ("matrix", mx_y, "mx_lo", "mx_hi")):
                qq = rc[name].q(0.9)
                T[lo_k].extend(px(pred + qq).tolist())
                T[hi_k].extend(px(pred - qq).tolist())
                err = np.where(np.isfinite(sc.y), np.abs(sc.y - pred), np.inf)
                rc[name].update(err)
            T["day"].extend([d] * len(sc.bond))
            T["bond"].extend(sc.bond.tolist())
            T["group"].extend(sc.group.tolist())
            T["retail"].extend(sc.retail.tolist())
            T["flag"].extend(tr.flag[tix].tolist())
            T["clean"].extend(sc.clean.tolist())
            T["fair_clean"].extend(sim.fair_clean[d, sc.bond].tolist())
            T["y"].extend(sc.y.tolist())
            T["y_true"].extend(y_true.tolist())
            T["m"].extend(sc.m.tolist())
            T["sd"].extend(sc.sd.tolist())
            T["z"].extend(sc.z.tolist())
            T["mid_px"].extend(px(sc.m).tolist())
            T["lt_px"].extend(px(lt_y).tolist())
            T["mx_px"].extend(px(mx_y).tolist())
            T["lt_y"].extend(lt_y.tolist())
            T["mx_y"].extend(mx_y.tolist())
            daily["cov90"].append(float(np.mean(sc.z <= sc.q[0.9])) if 0.9 in sc.q else np.nan)
            daily["n_scored"].append(len(sc.bond))
        else:
            daily["cov90"].append(np.nan)
            daily["n_scored"].append(0)
        daily["day"].append(d)
        daily["n_obs"].append(snap.post.n_obs)
        daily["fit_ms"].append(snap.fit_ms)

        # ---------------------------------------------- latent fair-value eval
        al = snap.alive
        truth = np.log(sim.true_spread[d, al])
        ok = np.isfinite(truth)
        al_ok = al[ok]
        lt_all = base.last_trade(al_ok, o)
        mx_all = base.matrix(al_ok, o)
        fbA = eng.book.flows(al_ok, dt)
        p_m = clean_from_spread(snap.curve, fbA, np.exp(snap.m[ok]))
        p_lt = clean_from_spread(snap.curve, fbA, np.exp(lt_all))
        p_mx = clean_from_spread(snap.curve, fbA, np.exp(mx_all))
        fair = sim.fair_clean[d, al_ok]
        # Latent truth measured against the ENGINE's curve: the model's spreads are
        # relative to the fitted G-Sec curve, so comparing with spreads relative to the
        # simulator's true curve would score curve-extrapolation error as model error.
        # This is exactly equivalent to scoring the band in price space.
        truth_eng = np.log(np.maximum(spread_from_clean(snap.curve, fbA, fair), 1e-3))
        truth = truth.copy()
        truth[ok] = truth_eng
        F["day"].extend([d] * len(al_ok))
        F["bond"].extend(al_ok.tolist())
        F["group"].extend(snap.group[ok].tolist())
        F["err_log"].extend((snap.m[ok] - truth[ok]).tolist())
        F["sd_fair"].extend(np.sqrt(snap.var_fair[ok]).tolist())
        F["lt_err_log"].extend((lt_all - truth[ok]).tolist())
        F["mx_err_log"].extend((mx_all - truth[ok]).tolist())
        F["px_err"].extend((p_m - fair).tolist())
        F["lt_px_err"].extend((p_lt - fair).tolist())
        F["mx_px_err"].extend((p_mx - fair).tolist())
        if example_bond in snap.pos:
            r = snap.pos[example_bond]
            example["day"].append(d)
            example["m"].append(float(snap.m[r]))
            example["sd"].append(float(np.sqrt(snap.var_inst[r])))
            example["truth"].append(
                float(truth[np.searchsorted(al, example_bond)])
                if example_bond in set(al_ok.tolist())
                else float(np.log(sim.true_spread[d, example_bond]))
            )
            q90 = snap.quantiles[LIQ_GROUPS[snap.group[r]]].get(0.9, 1.645) if snap.quantiles else 1.645
            example.setdefault("q90", []).append(float(q90))
        if progress and d % 25 == 0:
            print(
                f"  day {d:4d}  obs={snap.post.n_obs:6d}  fit={snap.fit_ms:7.1f} ms  "
                f"elapsed={time.perf_counter() - t_start:6.1f}s",
                flush=True,
            )
    ex_tr = tr.bond == example_bond
    ex_y = []
    for di, px_ in zip(tr.day[ex_tr], tr.clean[ex_tr], strict=True):
        ex_y.append((int(di), float(px_)))
    example["bond"] = int(example_bond)
    example["bond_id"] = sim.bonds[example_bond].bond_id
    example["trades"] = ex_y
    trades = {k: np.asarray(v) for k, v in T.items()}
    fairs = {k: np.asarray(v) for k, v in F.items()}
    dailys = {k: np.asarray(v, float) for k, v in daily.items()}
    res = BacktestResult(trades, fairs, dailys, {}, example, {k: np.asarray(v) for k, v in eng.timings.items()})
    res.summary = summarize(res, sim, eng, eval_from, lv)
    res.engine = eng
    return res


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (coverage of n prints)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(c - h), float(c + h)


def _grp_stats(mask_fn, arr_groups):
    return {LIQ_GROUPS[g]: mask_fn(arr_groups == g) for g in range(len(LIQ_GROUPS))}


def summarize(res: BacktestResult, sim: SimResult, eng: ValuationEngine, eval_from: int, levels) -> dict:
    t, f = res.trades, res.fair
    ev = t["day"] >= eval_from
    clean = t["clean"][ev]
    out: dict = {
        "n_scored_prints": int(ev.sum()),
        "eval_from_day": int(eval_from),
        "n_bonds": len(sim.bonds),
        "n_issuers": sim.config.n_issuers,
        "n_prints_total": len(sim.trades),
    }
    # ---------------------------------------------------- executable (observable)
    cov = {}
    for lv in levels:
        lo, hi = t[f"lo_{lv}"][ev], t[f"hi_{lv}"][ev]
        cov[str(lv)] = {
            "coverage": coverage(clean, lo, hi),
            "mean_width_px": float(np.mean(hi - lo)),
            "median_width_px": float(np.median(hi - lo)),
            "interval_score": interval_score(clean, lo, hi, 1 - lv),
        }
    out["prism_exec"] = cov
    meth = {}
    for name, mid, lo, hi, ylog in (
        ("prism", "mid_px", "lo_0.9", "hi_0.9", "m"),
        ("last_trade", "lt_px", "lt_lo", "lt_hi", "lt_y"),
        ("matrix", "mx_px", "mx_lo", "mx_hi", "mx_y"),
    ):
        ok_y = np.isfinite(t["y"][ev])
        meth[name] = {
            "mae_px": float(np.mean(np.abs(t[mid][ev] - clean))),
            "median_ae_px": float(np.median(np.abs(t[mid][ev] - clean))),
            "mae_spread_bps": float(np.mean(np.abs(np.exp(t[ylog][ev][ok_y]) - np.exp(t["y"][ev][ok_y])))),
            "cov90": coverage(clean, t[lo][ev], t[hi][ev]),
            "width90_px": float(np.mean(t[hi][ev] - t[lo][ev])),
            "interval_score90": interval_score(clean, t[lo][ev], t[hi][ev], 0.1),
        }
    out["exec_comparison"] = meth
    g = t["group"][ev]
    out["exec_by_group"] = {}
    for gi, gname in enumerate(LIQ_GROUPS):
        sel = g == gi
        if sel.sum() == 0:
            continue
        hit = (clean[sel] >= t["lo_0.9"][ev][sel]) & (clean[sel] <= t["hi_0.9"][ev][sel])
        lo_ci, hi_ci = wilson(int(hit.sum()), int(sel.sum()))
        out["exec_by_group"][gname] = {
            "n": int(sel.sum()),
            "prism_cov90_ci95": [lo_ci, hi_ci],
            "prism_cov90": coverage(clean[sel], t["lo_0.9"][ev][sel], t["hi_0.9"][ev][sel]),
            "prism_width90": float(np.mean(t["hi_0.9"][ev][sel] - t["lo_0.9"][ev][sel])),
            "prism_mae_px": float(np.mean(np.abs(t["mid_px"][ev][sel] - clean[sel]))),
            "lt_cov90": coverage(clean[sel], t["lt_lo"][ev][sel], t["lt_hi"][ev][sel]),
            "lt_mae_px": float(np.mean(np.abs(t["lt_px"][ev][sel] - clean[sel]))),
            "mx_cov90": coverage(clean[sel], t["mx_lo"][ev][sel], t["mx_hi"][ev][sel]),
            "mx_mae_px": float(np.mean(np.abs(t["mx_px"][ev][sel] - clean[sel]))),
        }
    # ----------------------------------------------------------- ablation
    abl = {}
    for a in ("gaussian", "split_global", "mondrian", "mondrian_aci"):
        row = {}
        for lv in levels:
            v = t[f"abl_{a}_{lv}"][ev]
            row[str(lv)] = float(np.mean(v))
        worst = []
        for gi in range(len(LIQ_GROUPS)):
            sel = g == gi
            if sel.sum() >= 30:
                worst.append(abs(float(np.mean(t[f"abl_{a}_0.9"][ev][sel])) - 0.9))
        row["worst_group_abs_gap90"] = max(worst) if worst else None
        abl[a] = row
    out["calibration_ablation"] = abl
    # shock window
    sd = sim.config.shock_day
    if sd is not None:
        post = ev & (t["day"] >= sd) & (t["day"] < sd + 30)
        out["shock_window_cov90"] = {a: float(np.mean(t[f"abl_{a}_0.9"][post])) for a in abl} if post.any() else {}
        out["shock_window_n"] = int(post.sum())
    # adversarial prints
    bad = ev & (t["flag"] > 0)
    out["adversarial_prints"] = {"n": int(bad.sum())}
    if bad.any():
        out["adversarial_prints"]["outside_prism_95_band"] = float(
            np.mean((t["clean"][bad] < t["lo_0.95"][bad]) | (t["clean"][bad] > t["hi_0.95"][bad]))
        )
    # PIT / CRPS on log spread for clean, finite prints
    okp = ev & np.isfinite(t["y"]) & (t["flag"] == 0)
    u, ks = pit_ks(t["y"][okp], t["m"][okp], t["sd"][okp])
    out["pit_ks_stat"] = ks
    out["crps_log_spread"] = crps_gaussian(t["y"][okp], t["m"][okp], t["sd"][okp])
    # ------------------------------------------------ latent fair value (sim only)
    fe = f["day"] >= eval_from
    fv = {}
    for name, col, pcol in (
        ("prism", "err_log", "px_err"),
        ("last_trade", "lt_err_log", "lt_px_err"),
        ("matrix", "mx_err_log", "mx_px_err"),
    ):
        fv[name] = {
            "mae_log_spread": float(np.mean(np.abs(f[col][fe]))),
            "mae_px": float(np.mean(np.abs(f[pcol][fe]))),
            "rmse_px": float(np.sqrt(np.mean(f[pcol][fe] ** 2))),
        }
    fv["prism"]["bayes_cov90"] = float(np.mean(np.abs(f["err_log"][fe]) <= 1.645 * f["sd_fair"][fe]))
    zr = np.abs(f["err_log"][fe]) / f["sd_fair"][fe]
    fv["prism"]["bayes_coverage"] = {str(lv): float(np.mean(zr <= norm.ppf(0.5 + lv / 2))) for lv in levels}
    fv["prism"]["mean_sq_std_error"] = float(np.mean(zr**2))
    fv["by_group"] = {}
    for gi, gname in enumerate(LIQ_GROUPS):
        sel = fe & (f["group"] == gi)
        if sel.sum():
            fv["by_group"][gname] = {
                "n": int(sel.sum()),
                "prism_mae_px": float(np.mean(np.abs(f["px_err"][sel]))),
                "lt_mae_px": float(np.mean(np.abs(f["lt_px_err"][sel]))),
                "mx_mae_px": float(np.mean(np.abs(f["mx_px_err"][sel]))),
                "bayes_cov90": float(np.mean(np.abs(f["err_log"][sel]) <= 1.645 * f["sd_fair"][sel])),
            }
    out["fair_value"] = fv
    tm = res.timings
    out["latency_ms"] = {
        "daily_fit_p50": float(np.percentile(tm["fit"], 50) * 1e3),
        "daily_fit_p95": float(np.percentile(tm["fit"], 95) * 1e3),
        "predict_all_p50": float(np.percentile(tm["predict"], 50) * 1e3),
        "curve_fit_p50": float(np.percentile(tm["curve"], 50) * 1e3),
        "hyper_eb_mean": float(np.mean(tm["hyper"]) * 1e3) if len(tm["hyper"]) else None,
    }
    out["hyper_final"] = eng.hyper.as_dict()
    out["fair_variance_calibration"] = {"kappa_final": eng.var_calib.kappa, "pairs_used": eng.var_calib.n_pairs_total}
    out["calibrator"] = eng.calib.summary()
    return out

"""Multi-seed robustness study: the same pipeline on independent simulated markets.

    python -m prism robustness --seeds 1 2 3 4 5 6 --out artifacts

Each seed draws a new universe (issuers, bonds, liquidity, noise, adversarial prints)
and a new shock date, so the headline metrics are reported as mean +- sd across
markets rather than for one lucky draw.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

KEYS = {
    "exec_mae_px": ("exec_comparison", "prism", "mae_px"),
    "lt_exec_mae_px": ("exec_comparison", "last_trade", "mae_px"),
    "fair_mae_px": ("fair_value", "prism", "mae_px"),
    "lt_fair_mae_px": ("fair_value", "last_trade", "mae_px"),
    "mx_fair_mae_px": ("fair_value", "matrix", "mae_px"),
    "cov50": ("prism_exec", "0.5", "coverage"),
    "cov80": ("prism_exec", "0.8", "coverage"),
    "cov90": ("prism_exec", "0.9", "coverage"),
    "cov95": ("prism_exec", "0.95", "coverage"),
    "width90_px": ("exec_comparison", "prism", "width90_px"),
    "is90": ("exec_comparison", "prism", "interval_score90"),
    "lt_is90": ("exec_comparison", "last_trade", "interval_score90"),
    "worst_group_gap90": ("calibration_ablation", "mondrian_aci", "worst_group_abs_gap90"),
    "worst_group_gap90_global": ("calibration_ablation", "split_global", "worst_group_abs_gap90"),
    "shock_cov90": ("shock_window_cov90", "mondrian_aci"),
    "shock_cov90_model_only": ("shock_window_cov90", "gaussian"),
    "bayes_fair_cov90": ("fair_value", "prism", "bayes_cov90"),
}


def _get(d, path):
    for k in path:
        d = d[k]
    return d


def one_seed(seed: int, days: int = 260, issuers: int = 110) -> dict:
    from .backtest import run_backtest
    from .market_sim import SimConfig, simulate

    rng = np.random.default_rng(seed + 1000)
    shock = int(days * rng.uniform(0.6, 0.8))
    t0 = time.perf_counter()
    sim = simulate(SimConfig(seed=seed, n_issuers=issuers, n_days=days, shock_day=shock))
    res = run_backtest(sim, start_day=60)
    out = {k: float(_get(res.summary, p)) for k, p in KEYS.items()}
    out.update(
        seed=seed,
        shock_day=shock,
        n_bonds=len(sim.bonds),
        n_scored=res.summary["n_scored_prints"],
        runtime_s=time.perf_counter() - t0,
    )
    return out


def run(seeds, out_dir="artifacts", workers: int = 2) -> dict:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one_seed, seeds))
    agg = {
        k: {
            "mean": float(np.mean([r[k] for r in rows])),
            "sd": float(np.std([r[k] for r in rows], ddof=1)),
            "min": float(np.min([r[k] for r in rows])),
            "max": float(np.max([r[k] for r in rows])),
        }
        for k in KEYS
    }
    res = {"seeds": list(seeds), "per_seed": rows, "aggregate": agg}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "robustness.json").write_text(json.dumps(res, indent=2))
    return res

"""Command line entry point.

python -m prism run    [--out artifacts] [--seed 7] [--days 260] [--issuers 110]
python -m prism bench  [--n 20000]
python -m prism robustness [--seeds 1 2 3 4 5 6]
python -m prism serve  [--artifacts artifacts] [--port 8000]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def bench(n: int = 20000, seed: int = 0) -> dict:
    """Pricing-kernel microbenchmarks (vectorised vs scalar reference)."""
    from .bond import Bond
    from .curve import NSSCurve
    from .daycount import DayCount
    from .pricing import BondBook, clean_from_spread, spread_from_clean

    rng = np.random.default_rng(seed)
    settle = date(2026, 3, 16)
    bonds = []
    for i in range(n):
        mat = date(2027 + int(rng.integers(0, 15)), int(rng.integers(1, 13)), int(rng.integers(1, 29)))
        bonds.append(
            Bond(
                f"B{i}",
                "I",
                date(2024, 1, 15),
                mat,
                float(rng.uniform(0.06, 0.11)),
                int(rng.choice([1, 2, 4])),
                list(DayCount)[int(rng.integers(0, 5))],
            )
        )
    curve = NSSCurve(0.07, -0.006, -0.005, 0.003, 1.8, 6.0)
    t0 = time.perf_counter()
    book = BondBook(bonds)
    t_build = time.perf_counter() - t0
    idx = np.arange(n)
    fb = book.flows(idx, settle)  # warms accrued cache
    s = rng.uniform(30, 600, n)
    reps = 5
    t0 = time.perf_counter()
    for _ in range(reps):
        fb = book.flows(idx, settle)
        px = clean_from_spread(curve, fb, s)
    t_price = (time.perf_counter() - t0) / reps
    t0 = time.perf_counter()
    s_back = spread_from_clean(curve, fb, px)
    t_solve = time.perf_counter() - t0
    m = 300
    t0 = time.perf_counter()
    for b, p in zip(bonds[:m], px[:m], strict=True):
        b.yield_from_clean(float(p), settle)
    t_ytm = (time.perf_counter() - t0) / m
    return {
        "n_bonds": n,
        "book_build_s": t_build,
        "price_throughput_bonds_per_s": n / t_price,
        "zspread_solve_throughput_bonds_per_s": n / t_solve,
        "zspread_roundtrip_max_abs_err_bps": float(np.max(np.abs(s_back - s))),
        "scalar_ytm_solve_us": t_ytm * 1e6,
    }


def cmd_run(a) -> int:
    from .backtest import run_backtest
    from .engine import EngineConfig
    from .market_sim import SimConfig, simulate
    from .report import render_html

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[1/5] simulating market  seed={a.seed} issuers={a.issuers} days={a.days}", flush=True)
    shock = int(a.days * 0.72) if a.shock else None
    sim = simulate(SimConfig(seed=a.seed, n_issuers=a.issuers, n_days=a.days, shock_day=shock))
    print(
        f"      {len(sim.bonds)} bonds, {len(sim.trades)} prints, "
        f"{int((np.bincount(sim.trades.bond, minlength=len(sim.bonds)) == 0).sum())} never trade",
        flush=True,
    )
    print("[2/5] walk-forward backtest (strictly causal, daily refit)", flush=True)
    res = run_backtest(sim, EngineConfig(), start_day=a.warmup, progress=True)
    print("[3/5] pricing-kernel benchmarks", flush=True)
    res.summary["benchmarks"] = bench(a.bench_n)
    runtime = time.perf_counter() - t0
    res.summary["runtime_s"] = runtime
    rob = out / "robustness.json"  # produced by `python -m prism robustness`; folded into the report if present
    if rob.exists():
        res.summary["robustness"] = json.loads(rob.read_text())
    res.summary["environment"] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "seed": a.seed,
        "days": a.days,
        "issuers": a.issuers,
        "warmup": a.warmup,
        "shock_day": shock,
    }
    print("[4/5] writing report + snapshot", flush=True)
    (out / "summary.json").write_text(json.dumps(res.summary, indent=2, default=_json_default))
    (out / "report.html").write_text(render_html(res, sim, runtime))
    with open(out / "snapshot.pkl", "wb") as fh:
        pickle.dump(res.engine.snapshot, fh, protocol=pickle.HIGHEST_PROTOCOL)
    s = res.summary
    ec, fv = s["exec_comparison"], s["fair_value"]
    print("[5/5] headline results", flush=True)
    print(f"  out-of-sample prints scored  : {s['n_scored_prints']}")
    for k in ("prism", "last_trade", "matrix"):
        print(
            f"  {k:<11} exec MAE {ec[k]['mae_px']:.3f} px | fair MAE {fv[k]['mae_px']:.3f} px | "
            f"cov90 {ec[k]['cov90']:.3f} | width90 {ec[k]['width90_px']:.2f} | IS90 {ec[k]['interval_score90']:.2f}"
        )
    cov = s["prism_exec"]
    print("  PRISM coverage by level     : " + ", ".join(f"{k}->{v['coverage']:.3f}" for k, v in cov.items()))
    print(
        "  worst liquidity-group gap@90: "
        f"{s['calibration_ablation']['mondrian_aci']['worst_group_abs_gap90']:.3f} "
        f"(global split conformal: {s['calibration_ablation']['split_global']['worst_group_abs_gap90']:.3f})"
    )
    b = s["benchmarks"]
    print(
        f"  pricing throughput          : {b['price_throughput_bonds_per_s']:,.0f} bonds/s; "
        f"z-spread solve {b['zspread_solve_throughput_bonds_per_s']:,.0f} bonds/s"
    )
    lat = s["latency_ms"]
    print(f"  daily refit latency p50/p95 : {lat['daily_fit_p50']:.0f}/{lat['daily_fit_p95']:.0f} ms")
    print(f"  total runtime               : {runtime:.1f}s  ->  {out / 'report.html'}")
    return 0


def cmd_bench(a) -> int:
    print(json.dumps(bench(a.n), indent=2))
    return 0


def cmd_serve(a) -> int:
    import uvicorn

    from .api import load_app

    uvicorn.run(load_app(a.artifacts), host=a.host, port=a.port, log_level="info")
    return 0


def cmd_robustness(a) -> int:
    from .robustness import run

    res = run(a.seeds, a.out, a.workers)
    for k, v in res["aggregate"].items():
        print(f"  {k:<26} {v['mean']:.4f} +- {v['sd']:.4f}   [{v['min']:.4f}, {v['max']:.4f}]")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="prism", description="Illiquid bond valuation with calibrated uncertainty")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="simulate -> walk-forward backtest -> report")
    r.add_argument("--out", default="artifacts")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--days", type=int, default=260)
    r.add_argument("--issuers", type=int, default=110)
    r.add_argument("--warmup", type=int, default=60)
    r.add_argument("--no-shock", dest="shock", action="store_false")
    r.add_argument("--bench-n", type=int, default=20000)
    r.set_defaults(fn=cmd_run)
    b = sub.add_parser("bench", help="pricing kernel microbenchmarks")
    b.add_argument("--n", type=int, default=20000)
    b.set_defaults(fn=cmd_bench)
    rb = sub.add_parser("robustness", help="multi-seed robustness study (independent markets)")
    rb.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    rb.add_argument("--out", default="artifacts")
    rb.add_argument("--workers", type=int, default=2)
    rb.set_defaults(fn=cmd_robustness)
    s = sub.add_parser("serve", help="REST API + dashboard over the latest snapshot")
    s.add_argument("--artifacts", default="artifacts")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())

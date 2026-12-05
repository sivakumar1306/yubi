"""End-to-end system invariants on a small simulated market (out-of-sample)."""

import pickle
import threading
from datetime import date
from itertools import pairwise

import numpy as np
import pytest
from fastapi.testclient import TestClient

from prism.api import create_app
from prism.backtest import run_backtest
from prism.bond import Bond
from prism.engine import LIQ_GROUPS, EngineConfig, ValuationEngine, liquidity_group
from prism.market_sim import SECTORS, SimConfig, simulate


@pytest.fixture(scope="module")
def bt():
    sim = simulate(SimConfig(seed=11, n_issuers=45, n_days=150, shock_day=110))
    res = run_backtest(sim, EngineConfig(reopt_every=60), start_day=40, eval_from=55)
    return sim, res


def test_coverage_matches_nominal_out_of_sample(bt):
    _, res = bt
    s = res.summary
    for lv, v in s["prism_exec"].items():
        assert abs(v["coverage"] - float(lv)) < 0.04, (lv, v)


def test_intervals_nested_and_contain_point(bt):
    _, res = bt
    t = res.trades
    lv = ("0.5", "0.8", "0.9", "0.95")
    for a, b in pairwise(lv):
        assert np.all(t[f"lo_{b}"] <= t[f"lo_{a}"] + 1e-9)
        assert np.all(t[f"hi_{b}"] >= t[f"hi_{a}"] - 1e-9)
    assert np.all((t["lo_0.5"] <= t["mid_px"] + 1e-9) & (t["mid_px"] <= t["hi_0.5"] + 1e-9))
    assert np.all(np.isfinite(t["mid_px"])) and np.all(t["mid_px"] > 0)


def test_beats_desk_baselines_on_latent_fair_value(bt):
    _, res = bt
    fv = res.summary["fair_value"]
    assert fv["prism"]["mae_px"] < 0.7 * fv["last_trade"]["mae_px"]
    assert fv["prism"]["mae_px"] < 0.5 * fv["matrix"]["mae_px"]
    ec = res.summary["exec_comparison"]
    assert ec["prism"]["interval_score90"] < ec["last_trade"]["interval_score90"]


def test_adversarial_prints_flagged(bt):
    _, res = bt
    adv = res.summary["adversarial_prints"]
    if adv["n"] >= 5:
        assert adv["outside_prism_95_band"] > 0.6


def test_strict_causality_scores_use_previous_snapshot():
    """A print on day d must never influence the prediction it is scored against."""
    sim = simulate(SimConfig(seed=3, n_issuers=15, n_days=40, shock_day=None))
    eng = ValuationEngine(sim.bonds, sim.gov_bonds, SECTORS, EngineConfig())
    tr = sim.trades
    for d in range(30):
        ix = tr.day == d
        eng.on_close(d, sim.dates[d], sim.gov_clean[d], tr.bond[ix], tr.clean[ix], tr.retail[ix])
    prev = eng.snapshot
    ix = tr.day == 30
    _, sc = eng.on_close(30, sim.dates[30], sim.gov_clean[30], tr.bond[ix], tr.clean[ix] * 0.5, tr.retail[ix])
    if sc is not None and len(sc.bond):
        np.testing.assert_allclose(sc.m, prev.m[[prev.pos[b] for b in sc.bond]])


def test_matured_and_unissued_bonds_not_valued():
    sim = simulate(SimConfig(seed=5, n_issuers=30, n_days=60, shock_day=None))
    eng = ValuationEngine(sim.bonds, sim.gov_bonds, SECTORS)
    tr = sim.trades
    for d in range(60):
        ix = tr.day == d
        snap, _ = eng.on_close(d, sim.dates[d], sim.gov_clean[d], tr.bond[ix], tr.clean[ix], tr.retail[ix])
    o = snap.date.toordinal()
    for j in snap.alive:
        b = sim.bonds[j]
        assert b.issue_date.toordinal() <= o < b.maturity.toordinal()


def test_liquidity_groups():
    assert list(liquidity_group(np.array([-1, 0, 7, 8, 30, 31, 90, 91]))) == [4, 0, 0, 1, 1, 2, 2, 3]
    assert LIQ_GROUPS[4] == "never"


def test_snapshot_pickle_roundtrip_and_api(bt):
    sim, res = bt
    snap = pickle.loads(pickle.dumps(res.engine.snapshot))
    app = create_app(snap, res.summary)
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    items = c.get("/api/bonds", params={"limit": 5}).json()["items"]
    assert len(items) == 5
    v = c.get(f"/api/value/{items[0]['bond_id']}").json()
    iv = v["intervals"]
    assert (
        iv["0.95"]["price_lo"]
        <= iv["0.5"]["price_lo"]
        <= v["clean_price"]
        <= iv["0.5"]["price_hi"]
        <= iv["0.95"]["price_hi"]
    )
    assert abs(v["dirty_price"] - v["clean_price"] - v["accrued"]) < 1e-3
    vr = c.get(f"/api/value/{items[0]['bond_id']}", params={"ticket": "retail"}).json()
    assert vr["sd_log_spread_exec"] >= v["sd_log_spread_exec"]  # odd-lot tickets are noisier
    assert c.get("/api/value/NOPE").status_code == 404
    mat = date(snap.date.year + 5, 6, 30).isoformat()
    known_iss = sim.bonds[0].issuer_id
    r_new = c.post(
        "/api/value/term-sheet",
        json={"issuer_id": "NEWCO", "rating": "AA", "sector": "NBFC", "coupon": 0.085, "maturity": mat},
    ).json()
    r_old = c.post(
        "/api/value/term-sheet",
        json={
            "issuer_id": known_iss,
            "rating": sim.bonds[0].rating,
            "sector": sim.bonds[0].sector,
            "coupon": 0.085,
            "maturity": mat,
        },
    ).json()
    assert r_new["new_issuer"] and not r_old["new_issuer"]
    assert r_new["sd_log_spread_fair"] > r_old["sd_log_spread_fair"]
    assert c.post("/api/value/term-sheet", json={"rating": "ZZ", "maturity": mat}).status_code == 422
    assert c.post("/api/value/term-sheet", json={"maturity": snap.date.isoformat()}).status_code == 422
    assert c.get("/").status_code == 200 and "PRISM" in c.get("/").text


def test_concurrent_readers_see_consistent_snapshots(bt):
    """Readers racing a writer that swaps snapshots never observe a torn state."""
    sim, res = bt
    snap = res.engine.snapshot
    app = create_app(snap, res.summary)
    store = app.state.store
    errors = []

    def reader():
        for _ in range(200):
            s, lst = store.get()
            if len(lst) != len(s.alive):
                errors.append("torn")

    def writer():
        for _ in range(20):
            store.set(snap)

    th = [threading.Thread(target=reader) for _ in range(4)] + [threading.Thread(target=writer)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert not errors


def test_simulation_is_deterministic():
    a = simulate(SimConfig(seed=9, n_issuers=10, n_days=20))
    b = simulate(SimConfig(seed=9, n_issuers=10, n_days=20))
    np.testing.assert_array_equal(a.trades.clean, b.trades.clean)
    np.testing.assert_array_equal(np.nan_to_num(a.true_spread), np.nan_to_num(b.true_spread))


def test_term_sheet_near_maturity_rejected(bt):
    _, res = bt
    snap = res.engine.snapshot
    b = Bond("X", "NEWCO", snap.date, date.fromordinal(snap.date.toordinal() + 3), 0.08, 1)
    with pytest.raises(ValueError):
        snap.value_term_sheet(b)


def test_fair_variance_pair_check_is_measured_not_applied_by_default(bt):
    """kappa (same-day print pairs, model-free) is always measured and reported. By
    default it is not applied: pairs exist only for liquid bonds, so the published fair
    variance stays the model's own. Executable variance is never below fair variance."""
    _, res = bt
    eng = res.engine
    snap = eng.snapshot
    assert eng.var_calib.n_pairs_total > 50
    assert 0.5 <= eng.var_calib.kappa <= 4.0
    assert snap.kappa_fair == 1.0
    assert res.summary["fair_variance_calibration"]["kappa_final"] == pytest.approx(eng.var_calib.kappa)
    assert np.all(snap.var_inst >= snap.var_fair) and np.all(snap.var_retail >= snap.var_inst)

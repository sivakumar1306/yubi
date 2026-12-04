# PRISM: Probabilistic Relative-value Inference for Sparse Markets

**Yubi Engineering Campus Challenge, Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

PRISM prices corporate bonds that rarely or never trade. For each bond it gives a **point estimate** (clean/dirty price, YTM, z-spread) and nested **50/80/90/95% price bands**. The bands come with a guarantee that does not depend on the model being right: they are distribution-free, they hold within each liquidity regime, and they stay valid through a regime change.

```bash
make run          # builds the container, simulates a market, runs the walk-forward backtest, writes artifacts/report.html (~2 min)
```

```bash
make test         # 68 tests: unit, property-based (Hypothesis), invariant, adversarial, API, concurrency
```

```bash
make serve        # analyst dashboard + REST API at http://localhost:8000 (after `make run`)
```

No time to run it? See [`docs/sample_report.html`](docs/sample_report.html) (download and open in a browser), [`docs/sample_summary.json`](docs/sample_summary.json) and the dashboard screenshot [`docs/dashboard.png`](docs/dashboard.png).

Without Docker (Python ≥ 3.11): `pip install --no-deps -r requirements.lock && make local-run`.

---

## Headline results (seed 7, `make run`, 4 vCPU x86-64)

12,655 out-of-sample prints. Each print on day *d+1* is scored against the snapshot published at the close of day *d*.

| Method | MAE vs next print (px) | MAE vs latent fair value (px) | 90% coverage | 90% width (px) | Interval score ↓ |
|---|---|---|---|---|---|
| **PRISM** | **0.216** | **0.373** | **0.898** | **0.96** | **1.94** |
| Last-trade carry (desk practice) | 0.335 | 0.859 | 0.899 | 4.09 | 5.07 |
| Matrix (rating × tenor) | 0.936 | 1.809 | 0.891 | 5.98 | 7.24 |

The baselines get their own split-conformal bands, so all three methods are calibrated. PRISM wins on **sharpness**.

Calibration ablation (same point predictions, different interval layers):

| Interval layer | cov@50 | cov@80 | cov@90 | cov@95 | worst liquidity-group gap @90 | 90% cov in 30 days after shock |
|---|---|---|---|---|---|---|
| Bayesian posterior only | 0.471 | 0.750 | 0.843 | 0.893 | 24.2 pp | 0.766 |
| + split conformal (global) | 0.499 | 0.794 | 0.896 | 0.947 | 15.4 pp | 0.880 |
| + Mondrian by liquidity | 0.492 | 0.787 | 0.889 | 0.942 | 9.8 pp | 0.859 |
| **+ ACI (PRISM)** | **0.498** | **0.799** | **0.898** | **0.947** | **6.7 pp** | **0.901** |

Fair-value MAE (px) by liquidity regime, PRISM vs last-trade carry: 0-7d **0.10** vs 0.21 · 8-30d **0.16** vs 0.43 · 31-90d **0.24** vs 0.90 · 90d+ **0.40** vs 1.22 · never-traded **1.43** vs 2.68.

Performance: pricing kernel ≈ 260k bonds/s, z-spread solver ≈ 290k bonds/s (round-trip error 2.5e-12 bp), daily posterior refit p50/p95 111/140 ms, curve refit 0.6 ms, end-to-end run ≈ 80 s.

---

## Architecture & execution flow

```
 market close (day d)
   │
   ├─ sovereign quotes ──► curve.py      NSS zero curve: full 6-param fit every 20d, analytic Gauss-Newton beta refit daily (0.6 ms)
   │
   ├─ corporate prints ──► pricing.py    vectorised z-spread Newton over a padded cash-flow book (BondBook)
   │                         │
   │                         ├─► engine._score   score prints vs YESTERDAY's snapshot ──► calibration/conformal.py (Mondrian ACI)
   │                         ▼
   │                      models/gmrf.py  sparse latent-Gaussian model, Student-t EM, empirical-Bayes hyper-params
   │                         ▼
   └──────────────────► ValuationSnapshot (immutable; published with an atomic reference swap)
                             ├─► api.py   REST + dashboard (web/index.html), term-sheet pricing for new issues
                             └─► backtest.py / report.py   walk-forward evaluation vs baselines, ablations, HTML report
```

| Module | Responsibility |
|---|---|
| `daycount.py`, `schedule.py`, `bond.py` | ACT/365F, ACT/360, 30/360, 30E/360, ACT/ACT-ISDA (SEBI), ACT/ACT-ICMA; backward schedules with EOM and stubs; scalar reference bond math (accrued, street-convention YTM, duration, convexity) |
| `pricing.py` | `BondBook`: every bond's cash-flow ladder as padded NumPy arrays; vectorised price / spread / DV01 |
| `curve.py` | Nelson-Siegel-Svensson fit to G-Sec benchmarks |
| `models/gmrf.py` | The spread model (below) |
| `calibration/conformal.py` | Finite-sample conformal quantiles, Mondrian groups, Adaptive Conformal Inference |
| `engine.py` | Causal daily orchestration, snapshot publishing, term-sheet valuation |
| `market_sim.py` | Synthetic INR corporate market with known ground truth and adversarial structure |
| `backtest.py`, `report.py`, `cli.py`, `api.py` | Evaluation, reporting, entry points, serving |

### The model

For print *i* of bond *j* on day *d* (log z-spread):

```
y_i = x_j(d)'β  +  u_issuer(d)  +  v_j  +  F_sector(d)  +  ε_i
      rating ladder (smooth + pooled dummies), sector, rating-dependent tenor slope, security, size
                     issuer credit random walk (10-day knots), u(T) ~ N(0, τ_I²)
                                    bond premium ~ N(0, τ_B²)
                                           sector factor random walk (5-day knots), anchored F(T) = 0
ε_i ~ Student-t₄,  Var = (σ_P(ticket) / (DV01_i · ŝ_i))²  +  ρ·age_i
```

Anchoring the sector factor at today rolls every stale print forward by the sector's estimated move. A bond that last traded 100 days ago still re-prices after an NBFC shock, because liquid NBFC bonds traded. The delta-method noise term converts price noise into spread noise, so a print on a 6-month bond (low DV01) is automatically weighted far less than a print on a 7-year bond.

Given the EM weights the model is jointly Gaussian, so the posterior is exact: a sparse symmetric factorisation of `A = X'WX + Λ` (P ≈ 2,500, ~0.5% dense). The 7 hyper-parameters are fitted by maximising the closed-form marginal likelihood.

The **executable** predictive variance adds one day of factor and drift diffusion plus ticket-size print noise. Its normalised residual `|y − m| / sd` is the conformal score, kept separately for each liquidity regime (0-7d, 8-30d, 31-90d, 90d+, never) and adapted online by ACI. Price is strictly monotone in spread, so a spread band maps to a price band with exactly the same coverage.

## REST API

| Endpoint | |
|---|---|
| `GET /health` | as-of date, bonds valued, prints in window |
| `GET /api/bonds?q=&rating=&sector=&group=` | screener |
| `GET /api/value/{isin}?ticket=institutional\|retail` | price, YTM, z-spread, nested bands, attribution, uncertainty, issuer credit path |
| `POST /api/value/term-sheet` | price a bond that has never traded or been issued (primary-market deal); known issuers borrow their posterior credit level |
| `GET /api/sectors`, `GET /api/model` | sector factor paths, hyper-parameters, live conformal quantiles |
| `GET /`, `GET /report` | dashboard, backtest report |

## Tests (`tests/`)

* **Exact parity:** bond prices against closed-form annuities for every frequency × day count; the vectorised pricer against the scalar reference (rel 1e-13); textbook values; the NSS fit recovers the true curve.
* **Property-based (Hypothesis):** YTM ∘ price round-trip and strict monotonicity on 300 random bonds; accrued interest stays within 0 ≤ AI < coupon; day-count antisymmetry and ACT/ACT additivity.
* **Model invariants:** adding information never increases posterior variance; uncertainty orders as unseen issuer > unseen bond > known bond; results are invariant to data order (deterministic); empirical Bayes increases the marginal likelihood; Student-t rejects fat-finger prints; negative or zero-spread prints are handled safely; a stale print rolls forward by the sector factor.
* **Calibration:** the finite-sample conformal validity band; the **deterministic ACI bound** of Gibbs & Candès under an adversarial ×10 / drift / crash score sequence; Mondrian conformal fixes an under-covered regime; bands are nested.
* **System:** out-of-sample coverage matches the nominal level, bands are nested and contain the point estimate, PRISM beats the baselines, scoring is strictly causal, matured and unissued bonds are excluded, the snapshot survives a pickle round-trip, the API validates input (422s), and concurrent readers never see a torn snapshot.

## Reproducibility

The base image is pinned by digest, and the full dependency closure is pinned exactly in `requirements.lock` and installed with `--no-deps`. `PYTHONHASHSEED=0`, and all randomness is seeded. A local run and a containerised run give bit-identical headline metrics.

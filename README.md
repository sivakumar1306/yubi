# PRISM: Probabilistic Relative-value Inference for Sparse Markets

**Yubi Engineering Campus Challenge, Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

PRISM prices corporate bonds that rarely or never trade. For each bond it gives a **point estimate** (clean/dirty price, YTM, z-spread) and nested **50/80/90/95% price bands**. The bands come with a guarantee that does not depend on the model being right: they are distribution-free, they hold within each liquidity regime, and they stay valid through a regime change.

```bash
make run          # builds the container, simulates a market, runs the walk-forward backtest, writes artifacts/report.html (~2 min)
```

```bash
make test         # 86 tests: unit, property-based (Hypothesis), invariant, adversarial, API, concurrency
```

```bash
make serve        # analyst dashboard + REST API at http://localhost:8000 (after `make run`)
```

```bash
make lint         # ruff: pyflakes, bugbear, pycodestyle, import order, formatting (clean)
```

CI (`.github/workflows/ci.yml`) runs lint and the full test suite on every push. It also runs the containerised one-command pipeline under a hard 180-second timeout and checks the report and 90% coverage.

No time to run it? See [`docs/sample_report.html`](docs/sample_report.html) (download and open in a browser), [`docs/sample_summary.json`](docs/sample_summary.json) and the dashboard screenshot [`docs/dashboard.png`](docs/dashboard.png).

Without Docker (Python ≥ 3.11): `pip install --no-deps -r requirements.lock && make local-run`.

---

## Headline results (seed 7, `make run`, 4 vCPU x86-64)

12,655 out-of-sample prints. Each print on day *d+1* is scored against the snapshot published at the close of day *d*.

| Method | MAE vs next print (px) | MAE vs latent fair value (px) | 90% coverage | 90% width (px) | Interval score ↓ |
|---|---|---|---|---|---|
| **PRISM** | **0.198** | **0.354** | **0.899** | **0.81** | **1.64** |
| Last-trade carry (desk practice) | 0.335 | 0.859 | 0.899 | 4.09 | 5.07 |
| Matrix (rating × tenor) | 0.936 | 1.809 | 0.891 | 5.98 | 7.24 |

The baselines get their own split-conformal bands, so all three methods are calibrated. PRISM wins on **sharpness**.

Calibration ablation (same point predictions, different interval layers):

| Interval layer | cov@50 | cov@80 | cov@90 | cov@95 | worst liquidity-group gap @90 | 90% cov in 30 days after shock |
|---|---|---|---|---|---|---|
| Bayesian posterior only | 0.489 | 0.777 | 0.875 | 0.926 | 8.2 pp | 0.834 |
| + split conformal (global) | 0.502 | 0.800 | 0.899 | 0.950 | 6.4 pp | 0.886 |
| + Mondrian by liquidity | 0.500 | 0.795 | 0.896 | 0.948 | 4.0 pp | 0.873 |
| **+ ACI (PRISM)** | **0.499** | **0.799** | **0.899** | **0.949** | **1.8 pp** | **0.900** |

Fair-value MAE (px) by liquidity regime, PRISM vs last-trade carry: 0-7d **0.08** vs 0.21 · 8-30d **0.14** vs 0.43 · 31-90d **0.22** vs 0.90 · 90d+ **0.33** vs 1.22 · never-traded **1.43** vs 2.68.

90% coverage per liquidity regime, with 95% Wilson intervals: 0-7d 0.899 [0.893, 0.905] · 8-30d 0.900 [0.886, 0.912] · 31-90d 0.886 [0.856, 0.911] · 90d+ 0.917 [0.844, 0.957] · never 0.918 [0.859, 0.954]. Every interval contains 0.90, so none of the remaining gaps is statistically distinguishable from sampling noise.

Performance: pricing kernel ≈ 190–260k bonds/s, z-spread solver ≈ 190–290k bonds/s (round-trip error 2.5e-12 bp), daily posterior refit p50/p95 155/229 ms, curve refit 0.6 ms, end-to-end run ≈ 95–105 s (container: 1 m 48 s including start-up).

### Robustness: 6 independent markets (`python -m prism robustness`, [`docs/robustness.json`](docs/robustness.json))

Each seed draws a new universe, liquidity profile, set of adversarial prints and shock date.

| Metric | mean ± sd | min – max |
|---|---|---|
| 90% coverage (next-day prints) | 0.900 ± 0.001 | 0.899 – 0.902 |
| Coverage @50 / 80 / 95 | 0.500 / 0.800 / 0.950 | |
| Worst liquidity-group gap @90 | 2.1 ± 1.1 pp | 0.9 – 4.0 pp |
| 90% coverage in the 30 days after the shock | 0.899 ± 0.004 | 0.895 – 0.903 |
| Fair-value MAE, PRISM vs last-trade (px) | 0.247 vs 0.764 | PRISM wins on every seed |
| Interval score @90, PRISM vs last-trade | 1.64 vs 4.73 | PRISM wins on every seed |
| Bayesian 90% coverage of latent truth (no conformal) | 0.867 ± 0.018 (was 0.849 before pair calibration) | 0.846 – 0.886 |

### What changed in v2 (fixing the model's overconfidence)

In v1 the model's own Bayesian 90% bands covered only ~77% of the latent fair value. Each step below is a diagnosed cause, measured on seed 7:

| Fix | Bayesian cov90 vs truth |
|---|---|
| v1 baseline | 0.772 |
| Print noise grows with illiquidity, `σ² · exp(η(log 11 − log(1+n_j)))`, with η learned by empirical Bayes | 0.826 |
| Knots dense near today (0, 1, 2, 3, 4, 6, 8, 11 … days) instead of uniform, so recent moves are not smoothed away | 0.858 |
| Curve-error variance term (liquid AAA bonds had sd far below the benchmark-curve fit error) | 0.879 |
| Drift variance for prints older than the knot horizon; per-bond noise scale λ_j (conjugate-shrunk) | 0.882 |
| Student-t random-walk increments (EM), so jumps are not smeared across the window | ≈ 0.88, but jumps are tracked (test) |
| **Print-pair variance calibration** (below); one-day diffusion now includes the issuer random walk | **0.910** (E[z²] = 1.01) |

**Print-pair variance calibration** (`calibration/variance.py`). Fair value is never observed, so the model's fair-value variance cannot be checked directly. But two prints of the same bond on the same day share the valuation error and have independent dealer noise:

```
E[(y1 - m)(y2 - m)] = Var(fair - m) + one-day diffusion
```

The average cross-product of same-day residuals is therefore a **model-free estimate of the true error variance** from observable data only. The noise model does not even need to be right. Its ratio to the model's own variance, κ, is tracked online with a 60-day half-life and shrunk to 1. It rescales the published fair-value variance. Only low-noise prints are used, because the log of a very noisy price carries a shared Jensen bias. On seed 7, κ = 1.55 from 4,969 pairs. Offline, the estimator matched the true inflation within about 0.1 on three markets. It also sharpens the executable bands: interval score 1.67 → 1.64.

**What is still not perfect, and why.** Across 6 markets the model's own bands cover 0.867 ± 0.018 of the latent truth. On markets 4–6, pair calibration lifts it from 0.83–0.85 to 0.86–0.89. On markets 1–3 the shortfall sits where same-day pairs are rare. Seed 3 shows the pattern: 0.892 before the shock, 0.80 in the weeks after it. The errors there are sector-level biases in data-poor sectors, and the liquid bonds that pairs measure cannot reveal them. I tried four further fixes and measured each; none moved this and all were reverted:
- Brownian-bridge variance between knots;
- a second-order Jensen correction of log prints;
- a per-sector volatility EM using posterior increment variances;
- a weaker sector prior.

These results are recorded rather than hidden. The guarantee on observable prints comes from the conformal layer, which holds at 0.900 ± 0.001 everywhere, including the post-shock window.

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
| `robustness.py` | Multi-seed study over independent simulated markets (parallel) |
| `calibration/variance.py` | Print-pair calibration of the latent fair-value variance |

### The model

For print *i* of bond *j* on day *d* (log z-spread):

```
y_i = x_j(d)'β  +  u_issuer(d)  +  v_j  +  F_sector(d)  +  ε_i
      rating ladder (smooth + pooled dummies), sector, rating-dependent tenor slope, security, size
                     issuer credit random walk (Student-t increments, knots dense near today), u(T) ~ N(0, τ_I²)
                                    bond premium ~ N(0, τ_B²)
                                           sector factor random walk (Student-t increments, 18 non-uniform knots), anchored F(T) = 0
ε_i ~ Student-t₄,  Var = λ_j·L(n_j)·(σ_P(ticket) / (DV01_i · ŝ_i))²  +  (σ_curve/ŝ_i)²  +  ρ·age_i  [+ beyond-horizon drift]
      L(n) = exp(η(log 11 − log(1+n)))  liquidity noise multiplier;  λ_j per-bond dealer-noise scale (shrunk to 1)
```

Anchoring the sector factor at today rolls every stale print forward by the sector's estimated move. A bond that last traded 100 days ago still re-prices after an NBFC shock, because liquid NBFC bonds traded. The delta-method noise term converts price noise into spread noise, so a print on a 6-month bond (low DV01) is automatically weighted far less than a print on a 7-year bond.

Given the EM weights the model is jointly Gaussian, so the posterior is exact: a sparse symmetric factorisation of `A = X'WX + Λ` (P ≈ 2,500, ~0.5% dense). The 9 hyper-parameters are fitted by maximising the closed-form marginal likelihood.

A test checks the marginal likelihood against a brute-force dense Gaussian computation (agreement to 1e-5), and the recovered hyper-parameters land close to the simulator's truth: random-walk variance of the sector factor 5.8e-5 vs 3.6e-5, issuer 1.8e-5 vs 1.6e-5.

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
* **v2 model components:** the knot interpolation is an exact partition of unity; the liquidity multiplier and beyond-horizon variance are monotone; the per-bond noise scale identifies an erratic dealer; Student-t random-walk increments track a sector jump that a Gaussian random walk misses by more than 3 sd.
* **Variance calibration:** the print-pair estimator recovers the true variance scale (0.7–2.5×) under heavy-tailed or bid/ask-bounce noise; it ignores singletons, fat-fingers and very noisy prints; it adapts to a regime change; it stays bounded; the engine applies it consistently.
* **Calibration:** the finite-sample conformal validity band; the **deterministic ACI bound** of Gibbs & Candès under an adversarial ×10 / drift / crash score sequence; Mondrian conformal fixes an under-covered regime; bands are nested.
* **System:** out-of-sample coverage matches the nominal level, bands are nested and contain the point estimate, PRISM beats the baselines, scoring is strictly causal, matured and unissued bonds are excluded, the snapshot survives a pickle round-trip, the API validates input (422s), and concurrent readers never see a torn snapshot.

## Reproducibility


The base image is pinned by digest, and the full dependency closure is pinned exactly in `requirements.lock` and installed with `--no-deps`. `PYTHONHASHSEED=0`, and all randomness is seeded. A local run and a containerised run give bit-identical headline metrics.

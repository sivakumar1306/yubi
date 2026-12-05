# PRISM: Probabilistic Relative-value Inference for Sparse Markets

**Yubi Engineering Campus Challenge, Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

PRISM prices corporate bonds that rarely or never trade. For each bond it gives a **point estimate** (clean/dirty price, YTM, z-spread) and nested **50/80/90/95% price bands**. The bands come with a guarantee that does not depend on the model being right: they are distribution-free, they hold within each liquidity regime, and they stay valid through a regime change.

```bash
make run          # builds the container, simulates a market, runs the walk-forward backtest, writes artifacts/report.html (~2 min)
```

```bash
make test         # 89 tests: unit, property-based (Hypothesis), invariant, adversarial, API, concurrency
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
| **PRISM** | **0.198** | **0.351** | **0.899** | **0.84** | **1.68** |
| Last-trade carry (desk practice) | 0.335 | 0.859 | 0.899 | 4.09 | 5.07 |
| Matrix (rating × tenor) | 0.936 | 1.809 | 0.891 | 5.98 | 7.24 |

The baselines get their own split-conformal bands, so all three methods are calibrated. PRISM wins on **sharpness**.

Calibration ablation (same point predictions, different interval layers):

| Interval layer | cov@50 | cov@80 | cov@90 | cov@95 | worst liquidity-group gap @90 | 90% cov in 30 days after shock |
|---|---|---|---|---|---|---|
| Bayesian posterior only | 0.527 | 0.811 | 0.899 | 0.942 | 5.9 pp | 0.871 |
| + split conformal (global) | 0.500 | 0.796 | 0.896 | 0.949 | 7.2 pp | 0.882 |
| + Mondrian by liquidity | 0.497 | 0.791 | 0.893 | 0.946 | 3.3 pp | 0.872 |
| **+ ACI (PRISM)** | **0.499** | **0.799** | **0.899** | **0.949** | **1.5 pp** | **0.899** |

The model's own bands are now right on average (0.899 at 90%, v2: 0.875). What the conformal layers still add is per-regime and post-shock validity.

Fair-value MAE (px) by liquidity regime, PRISM vs last-trade carry: 0-7d **0.08** vs 0.21 · 8-30d **0.14** vs 0.43 · 31-90d **0.21** vs 0.90 · 90d+ **0.32** vs 1.22 · never-traded **1.43** vs 2.68.

90% coverage per liquidity regime, with 95% Wilson intervals: 0-7d 0.899 [0.893, 0.905] · 8-30d 0.899 [0.885, 0.911] · 31-90d 0.886 [0.856, 0.911] · 90d+ 0.885 [0.806, 0.935] · never 0.903 [0.841, 0.942]. Every interval contains 0.90, so none of the remaining gaps is statistically distinguishable from sampling noise.

Performance: pricing kernel ≈ 150–260k bonds/s, z-spread solver ≈ 165–290k bonds/s (round-trip error 2.5e-12 bp), daily posterior refit p50/p95 150/197 ms, curve refit 0.6 ms, end-to-end run ≈ 90–110 s (container: 1 m 35 s including start-up).

### Robustness: 6 independent markets (`python -m prism robustness`, [`docs/robustness.json`](docs/robustness.json))

Each seed draws a new universe, liquidity profile, set of adversarial prints and shock date.

| Metric | mean ± sd | min – max |
|---|---|---|
| 90% coverage (next-day prints) | 0.900 ± 0.001 | 0.898 – 0.901 |
| Coverage @50 / 80 / 95 | 0.500 / 0.800 / 0.950 | |
| Worst liquidity-group gap @90 | 2.5 ± 1.1 pp | 0.8 – 3.8 pp |
| 90% coverage in the 30 days after the shock | 0.900 ± 0.005 | 0.895 – 0.907 |
| Fair-value MAE, PRISM vs last-trade (px) | 0.244 vs 0.764 | PRISM wins on every seed |
| Interval score @90, PRISM vs last-trade | 1.67 vs 4.73 | PRISM wins on every seed |
| Bayesian 90% coverage of latent truth (model only, no conformal) | 0.876 ± 0.020 (v2: 0.867 ± 0.018) | 0.852 – 0.904 |
| Model-only 90% coverage in the 30 days after the shock | 0.873 ± 0.014 (v2: 0.843) | 0.850 – 0.891 |

### v3: debugging the model's own bands with simulation-based calibration

The conformal layer guarantees coverage on observable prints whatever the model does. The model's own Bayesian bands should still be right about the latent fair value. They drive the attribution, the term-sheet pricer and the bands of groups with little conformal history. In v2 they covered 0.867 ± 0.018 of the truth at nominal 90%, and a print-pair rescaling (κ) patched part of the gap.

**Method.** Simulation-based calibration: generate markets that satisfy the model's assumptions *exactly* (Gaussian dealer noise of known size, no outliers, no shock). Then switch the real-market features back on one at a time. If the model is overconfident even when every assumption holds, the bug is in the inference, not in the data. It was. On model-matched markets v2 covered only 0.87–0.88 (E[z²] 1.11–1.19), and it fitted the dealer price noise at 0.128–0.134 when the truth was 0.150.

**Root cause.** v2 weighted prints with capped Student-t(4) IRLS weights, `min(1, 5/(4+z²))`. These down-weight every print beyond 1 sd: a third of perfectly normal prints. Empirical Bayes then fits the noise variance to the shrunk residuals, and the IRLS/maximum-likelihood fixed point is 0.67× the true variance. A unit test reproduces this (`test_robust_weights_leave_gaussian_core_untouched`). So every print was trusted about 1.5× too much. The random-walk increments carried the same weights, which put the sector volatility at 0.75× the truth and hit the bonds without recent prints.

| Change (each measured) | Model-matched market, seed 4: Bayesian cov90 / E[z²] |
|---|---|
| v2 | 0.870 / 1.19 |
| Robust print weights with a Gaussian core, `w = min(1, (3/\|z\|)²)`: exact within 3 sd, influence `9/z → 0` beyond, so fat-fingers are still rejected. Plus a second-order Jensen correction of log prints (`E[log(s+e)] = log s − Var(e/s)/2`) | 0.891 / 1.06 |
| The same weights on random-walk increments (sector volatility now 3.96e-5 vs the true 3.6e-5) | **0.896 / 1.03** |

Two fixes concern the real market rather than the model-matched one:
- **Jump-bridge variance.** After a shock, the jump date sits inside a knot gap of up to 18 days for months, and the prints in that gap are modelled against a chord that smears the jump. A print at fraction *f* of a gap holding a jump *J* now gets the extra variance `J²·f(1−f)`. For shocked sectors months after the shock, E[z²] fell from 1.6 to 1.2, and the shock market's coverage rose from 0.879 to 0.884. An ordinary gap gets nothing.
- **κ is reported, not applied.** Same-day pairs exist only for liquid bonds. κ ranged from 0.7 to 1.4 across markets while those bonds' actual coverage was 0.89–0.91, and a global rescale also shrank the illiquid bands. Switching it off lifted six-market coverage from 0.864 to 0.879.

On model-matched markets the final model covers 0.915 / 0.878 / 0.896 / 0.900 on four seeds (mean 0.897, E[z²] 1.01; v2: 0.87–0.88). It also recovers the simulator's parameters: price noise 0.145–0.149 vs 0.150, bond-premium sd 0.057–0.062 vs 0.060, issuer sd 0.17–0.19 vs 0.18, sector random-walk variance 3.7–4.6e-5 vs 3.6e-5.

**Tried, measured and reverted:**
- Brownian-bridge variance for every knot gap. Empirical Bayes compensated by shrinking the sector volatility, and coverage fell from 0.897 to 0.889.
- Extending the knot grid past the 115-day window: no change.
- A per-sector volatility EM, including as an online state carried across days: ±0.002 on three markets. Even oracle volatilities left the post-shock gap unchanged, which is how the jump-bridge cause was found.
- Weaker per-bond noise shrinkage: worse.
- More frequent hyper-parameter refits: +0.9 pp after the shock, but 1.7× the runtime.

**What is still not perfect.** Across six full markets the model's own bands cover 0.876 ± 0.020, against about 0.90 on model-matched markets. Most of the 2-point gap is real-market dealer noise. It is bond-specific and grows with illiquidity, so the model has to estimate it from the few prints an illiquid bond has. An oracle that knows every bond's true noise level reaches about 0.895. The first days after a jump account for the rest. The ±0.02 spread between seeds also appears on model-matched markets: it is sampling noise from a few dozen never-traded and 90d+ bonds with persistent errors. The guarantee on observable prints is the conformal layer's, which holds at 0.900 ± 0.001 at every level, including after the shock.

<details><summary>v2 history: from 0.772 to 0.867 (seed 7, model-only cov90 vs truth)</summary>

| Fix | Bayesian cov90 vs truth |
|---|---|
| v1 baseline | 0.772 |
| Print noise grows with illiquidity, `σ² · exp(η(log 11 − log(1+n_j)))`, with η learned by empirical Bayes | 0.826 |
| Knots dense near today (0, 1, 2, 3, 4, 6, 8, 11 … days) instead of uniform, so recent moves are not smoothed away | 0.858 |
| Curve-error variance term (liquid AAA bonds had sd far below the benchmark-curve fit error) | 0.879 |
| Drift variance for prints older than the knot horizon; per-bond noise scale λ_j (conjugate-shrunk) | 0.882 |
| Heavy-tailed random-walk increments, so jumps are not smeared across the window | ≈ 0.88, but jumps are tracked (test) |
| Print-pair κ rescaling; one-day diffusion includes the issuer random walk | 0.910 on seed 7 (0.867 ± 0.018 over six markets) |
</details>

**Print-pair cross-check** (`calibration/variance.py`). Fair value is never observed, but two prints of the same bond on the same day share the valuation error and have independent dealer noise:

```
E[(y1 - m)(y2 - m)] = Var(fair - m) + one-day diffusion
```

So the average cross-product of same-day residuals is a model-free estimate of the true error variance from observable data alone. Its ratio κ to the model's variance is tracked online and reported (seed 7: κ = 1.27 from 4,679 pairs). `EngineConfig(fair_var_calibration=True)` applies it.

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
   │                      models/gmrf.py  sparse latent-Gaussian model, robust IRLS, empirical-Bayes hyper-params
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
| `calibration/variance.py` | Print-pair cross-check of the latent fair-value variance (reported; optional rescaling) |

### The model

For print *i* of bond *j* on day *d* (log z-spread):

```
y_i = x_j(d)'β  +  u_issuer(d)  +  v_j  +  F_sector(d)  +  ε_i
      rating ladder (smooth + pooled dummies), sector, rating-dependent tenor slope, security, size
                     issuer credit random walk (robust increments, knots dense near today), u(T) ~ N(0, τ_I²)
                                    bond premium ~ N(0, τ_B²)
                                           sector factor random walk (robust increments, 18 non-uniform knots), anchored F(T) = 0
ε_i: Gaussian core, robust tail (IRLS weight min(1, (3/|z|)²)),
      Var = λ_j·L(n_j)·(σ_P(ticket) / (DV01_i · ŝ_i))²  +  (σ_curve/ŝ_i)²  +  ρ·age_i  [+ beyond-horizon drift]  [+ J²·f(1−f) in a jump gap]
      L(n) = exp(η(log 11 − log(1+n)))  liquidity noise multiplier;  λ_j per-bond dealer-noise scale (shrunk to 1)
      prints enter Jensen-corrected:  log s_i + ½·Var(noise_i / s_i)
```

Anchoring the sector factor at today rolls every stale print forward by the sector's estimated move. A bond that last traded 100 days ago still re-prices after an NBFC shock, because liquid NBFC bonds traded. The delta-method noise term converts price noise into spread noise, so a print on a 6-month bond (low DV01) is automatically weighted far less than a print on a 7-year bond.

Given the IRLS weights the model is jointly Gaussian, so the posterior is exact: a sparse symmetric factorisation of `A = X'WX + Λ` (P ≈ 2,500, ~0.5% dense). The 9 hyper-parameters are fitted by maximising the closed-form marginal likelihood.

A test checks the marginal likelihood against a brute-force dense Gaussian computation (agreement to 1e-5), and on markets that match the model's assumptions the recovered hyper-parameters land on the simulator's truth (dealer price noise 0.145–0.149 vs 0.150; sector random-walk variance 3.7–4.6e-5 vs 3.6e-5).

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
* **Model invariants:** adding information never increases posterior variance; uncertainty orders as unseen issuer > unseen bond > known bond; results are invariant to data order (deterministic); empirical Bayes increases the marginal likelihood; robust weights reject fat-finger prints; negative or zero-spread prints are handled safely; a stale print rolls forward by the sector factor.
* **Model components:** the knot interpolation is an exact partition of unity; the liquidity multiplier and beyond-horizon variance are monotone; the per-bond noise scale identifies an erratic dealer; robust random-walk increments track a sector jump that a Gaussian random walk misses by more than 2.5 sd.
* **v3 calibration fixes:** the robust weights are exactly 1 within 3 sd, and the IRLS/ML fixed point of the fitted noise variance is 1.00× the truth (the old capped t4 weights: 0.6–0.72×); the Jensen correction removes the log bias of noisy prints; the jump-bridge variance is `J²f(1−f)` inside a jump gap and zero on knots and in ordinary gaps.
* **Variance calibration:** the print-pair estimator recovers the true variance scale (0.7–2.5×) under heavy-tailed or bid/ask-bounce noise; it ignores singletons, fat-fingers and very noisy prints; it adapts to a regime change; it stays bounded; the engine measures and reports it without rescaling by default.
* **Calibration:** the finite-sample conformal validity band; the **deterministic ACI bound** of Gibbs & Candès under an adversarial ×10 / drift / crash score sequence; Mondrian conformal fixes an under-covered regime; bands are nested.
* **System:** out-of-sample coverage matches the nominal level, bands are nested and contain the point estimate, PRISM beats the baselines, scoring is strictly causal, matured and unissued bonds are excluded, the snapshot survives a pickle round-trip, the API validates input (422s), and concurrent readers never see a torn snapshot.

## Reproducibility


The base image is pinned by digest, and the full dependency closure is pinned exactly in `requirements.lock` and installed with `--no-deps`. `PYTHONHASHSEED=0`, and all randomness is seeded. A local run and a containerised run give bit-identical headline metrics.

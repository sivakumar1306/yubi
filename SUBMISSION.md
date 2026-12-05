**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration (PRISM)
**Candidate Name:** _[Full Name]_
**Institution & Roll Identifier:** _VIT | [Roll Number]_
**GitHub Repository Link:** https://github.com/sivakumar1306/yubi
**Target Commit Hash:** _[frozen SHA]_

## 1. Problem Definition
Most Indian corporate bonds rarely trade, yet need a fair value with *honest* confidence. Prints are sparse, stale and noisy; confidence must hold for illiquid bonds and through shocks.

## 2. Solution Approach
1. Every close: fit the G-Sec curve, then convert prints into z-spreads.
2. Score yesterday's valuations against today's prints. The realised errors feed the calibrator.
3. Refit a hierarchical model (rating → sector → issuer → bond) that rolls stale prints forward using sector factors.
4. Publish price, YTM, spread, nested 50/80/90/95% bands and attribution; price new issues from a term sheet.

**Trade-offs:**
- Interpretable Bayesian structure over black-box ML.
- Conformal layer on top: no model is exactly right (model-only bands miss by up to 6pp inside a liquidity regime).
- Exact daily refit (150 ms) over streaming approximations.

## 3. User Interface
FastAPI dashboard (screener, valuation card, term-sheet pricer) and an HTML backtest report.

## 4. System Architecture & Technical Approach
- **Model:** `log s = x'β + u_issuer(t) + v_bond + F_sector(t) + ε`.
  - β: rating ladder, sector, tenor slope, security, size.
  - u: issuer credit random walk; F: sector random walk anchored at today (rolls stale prints forward). Robust increments allow jumps; knots dense near today.
  - ε: Gaussian core, robust tail (IRLS). Its variance is `λ_j·L(liquidity)·(σ_P/(DV01·ŝ))² + curve error + ρ·age (+ jump-bridge)`, so short-dated, stale and illiquid prints count less.
- **Solver:** exact sparse Gaussian posterior (P≈2,500). Nine hyper-parameters by empirical Bayes (closed-form marginal likelihood).
- **Calibration:** Mondrian split-conformal per liquidity regime plus Adaptive Conformal Inference; spread→price is monotone, so coverage transfers exactly.
- **Model checking:** simulation-based calibration on markets that satisfy the model exactly; a model-free print-pair cross-check of the latent variance.
- **Bond math:** six day counts (incl. SEBI ACT/ACT), EOM/stub schedules, vectorised cash-flow book.

## 5. Invariants, Concurrency & Edge Conditions
89 automated tests prove:
- Closed-form price parity (rel 1e-13); YTM∘price identity, monotonicity, 0≤AI<coupon (Hypothesis).
- Extra data never raises posterior variance; results are deterministic and order-invariant; the marginal likelihood matches a dense Gaussian computation.
- Bands are nested and strictly causal. The ACI deterministic coverage bound holds under an adversarial shift.
- Snapshots are swapped atomically (no torn reads).

Edge cases: coupon-date settlement, zero coupons, negative spreads, unseen issuer/bond, fat-fingers, shocks.

## 6. Empirical Benchmarks
Seed 7 (synthetic market, known latent truth): 605 bonds, 110 issuers, 12,655 prints scored out-of-sample.

| | MAE next print | MAE fair value | cov90 | width90 | interval score |
|---|---|---|---|---|---|
| **PRISM** | **0.198** | **0.351** | **0.899** | **0.84** | **1.68** |
| Last-trade | 0.335 | 0.859 | 0.899 | 4.09 | 5.07 |
| Matrix | 0.936 | 1.809 | 0.891 | 5.98 | 7.24 |

- Coverage: 0.499/0.799/0.899/0.949.
- Worst liquidity-group gap: 1.5pp (global conformal 7.2pp). Every group's 95% Wilson interval contains 0.90.
- 90% coverage in the 30 days after the shock: 0.899 (model-only 0.871).
- Model-only bands vs latent truth: 0.518/0.805/0.903/0.953, E[z²]=1.01.
- 98.9% of adversarial prints fall outside the 95% band.
- ~200k bonds/s pricing; 150 ms refit; ~95 s end-to-end.
- **Six independent markets:** cov90 0.900±0.001, worst-group gap 2.5±1.1pp, post-shock 0.900±0.005. PRISM beats last-trade on every seed (fair MAE 0.24 vs 0.76).

## 7. Trade-Off Analysis & Scalability Limits
- An exact sparse posterior over MCMC: deterministic and fast, but it needs Gaussian conditionals.
- Model-only fair-value bands: 77% (v1) → 0.876±0.020 over six markets, ~0.90 on model-matched ones. The residual: dealer noise that illiquid bonds reveal through too few prints. The guarantee lives on observable prints.
- At 10× scale: variance solves and EB refits dominate; remedies: selected inversion, analytic gradients, sector sharding.

## 8. AI Assistance Audit Log
Tooling: Claude Code; every result verified by running.
- **Flawed model:** the AI made issuer credit static, so fair-value bands covered 64%. Fix: issuer random-walk states (forcing a sparse factorisation).
- **Wrong test assumption:** five identical +150% prints are information, not outliers; the test now uses one isolated print.
- **Bug:** infinite ACI quantiles in thin groups inflated widths to 31.7px; published bands are now capped at ±8 sd.
- **Wrong diagnoses:** the AI blamed v1's 77% coverage on curve extrapolation, then on shared same-day curve error; measurement refuted both.
- **Masked root cause:** the AI's capped Student-t weights fitted noise variance at 0.67× truth, hidden behind a rescaling patch. Simulation-based calibration exposed it; Gaussian-core weights fixed it (0.87→0.90).
- **Dead ends:** full Brownian-bridge variance, sector-volatility EM, longer knot grids: no measured gain; reverted.
- **Vacuous test:** the first jump test passed for Gaussian increments too (liquid issuers absorbed the jump); rewritten with a quiet issuer.

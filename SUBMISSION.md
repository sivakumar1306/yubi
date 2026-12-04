**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration (PRISM)
**Candidate Name:** _[Full Name]_
**Institution & Roll Identifier:** _VIT | [Roll Number]_
**GitHub Repository Link:** https://github.com/sivakumar1306/yubi
**Target Commit Hash:** _[frozen SHA]_

## 1. Problem Definition
Most Indian corporate bonds rarely trade, yet need a fair value and an *honest* confidence statement. Prints are sparse, stale and noisy, so information must be borrowed across issuer, sector and rating, and confidence must hold for illiquid bonds and through shocks.

## 2. Solution Approach
1. Every close: fit the G-Sec curve, then convert prints into z-spreads.
2. Score yesterday's valuations against today's prints. The realised errors feed the calibrator.
3. Refit a hierarchical model (rating → sector → issuer → bond) that rolls stale prints forward using sector factors.
4. Publish price, YTM, spread, nested 50/80/90/95% bands and attribution; price new issues from a term sheet.

**Trade-offs:**
- Interpretable Bayesian structure over black-box ML.
- A conformal layer on top, because no model is exactly right (model-only 86% realised at a nominal 90%).
- An exact daily refit (149 ms) over approximate streaming updates.

## 3. User Interface
FastAPI dashboard (screener, valuation card, term-sheet pricer) and an HTML backtest report.

## 4. System Architecture & Technical Approach
- **Model:** `log s = x'β + u_issuer(t) + v_bond + F_sector(t) + ε`.
  - β: rating ladder, sector, tenor slope, security, size.
  - u: issuer credit random walk. F: sector random walk anchored at today, which rolls stale prints forward jointly. Both have Student-t increments (jumps) and knots dense near today.
  - ε: Student-t₄ (fitted by EM). Its variance is `λ_j·L(liquidity)·(σ_P/(DV01·ŝ))² + curve error + ρ·age`, so short-dated, stale and illiquid prints count less.
- **Solver:** exact sparse Gaussian posterior (P≈2,500). Nine hyper-parameters by empirical Bayes (closed-form marginal likelihood).
- **Calibration:** normalised scores, Mondrian split-conformal per liquidity regime, and Adaptive Conformal Inference. Price is monotone in spread, so coverage transfers exactly to price bands.
- **Bond math:** six day counts (incl. SEBI ACT/ACT), EOM/stub schedules, vectorised cash-flow book.

## 5. Invariants, Concurrency & Edge Conditions
74 automated tests prove:
- Closed-form price parity (rel 1e-13); YTM∘price identity, monotonicity, 0≤AI<coupon (Hypothesis).
- Extra data never raises posterior variance; results are deterministic and order-invariant; the marginal likelihood matches a dense Gaussian computation.
- Bands are nested and strictly causal. The ACI deterministic coverage bound holds under an adversarial shift.
- Snapshots are swapped atomically (no torn reads).

Edge cases: coupon-date/maturity settlement, zero coupons, negative spreads, unseen issuer/bond, fat-fingers, NBFC shock.

## 6. Empirical Benchmarks
Seed 7: 605 bonds, 110 issuers, 12,655 prints scored out-of-sample, 4 vCPU.

| | MAE next print | MAE fair value | cov90 | width90 | interval score |
|---|---|---|---|---|---|
| **PRISM** | **0.198** | **0.354** | **0.899** | **0.83** | **1.67** |
| Last-trade | 0.335 | 0.859 | 0.899 | 4.09 | 5.07 |
| Matrix | 0.936 | 1.809 | 0.891 | 5.98 | 7.24 |

- Coverage: 0.498/0.799/0.899/0.949.
- Worst liquidity-group gap: 1.4pp (global conformal 5.9pp). Every group's 95% Wilson interval contains 0.90.
- 90% coverage in the 30 days after the shock: 0.900 (model-only 0.823).
- 97.8% of adversarial prints fall outside the 95% band.
- ~200k bonds/s pricing; 149 ms refit; 90 s end-to-end.
- **Six independent markets:** cov90 0.900±0.001, worst-group gap 2.2±1.1pp, post-shock 0.899±0.003. PRISM beats last-trade on every seed (fair MAE 0.25 vs 0.76).

Synthetic universe (latent truth known), generated differently from the model.

## 7. Trade-Off Analysis & Scalability Limits
- An exact sparse posterior over MCMC: deterministic and fast, but it needs Gaussian conditionals.
- The model's own fair-value bands improved from 77% to 85–88% coverage against the truth by fixing diagnosed causes. The rest comes from plugging in hyper-parameters and is reported; the guarantee lives on observable prints.
- At 10× scale the bottlenecks are the per-bond variance solve and empirical-Bayes refits; remedies: selected inversion, analytic gradients, sharding by sector.

## 8. AI Assistance Audit Log
Tooling: Claude Code; every result verified by running.
- **Flawed model:** the AI made issuer credit static, so fair-value bands covered 64%. Fix: issuer random-walk states (forcing a sparse factorisation).
- **Wrong test assumption:** the AI claimed five identical +150% prints would be rejected; consistent prints are information, so the test uses an isolated print.
- **Bug:** infinite ACI quantiles in thin groups inflated widths to 31.7px; published bands are now capped at ±8 sd.
- **Wrong diagnosis:** the AI blamed v1's 77% fair coverage on curve extrapolation. Measuring against the engine's curve changed nothing; per-cause ablation found the real causes: liquidity-dependent noise, lagging uniform knots, and curve error on liquid bonds.
- **Vacuous test:** the first Student-t jump test passed for Gaussian increments too, because liquid issuers absorbed the jump. Rewritten with a quiet issuer: Gaussian misses by >3 sd, Student-t <1 sd.

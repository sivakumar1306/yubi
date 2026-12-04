**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration (PRISM)
**Candidate Name:** _[Full Name]_
**Institution & Roll Identifier:** _VIT | [Roll Number]_
**GitHub Repository Link:** https://github.com/sivakumar1306/yubi
**Target Commit Hash:** _[frozen SHA]_

## 1. Problem Definition
Most Indian corporate bonds rarely or never trade, yet need a fair value and an *honest* confidence statement. Prints are sparse, stale and noisy (odd-lots, fat-fingers, distressed blocks), so information must be borrowed across issuer, sector and rating. Confidence must hold for illiquid bonds and through credit shocks.

## 2. Solution Approach
1. Every close: fit the G-Sec curve, then convert prints into z-spreads.
2. Score yesterday's valuations against today's prints. The realised errors feed the calibrator.
3. Refit a hierarchical model (rating → sector → issuer → bond) that rolls stale prints forward using sector factors.
4. The analyst sees price, YTM, spread, nested 50/80/90/95% price bands, a confidence grade and a spread attribution. New issues and new issuers can be priced from a term sheet.

**Trade-offs:**
- An interpretable Bayesian structure over a black-box ML model.
- A conformal layer on top, because model intervals are overconfident (84% realised at a nominal 90%).
- An exact daily refit (111 ms) over approximate streaming updates.

## 3. User Interface
- A FastAPI service and dashboard: screener with liquidity filters, valuation card with price bands and attribution, and a term-sheet pricer.
- An HTML backtest report: reliability curves, coverage by regime and through the shock.

## 4. System Architecture & Technical Approach
- **Model:** `log s = x'β + u_issuer(t) + v_bond + F_sector(t) + ε`.
  - β: rating ladder (quadratic plus pooled dummies), sector, rating-dependent tenor slope, security, size.
  - u: issuer credit random walk. F: sector random walk anchored at today, which rolls stale prints forward jointly.
  - ε: Student-t₄ (fitted by EM) with `Var = (σ_P/(DV01·ŝ))² + ρ·age`, so short-dated and stale prints count less.
- **Solver:** exact Gaussian posterior via sparse symmetric LU (P≈2,500). Seven hyper-parameters by empirical Bayes (closed-form marginal likelihood).
- **Calibration:** normalised scores, Mondrian split-conformal per liquidity regime, and Adaptive Conformal Inference. Price is monotone in spread, so coverage transfers exactly to price bands.
- **Bond math:** six day counts (incl. SEBI ACT/ACT and ICMA), backward schedules with EOM and stubs, vectorised cash-flow book.

## 5. Invariants, Concurrency & Edge Conditions
68 automated tests prove:
- Exact closed-form price parity (rel 1e-13). YTM∘price is the identity; price falls strictly as yield rises; 0≤AI<coupon (Hypothesis).
- Extra data never raises posterior variance; results are deterministic and order-invariant.
- Bands are nested and strictly causal. The ACI deterministic coverage bound holds under an adversarial shift.
- Snapshots are immutable and swapped atomically (no torn reads).

Edge cases: coupon-date/pre-issue/maturity settlement, zero coupons, negative-spread prints, no data, unseen issuer/bond, fat-fingers, NBFC/HFC contagion shock.

## 6. Empirical Benchmarks
Seed 7: 605 bonds, 110 issuers, 12,655 prints scored out-of-sample, 4 vCPU.

| | MAE next print | MAE fair value | cov90 | width90 | interval score |
|---|---|---|---|---|---|
| **PRISM** | **0.216** | **0.373** | **0.898** | **0.96** | **1.94** |
| Last-trade | 0.335 | 0.859 | 0.899 | 4.09 | 5.07 |
| Matrix | 0.936 | 1.809 | 0.891 | 5.98 | 7.24 |

- Coverage: 0.498/0.799/0.898/0.947.
- Worst liquidity-group gap: 6.7pp (global conformal 15.4pp).
- 90% coverage in the 30 days after the shock: 0.901 (model-only 0.766).
- 98.9% of adversarial prints fall outside the 95% band.
- 260k bonds/s pricing; 111 ms refit; 80 s end-to-end.

Synthetic universe (latent truth known); its generating process deliberately differs from the model.

## 7. Trade-Off Analysis & Scalability Limits
- An exact sparse posterior over MCMC: deterministic and fast, but it needs Gaussian conditionals.
- Model fair-value bands are ~77% calibrated against the truth (reported honestly); the guarantee lives on observable prints.
- At 10× scale the bottleneck is the per-bond variance solve and the empirical-Bayes refits. Remedies: selected inversion or CHOLMOD, analytic gradients, refitting only changed sectors, and sharding by sector.

## 8. AI Assistance Audit Log
Tooling: Claude Code (Anthropic); every result verified by running.
- **Flawed model:** the AI made issuer credit static. Fair-value 90% bands covered only 64%, because the simulator's issuer random walk was being averaged over the window. Fix: issuer random-walk states, which forced a dense → sparse factorisation. Coverage rose to ~77–81%, and estimated drift matched the truth (2.0e-5 vs 1.6e-5).
- **Wrong test assumption:** the AI claimed five identical +150% prints would be rejected. Consistent prints are information and get absorbed by the bond random effect, so the test was changed to an isolated print.
- **Bugs:**
  - A NumPy-string enum coercion crashed the benchmark.
  - Infinite ACI quantiles in thin groups inflated the mean width to 31.7px. Fix: cap published bands at ±8 sd while the ACI state stays uncapped.

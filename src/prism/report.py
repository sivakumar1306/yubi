"""Self-contained HTML backtest report (static charts embedded as base64 PNG)."""

from __future__ import annotations

import base64
import io
import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .engine import LIQ_GROUPS  # noqa: E402

# reference categorical palette, fixed slot order (validated; see README)
C = {
    "s1": "#257de0",
    "s2": "#f47230",
    "s3": "#00b894",
    "s4": "#f2a600",
    "text": "#191919",
    "mute": "#666666",
    "grid": "#e6e6e6",
}
ABL = [
    ("gaussian", "Bayesian only (no conformal)", C["s2"]),
    ("split_global", "Split conformal (global)", C["s4"]),
    ("mondrian", "Mondrian conformal", C["s3"]),
    ("mondrian_aci", "Mondrian + ACI (PRISM)", C["s1"]),
]
METH = [("prism", "PRISM", C["s1"]), ("last_trade", "Last-trade carry", C["s2"]), ("matrix", "Matrix pricing", C["s3"])]


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, loc="left", fontsize=11, color=C["text"], fontweight="bold")
    ax.set_xlabel(xlabel, color=C["mute"], fontsize=9)
    ax.set_ylabel(ylabel, color=C["mute"], fontsize=9)
    ax.grid(True, color=C["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C["grid"])
    ax.tick_params(colors=C["mute"], labelsize=8)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def charts(res, sim) -> dict[str, str]:
    t, s = res.trades, res.summary
    ev = t["day"] >= s["eval_from_day"]
    out = {}
    levels = [0.5, 0.8, 0.9, 0.95]

    # 1. reliability diagram
    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.plot([0.45, 1], [0.45, 1], color=C["mute"], lw=1, ls="--", label="Perfect calibration")
    for key, lab, col in ABL:
        ys = [s["calibration_ablation"][key][str(lv)] for lv in levels]
        ax.plot(levels, ys, marker="o", ms=6, lw=2, color=col, label=lab)
    _style(ax, "Reliability: nominal vs realised coverage", "Nominal level", "Realised coverage (next-day prints)")
    ax.legend(fontsize=8, frameon=False)
    out["reliability"] = _png(fig)

    # 2. coverage at 90% by liquidity group, per ablation
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    g = t["group"][ev]
    width = 0.2
    xs = np.arange(len(LIQ_GROUPS))
    for i, (key, lab, col) in enumerate(ABL):
        vals = [np.mean(t[f"abl_{key}_0.9"][ev][g == gi]) if (g == gi).any() else np.nan for gi in xs]
        ax.bar(xs + (i - 1.5) * width, vals, width * 0.9, color=col, label=lab)
        if key == "mondrian_aci":  # 95% Wilson interval: is the gap statistically real?
            from .backtest import wilson

            ci = [wilson(int(t[f"abl_{key}_0.9"][ev][g == gi].sum()), int((g == gi).sum())) for gi in xs]
            ax.errorbar(
                xs + (i - 1.5) * width,
                vals,
                yerr=[
                    [v - c[0] for v, c in zip(vals, ci, strict=True)],
                    [c[1] - v for v, c in zip(vals, ci, strict=True)],
                ],
                fmt="none",
                ecolor=C["text"],
                elinewidth=1,
                capsize=3,
            )
    ax.axhline(0.9, color=C["text"], lw=1, ls="--")
    ax.set_xticks(xs, [f"{n}\n(n={int((g == i).sum())})" for i, n in enumerate(LIQ_GROUPS)])
    ax.set_ylim(0.4, 1.0)
    _style(ax, "90% coverage by liquidity regime", "Business days since last print", "Realised coverage")
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    out["group_cov"] = _png(fig)

    # 3. rolling coverage through the shock
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    days = np.unique(t["day"])
    for key, lab, col in ABL:
        v = t[f"abl_{key}_0.9"]
        daily = np.array([v[t["day"] == d].mean() for d in days])
        n = np.array([(t["day"] == d).sum() for d in days])
        k = 15
        roll = np.array(
            [
                np.sum(daily[max(0, i - k + 1) : i + 1] * n[max(0, i - k + 1) : i + 1])
                / np.sum(n[max(0, i - k + 1) : i + 1])
                for i in range(len(days))
            ]
        )
        ax.plot(days, roll, lw=2, color=col, label=lab)
    if sim.config.shock_day is not None:
        ax.axvline(sim.config.shock_day, color=C["text"], lw=1, ls=":")
        ax.text(sim.config.shock_day + 1, 0.97, "NBFC/HFC credit shock", fontsize=8, color=C["text"], va="top")
    ax.axhline(0.9, color=C["mute"], lw=1, ls="--")
    ax.set_ylim(0.5, 1.0)
    _style(ax, "Rolling 15-day 90% coverage through a regime break", "Business day", "Coverage")
    ax.legend(fontsize=7.5, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    out["rolling"] = _png(fig)

    # 4. fair value MAE by group (latent truth)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    fv = s["fair_value"]["by_group"]
    names = [n for n in LIQ_GROUPS if n in fv]
    xs = np.arange(len(names))
    for i, (key, lab, col) in enumerate(METH):
        k = {"prism": "prism_mae_px", "last_trade": "lt_mae_px", "matrix": "mx_mae_px"}[key]
        ax.bar(xs + (i - 1) * 0.27, [fv[n][k] for n in names], 0.25, color=col, label=lab)
    ax.set_xticks(xs, names)
    _style(ax, "Fair-value error vs latent truth", "Liquidity regime", "Mean |price error| (per 100 face)")
    ax.legend(fontsize=8, frameon=False)
    out["fair_mae"] = _png(fig)

    # 5. example illiquid bond
    ex = res.example
    if ex.get("day"):
        fig, ax = plt.subplots(figsize=(8.5, 3.6))
        d = np.array(ex["day"])
        m = np.array(ex["m"])
        sd = np.array(ex["sd"])
        q = np.array(ex.get("q90", [1.645] * len(d)))
        q = np.where(np.isfinite(q), q, 4.0)
        ax.fill_between(
            d, np.exp(m - q * sd), np.exp(m + q * sd), color=C["s1"], alpha=0.18, lw=0, label="PRISM 90% band"
        )
        ax.plot(d, np.exp(m), color=C["s1"], lw=2, label="PRISM estimate")
        ax.plot(d, np.exp(np.array(ex["truth"])), color=C["text"], lw=1.2, ls="--", label="Latent fair spread (sim)")
        sel = t["bond"] == ex["bond"]
        if sel.any():
            ax.scatter(
                t["day"][sel],
                np.exp(t["y"][sel]),
                s=36,
                color=C["s2"],
                edgecolor="white",
                lw=1.5,
                zorder=5,
                label="Prints",
            )
        if sim.config.shock_day is not None:
            ax.axvline(sim.config.shock_day, color=C["mute"], lw=1, ls=":")
        _style(ax, f"Illiquid bond {ex['bond_id']}: estimate, band and sparse prints", "Business day", "Z-spread (bps)")
        ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper left")
        out["example"] = _png(fig)

    # 6. PIT histogram
    from scipy.stats import norm

    okp = ev & np.isfinite(t["y"]) & (t["flag"] == 0)
    u = norm.cdf((t["y"][okp] - t["m"][okp]) / t["sd"][okp])
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.hist(u, bins=20, range=(0, 1), color=C["s1"], edgecolor="white", linewidth=2)
    ax.axhline(len(u) / 20, color=C["text"], ls="--", lw=1)
    _style(ax, "PIT of Bayesian predictive (pre-conformal)", "PIT value", "Count")
    out["pit"] = _png(fig)

    # 7. width vs staleness
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    w = (t["hi_0.9"] - t["lo_0.9"])[ev]
    ds = np.where(t["group"][ev] == 4, -1, 0)
    meds = [np.median(w[g == gi]) if (g == gi).any() else np.nan for gi in range(len(LIQ_GROUPS))]
    ax.bar(np.arange(len(LIQ_GROUPS)), meds, 0.6, color=C["s1"])
    ax.set_xticks(np.arange(len(LIQ_GROUPS)), LIQ_GROUPS)
    _style(ax, "Median 90% band width grows with staleness", "Liquidity regime", "Price points")
    del ds
    out["width"] = _png(fig)

    # 8. latency
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ft = np.asarray(res.timings["fit"]) * 1e3
    n_eb = len(res.timings["hyper"])
    ax.hist(np.sort(ft)[: len(ft) - n_eb], bins=30, color=C["s1"], edgecolor="white", linewidth=1)
    _style(ax, f"Daily posterior refit latency (excl. {n_eb} EB re-estimation days)", "ms", "Days")
    out["latency"] = _png(fig)
    return out


def _tbl(rows, header):
    h = "".join(f"<th>{x}</th>" for x in header)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def _p(x, d=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def render_html(res, sim, runtime_s: float) -> str:
    s = res.summary
    ch = charts(res, sim)
    img = lambda k: f'<img src="data:image/png;base64,{ch[k]}">' if k in ch else ""  # noqa: E731
    ec = s["exec_comparison"]
    t1 = _tbl(
        [
            [
                n,
                _p(ec[k]["mae_px"]),
                _p(ec[k]["median_ae_px"]),
                _p(ec[k]["mae_spread_bps"], 1),
                _p(ec[k]["cov90"]),
                _p(ec[k]["width90_px"]),
                _p(ec[k]["interval_score90"]),
            ]
            for k, n, _ in METH
        ],
        ["Method", "MAE (px)", "Median AE (px)", "MAE (bps)", "90% coverage", "90% width (px)", "Interval score"],
    )
    fv = s["fair_value"]
    t2 = _tbl(
        [[n, _p(fv[k]["mae_log_spread"], 4), _p(fv[k]["mae_px"]), _p(fv[k]["rmse_px"])] for k, n, _ in METH],
        ["Method", "MAE log-spread", "MAE px", "RMSE px"],
    )
    ab = s["calibration_ablation"]
    t3 = _tbl(
        [
            [lab]
            + [_p(ab[k][str(lv)]) for lv in (0.5, 0.8, 0.9, 0.95)]
            + [_p(ab[k]["worst_group_abs_gap90"]), _p(s.get("shock_window_cov90", {}).get(k))]
            for k, lab, _ in ABL
        ],
        ["Interval layer", "50%", "80%", "90%", "95%", "Worst-group |gap| @90", "Shock window @90"],
    )
    eg = s["exec_by_group"]
    t4 = _tbl(
        [
            [
                g,
                v["n"],
                _p(v["prism_cov90"]),
                f"[{_p(v['prism_cov90_ci95'][0])}, {_p(v['prism_cov90_ci95'][1])}]",
                _p(v["prism_width90"]),
                _p(v["prism_mae_px"]),
                _p(v["lt_mae_px"]),
                _p(v["mx_mae_px"]),
            ]
            for g, v in eg.items()
        ],
        [
            "Regime",
            "n prints",
            "PRISM cov90",
            "95% CI (Wilson)",
            "PRISM width90",
            "PRISM MAE",
            "Last-trade MAE",
            "Matrix MAE",
        ],
    )
    bc = fv["prism"].get("bayes_coverage", {})
    t5 = _tbl(
        [
            ["Bayesian posterior (latent truth)"]
            + [_p(bc.get(str(lv))) for lv in (0.5, 0.8, 0.9, 0.95)]
            + [_p(fv["prism"].get("mean_sq_std_error"))]
        ],
        ["Band", "50%", "80%", "90%", "95%", "E[z^2] (ideal 1)"],
    )
    rob = s.get("robustness")
    t6 = ""
    if rob:
        ag = rob["aggregate"]
        names = [
            ("cov90", "90% band coverage (next-day prints)"),
            ("worst_group_gap90", "Worst liquidity-group gap @90"),
            ("shock_cov90", "90% coverage, 30d after shock"),
            ("bayes_fair_cov90", "Bayesian 90% coverage of latent truth"),
            ("shock_cov90_model_only", "Model-only 90% coverage, 30d after shock"),
            ("fair_mae_px", "PRISM fair-value MAE (px)"),
            ("lt_fair_mae_px", "Last-trade fair-value MAE (px)"),
            ("is90", "PRISM interval score @90"),
            ("lt_is90", "Last-trade interval score @90"),
        ]
        t6 = (
            f"<h2>7. Robustness across {len(rob['seeds'])} independent markets</h2>"
            + _tbl(
                [[lab, _p(ag[k]["mean"]), _p(ag[k]["sd"]), _p(ag[k]["min"]), _p(ag[k]["max"])] for k, lab in names],
                ["Metric", "mean", "sd", "min", "max"],
            )
            + '<p class="m">Each seed draws a new universe, liquidity profile, adversarial prints and shock date '
            "(<code>python -m prism robustness</code>).</p>"
        )
    lat = s["latency_ms"]
    hyper = json.dumps(s["hyper_final"], indent=1)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>PRISM backtest report</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;color:#191919;max-width:1180px;margin:24px auto;padding:0 20px}}
h1{{font-size:22px;margin-bottom:2px}} h2{{font-size:16px;margin-top:30px;border-bottom:1px solid #e6e6e6;padding-bottom:4px}}
.m{{color:#666}} table{{border-collapse:collapse;margin:10px 0;font-size:13px}} th,td{{padding:5px 10px;border-bottom:1px solid #eee;text-align:right}}
th:first-child,td:first-child{{text-align:left}} th{{color:#666;font-weight:600}} .g{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
img{{max-width:100%}} .k{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:14px 0}}
.k div{{border:1px solid #e6e6e6;border-radius:8px;padding:10px}} .k b{{display:block;font-size:22px}} pre{{background:#f6f6f6;padding:10px}}</style></head><body>
<h1>PRISM - walk-forward backtest</h1>
<div class="m">Generated {now} · simulated INR corporate universe: {s["n_bonds"]} bonds / {s["n_issuers"]} issuers / {s["n_prints_total"]} prints ·
seed {sim.config.seed} · {s["n_scored_prints"]} out-of-sample prints scored from day {s["eval_from_day"]} · end-to-end runtime {runtime_s:.1f}s</div>
<div class="k"><div><span class="m">90% band coverage (next-day prints)</span><b>{100 * s["prism_exec"]["0.9"]["coverage"]:.1f}%</b></div>
<div><span class="m">Fair-value MAE vs last-trade</span><b>{fv["prism"]["mae_px"]:.3f} vs {fv["last_trade"]["mae_px"]:.3f}</b></div>
<div><span class="m">Worst liquidity-group gap @90</span><b>{100 * (ab["mondrian_aci"]["worst_group_abs_gap90"] or 0):.1f} pp</b></div>
<div><span class="m">Daily refit p50 / p95</span><b>{lat["daily_fit_p50"]:.0f} / {lat["daily_fit_p95"]:.0f} ms</b></div></div>
<h2>1. Accuracy on observable next-day prints</h2>{t1}
<p class="m">Every print on day d+1 is scored against the snapshot published at the close of day d (strictly causal). Interval widths for the baselines use their own rolling split-conformal residual quantiles, so all three methods are calibrated; PRISM wins by sharpness (interval score).</p>
<h2>2. Calibration ablation</h2>{t3}
<div class="g">{img("reliability")}{img("group_cov")}</div>{img("rolling")}
<p class="m">Same point predictions, different interval layers. The model's own Gaussian intervals cover {100 * ab["gaussian"]["0.9"]:.1f}% at 90% overall but miss by up to {100 * (ab["gaussian"]["worst_group_abs_gap90"] or 0):.1f} pp inside a liquidity regime (real print noise is heavy-tailed and dealer-specific). Global conformal fixes the average but not the illiquid tail; Mondrian conformal fixes per-regime coverage; ACI restores coverage after the regime break.</p>
<h2>3. By liquidity regime</h2>{t4}<div class="g">{img("width")}{img("pit")}</div>
<h2>4. Latent fair value (simulation-only diagnostic)</h2>{t2}{img("fair_mae")}
<p class="m">Calibration of the Bayesian fair-value bands against the latent fair value - a quantity no real desk can observe (truth measured against the engine's fitted curve). These are the model's own posterior bands, with no conformal correction. Observable cross-check: two prints of the same bond on the same day share the valuation error but not the print noise, so the mean cross-product of their residuals estimates the true error variance model-free; its ratio to the model's variance is {_p(s.get("fair_variance_calibration", {}).get("kappa_final"))} over {s.get("fair_variance_calibration", {}).get("pairs_used", 0):,} same-day pairs (liquid bonds only; reported, not applied).</p>{t5}
{img("example")}
<h2>5. Adversarial prints</h2><p>{s["adversarial_prints"]["n"]} fat-finger / distressed prints in the evaluation window; {100 * s["adversarial_prints"].get("outside_prism_95_band", float("nan")):.1f}% fall outside PRISM's 95% band (i.e. are flagged), and robust IRLS weights (Gaussian within 3 sd, vanishing influence beyond) remove their pull on the fit.</p>
<h2>6. Performance</h2><div class="g">{img("latency")}<pre>{json.dumps(lat, indent=1)}\n\nEmpirical-Bayes hyper-parameters (final):\n{hyper}</pre></div>{t6}
</body></html>"""

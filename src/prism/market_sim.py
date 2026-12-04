"""Synthetic Indian corporate-bond market with *known ground truth*.

Why simulate? Illiquid valuation can only be scored against trades that do
happen. A simulator with a latent fair value lets us evaluate both

* the observable target (next trade price; the only thing a real desk sees), and
* the latent target (true fair value; impossible to observe in production),

and lets the test-suite inject adversarial structure on demand: fat-finger
prints, distressed block sales, odd-lot retail noise and an IL&FS-style
(Sep-2018) NBFC/HFC contagion shock with a volatility regime change.

The generating process is deliberately *not* the model PRISM fits (multiplicative
spreads, liquidity-dependent bid/ask, issuer random walks, heavy-tailed prints),
so backtest results measure generalisation, not self-consistency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from .bond import RATINGS, Bond
from .curve import NSSCurve
from .daycount import DayCount
from .pricing import BondBook, clean_from_spread
from .schedule import add_months

SECTORS = ("PSU", "Bank", "NBFC", "HFC", "Infra", "Manufacturing", "Realty", "MFI")
SECTOR_MULT = {
    "PSU": 0.8,
    "Bank": 0.9,
    "NBFC": 1.15,
    "HFC": 1.2,
    "Infra": 1.1,
    "Manufacturing": 1.0,
    "Realty": 1.35,
    "MFI": 1.3,
}
RATING_BASE_BPS = np.array([55, 85, 110, 140, 185, 230, 290, 360, 440, 540], float)
RATING_PROBS = np.array([0.22, 0.14, 0.14, 0.10, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04])

TRADE_NORMAL, TRADE_FAT_FINGER, TRADE_DISTRESSED = 0, 1, 2


@dataclass
class SimConfig:
    seed: int = 7
    n_issuers: int = 120
    n_days: int = 300
    start: date = date(2025, 1, 1)
    shock_day: int | None = 215
    shock_sectors: tuple[str, ...] = ("NBFC", "HFC")
    contagion_sectors: tuple[str, ...] = ("Realty", "MFI")
    shock_size: float = 0.35  # log-spread jump (~ +42%)
    fat_finger_prob: float = 0.004
    distressed_prob: float = 0.003
    retail_share: float = 0.30
    liquidity_intercept: float = -3.4
    new_issue_share: float = 0.08


@dataclass
class TradeTape:
    day: np.ndarray  # int business-day index
    bond: np.ndarray  # int bond index
    clean: np.ndarray  # traded clean price
    size_cr: np.ndarray  # notional, INR crore
    retail: np.ndarray  # bool: odd-lot retail ticket (< 1 cr)
    flag: np.ndarray  # diagnostics only, NEVER visible to the engine

    def __len__(self) -> int:
        return len(self.day)

    def select(self, mask: np.ndarray) -> "TradeTape":
        return TradeTape(*(getattr(self, f)[mask] for f in ("day", "bond", "clean", "size_cr", "retail", "flag")))


@dataclass
class SimResult:
    config: SimConfig
    dates: list[date]
    bonds: list[Bond]
    gov_bonds: list[Bond]
    gov_clean: np.ndarray  # (n_days, n_gov)
    trades: TradeTape
    true_spread: np.ndarray  # (n_days, n_bonds) bps, NaN when not alive
    fair_clean: np.ndarray  # (n_days, n_bonds)
    true_curves: list[NSSCurve]
    meta: dict = field(default_factory=dict)

    def alive(self, day: int) -> np.ndarray:
        return np.isfinite(self.true_spread[day])


def business_days(start: date, n: int) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(cfg: SimConfig | None = None) -> SimResult:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = business_days(cfg.start, cfg.n_days)
    nD = cfg.n_days

    # ------------------------------------------------------------ risk-free curve
    mu = np.array([0.0715, -0.0060, -0.0050, 0.0030])
    vol = np.array([0.00030, 0.00040, 0.00050, 0.00040])
    p = mu.copy()
    curves = []
    for _ in range(nD):
        curves.append(NSSCurve(p[0], p[1], p[2], p[3], 1.8, 6.0))
        p = p + 0.02 * (mu - p) + vol * rng.standard_normal(4)

    gov_bonds = []
    for k, ten in enumerate((1.5, 2, 3, 4, 5, 7, 10, 14, 20, 30)):
        iss = cfg.start - timedelta(days=365)
        mat = add_months(cfg.start, int(round(ten * 12)))
        gov_bonds.append(
            Bond(f"GS{k:02d}", "GOI", iss, mat, 0.07, 2, DayCount.THIRTY_360, sector="Sovereign", rating="AAA")
        )

    # ------------------------------------------------------------------ issuers
    nI = cfg.n_issuers
    iss_sector = rng.choice(len(SECTORS), nI)
    iss_grade = rng.choice(len(RATINGS), nI, p=RATING_PROBS)
    psu = iss_sector == SECTORS.index("PSU")
    iss_grade[psu] = rng.choice([0, 1], psu.sum(), p=[0.8, 0.2])
    iss_u = rng.normal(0, 0.18, nI)
    iss_size = rng.standard_normal(nI)

    # -------------------------------------------------------------------- bonds
    bonds: list[Bond] = []
    b_iss, b_e, b_liq, b_halfspr, b_noise, b_static = [], [], [], [], [], []
    freq_choices, freq_p = (1, 2, 4), (0.7, 0.25, 0.05)
    dc_choices = (DayCount.ACT_ACT_ISDA, DayCount.ACT_365F, DayCount.THIRTY_360, DayCount.ACT_ACT_ICMA)
    dc_p = (0.5, 0.35, 0.1, 0.05)
    tenors, ten_p = (2, 3, 5, 7, 10, 15), (0.12, 0.25, 0.28, 0.15, 0.13, 0.07)
    for k in range(nI):
        nb = int(min(12, 1 + rng.poisson(4.0 * np.exp(0.35 * iss_size[k]))))
        for _ in range(nb):
            g = int(iss_grade[k])
            if rng.random() < cfg.new_issue_share:
                lo_d = min(20, nD // 3)
                issue = dates[int(rng.integers(lo_d, max(lo_d + 1, nD - 40)))]
            else:
                issue = cfg.start - timedelta(days=int(rng.integers(30, 5 * 365)))
            for _attempt in range(20):
                ten = int(rng.choice(tenors, p=ten_p))
                mat = add_months(issue, 12 * ten)
                if mat > cfg.start + timedelta(days=150):
                    break
            else:
                mat = add_months(cfg.start, 24)
            sector = SECTORS[iss_sector[k]]
            secured = bool(rng.random() < 0.4)
            size = float(np.exp(np.log(300) + 0.3 * iss_size[k] + 0.6 * rng.standard_normal()))
            idx = len(bonds)
            e = rng.normal(0, 0.06)
            zsize = (np.log(size) - np.log(300)) / 0.67
            static = (
                np.log(RATING_BASE_BPS[g]) + np.log(SECTOR_MULT[sector]) + iss_u[k] + e - 0.08 * secured - 0.05 * zsize
            )
            approx_y = 0.0715 + np.exp(static) * 1e-4 + rng.normal(0, 0.003)
            coupon = round(max(approx_y, 0.04) * 2000) / 2000  # nearest 5bp
            bonds.append(
                Bond(
                    bond_id=f"INE{k:03d}{idx:04d}",
                    issuer_id=f"ISS{k:03d}",
                    issue_date=issue,
                    maturity=mat,
                    coupon=coupon,
                    freq=int(rng.choice(freq_choices, p=freq_p)),
                    day_count=dc_choices[int(rng.choice(4, p=dc_p))],
                    sector=sector,
                    rating=RATINGS[g],
                    secured=secured,
                    issue_size_cr=round(size, 1),
                )
            )
            liq = 0.6 * iss_size[k] + 0.5 * zsize - 0.12 * g + rng.normal(0, 0.7)
            b_iss.append(k)
            b_e.append(e)
            b_liq.append(liq)
            b_static.append(static)
            illiq = _sigmoid(-liq)
            b_halfspr.append(0.04 + 0.22 * illiq)
            b_noise.append(0.05 + 0.18 * illiq)
    nB = len(bonds)
    b_iss = np.array(b_iss)
    b_liq = np.array(b_liq)
    b_static = np.array(b_static)
    b_halfspr = np.array(b_halfspr)
    b_noise = np.array(b_noise)
    b_sector = np.array([SECTORS.index(b.sector) for b in bonds])
    b_grade = np.array([b.grade for b in bonds])
    kappa = 0.10 + 0.015 * b_grade
    p_trade = _sigmoid(cfg.liquidity_intercept + 1.3 * b_liq)

    book = BondBook(bonds)
    gbook = BondBook(gov_bonds)
    issue_ord = book.issue_ord
    mat_ord = book.maturity_ord

    # ------------------------------------------------------- latent dynamics
    nS = len(SECTORS)
    F = np.zeros(nS)
    iss_rw = np.zeros(nI)  # issuer credit random walk
    f_vol = np.full(nS, 0.006)
    shocked = np.array([s in cfg.shock_sectors for s in SECTORS])
    contag = np.array([s in cfg.contagion_sectors for s in SECTORS])

    true_spread = np.full((nD, nB), np.nan)
    fair_clean = np.full((nD, nB), np.nan)
    gov_clean = np.zeros((nD, len(gov_bonds)))
    T_day, T_bond, T_px, T_size, T_ret, T_flag = [], [], [], [], [], []

    for d, dt in enumerate(dates):
        if cfg.shock_day is not None and d == cfg.shock_day:
            F[shocked] += cfg.shock_size
            F[contag] += cfg.shock_size * 0.3
            f_vol[shocked | contag] *= 2.0
        if d > 0:
            F += f_vol * rng.standard_normal(nS)
            iss_rw += 0.004 * rng.standard_normal(nI)
        curve = curves[d]
        # government quotes
        gfb = gbook.flows(np.arange(len(gov_bonds)), dt)
        gov_clean[d] = clean_from_spread(curve, gfb, np.zeros(len(gov_bonds))) + rng.normal(0, 0.005, len(gov_bonds))

        o = dt.toordinal()
        alive = (issue_ord <= o) & (mat_ord - o > 36)  # stop quoting ~5 weeks before maturity
        idx = np.nonzero(alive)[0]
        if len(idx) == 0:
            continue
        trem = (mat_ord[idx] - o) / 365.0
        L = b_static[idx] + kappa[idx] * np.log(np.maximum(trem, 0.25) / 3.0) + F[b_sector[idx]] + iss_rw[b_iss[idx]]
        s = np.exp(L)
        fb = book.flows(idx, dt)
        clean = clean_from_spread(curve, fb, s)
        true_spread[d, idx] = s
        fair_clean[d, idx] = clean

        # ------------------------------------------------------------- trades
        hit = rng.random(len(idx)) < p_trade[idx]
        for j_loc in np.nonzero(hit)[0]:
            j = idx[j_loc]
            n_tr = 1 + rng.poisson(0.8 if p_trade[j] > 0.15 else 0.2)
            for _ in range(n_tr):
                retail = rng.random() < cfg.retail_share
                side = 1.0 if rng.random() < 0.5 else -1.0
                sd = b_noise[j] * (2.0 if retail else 1.0)
                px = clean[j_loc] + side * b_halfspr[j] * (1.5 if retail else 1.0) + rng.normal(0, sd)
                flag = TRADE_NORMAL
                u = rng.random()
                if u < cfg.fat_finger_prob:
                    px *= 1.0 + rng.choice([-1, 1]) * rng.uniform(0.03, 0.08)
                    flag = TRADE_FAT_FINGER
                elif u < cfg.fat_finger_prob + cfg.distressed_prob:
                    px -= rng.uniform(1.0, 3.0)
                    flag = TRADE_DISTRESSED
                size = rng.uniform(0.1, 0.99) if retail else float(np.exp(np.log(5) + 0.8 * rng.standard_normal()))
                T_day.append(d)
                T_bond.append(j)
                T_px.append(px)
                T_size.append(size)
                T_ret.append(retail)
                T_flag.append(flag)

    tape = TradeTape(
        np.array(T_day, int),
        np.array(T_bond, int),
        np.array(T_px, float),
        np.array(T_size, float),
        np.array(T_ret, bool),
        np.array(T_flag, int),
    )
    meta = {"p_trade": p_trade, "issuer_u": iss_u, "bond_liq": b_liq, "shock_day": cfg.shock_day}
    return SimResult(cfg, dates, bonds, gov_bonds, gov_clean, tape, true_spread, fair_clean, curves, meta)

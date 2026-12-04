"""REST API + analyst dashboard over the latest published valuation snapshot.

The snapshot is immutable; a reload swaps one reference under a lock, so
in-flight requests always read one consistent snapshot (no torn reads).
"""

from __future__ import annotations

import json
import pickle
import threading
from datetime import date
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, field_validator

from .bond import RATINGS, Bond
from .daycount import DayCount
from .engine import LIQ_GROUPS, ValuationSnapshot
from .pricing import clean_from_spread

WEB_DIR = Path(__file__).parent / "web"


class TermSheet(BaseModel):
    issuer_id: str = Field("NEWCO", description="Existing issuer id borrows its credit posterior")
    sector: str = "NBFC"
    rating: str = "AA"
    coupon: float = Field(0.085, ge=0.0, le=0.5)
    maturity: date
    freq: int = 1
    day_count: DayCount = DayCount.ACT_ACT_ISDA
    secured: bool = True
    issue_size_cr: float = Field(500.0, gt=0)
    ticket: str = "institutional"

    @field_validator("rating")
    @classmethod
    def _rating(cls, v):
        if v not in RATINGS:
            raise ValueError(f"rating must be one of {RATINGS}")
        return v

    @field_validator("freq")
    @classmethod
    def _freq(cls, v):
        if v not in (0, 1, 2, 4, 12):
            raise ValueError("freq must be one of 0,1,2,4,12")
        return v


class SnapshotStore:
    def __init__(self, snap: ValuationSnapshot, summary: dict | None = None):
        self._lock = threading.Lock()
        self.summary = summary or {}
        self.set(snap)

    def set(self, snap: ValuationSnapshot) -> None:
        listing = _listing(snap)
        with self._lock:
            self._snap, self._listing = snap, listing

    def get(self) -> tuple[ValuationSnapshot, list[dict]]:
        with self._lock:
            return self._snap, self._listing


def _listing(snap: ValuationSnapshot) -> list[dict]:
    rows = np.arange(len(snap.alive))
    fb = snap.book.flows(snap.alive, snap.date)
    mid = clean_from_spread(snap.curve, fb, np.exp(snap.m))
    out = []
    q90 = np.array([snap._q(LIQ_GROUPS[g]).get(0.9, 1.645) for g in snap.group])
    sd = np.sqrt(snap.var_inst)
    lo = clean_from_spread(snap.curve, fb, np.exp(np.minimum(snap.m + q90 * sd, 12.0)))
    hi = clean_from_spread(snap.curve, fb, np.exp(snap.m - q90 * sd))
    for r in rows:
        b = snap.book.bonds[snap.alive[r]]
        out.append(
            {
                "bond_id": b.bond_id,
                "issuer_id": b.issuer_id,
                "rating": b.rating,
                "sector": b.sector,
                "coupon": b.coupon,
                "maturity": b.maturity.isoformat(),
                "clean_price": round(float(mid[r]), 3),
                "z_spread_bps": round(float(np.exp(snap.m[r])), 1),
                "width90": round(float(hi[r] - lo[r]), 3),
                "liquidity_group": LIQ_GROUPS[snap.group[r]],
                "days_since_last_trade": int(snap.days_since[r]),
            }
        )
    return out


def create_app(snap: ValuationSnapshot, summary: dict | None = None, report_path: Path | None = None) -> FastAPI:
    store = SnapshotStore(snap, summary)
    app = FastAPI(title="PRISM - Illiquid Bond Valuation", version="1.0.0")
    app.state.store = store

    @app.get("/health")
    def health():
        s, lst = store.get()
        return {"status": "ok", "as_of": s.date.isoformat(), "bonds_valued": len(lst), "prints_in_window": s.post.n_obs}

    @app.get("/api/bonds")
    def bonds(q: str = "", rating: str = "", sector: str = "", group: str = "", limit: int = Query(200, ge=1, le=5000)):
        _, lst = store.get()
        ql = q.lower()
        res = [
            r
            for r in lst
            if (not ql or ql in r["bond_id"].lower() or ql in r["issuer_id"].lower())
            and (not rating or r["rating"] == rating)
            and (not sector or r["sector"] == sector)
            and (not group or r["liquidity_group"] == group)
        ]
        return {"count": len(res), "items": res[:limit]}

    @app.get("/api/value/{bond_id}")
    def value(bond_id: str, ticket: str = "institutional"):
        s, _ = store.get()
        idx = s.book.index.get(bond_id)
        if idx is None or idx not in s.pos:
            raise HTTPException(404, f"bond {bond_id} not valued as of {s.date}")
        out = s.value(idx, retail=(ticket == "retail"))
        # recent prints & issuer credit path for context
        out["issuer_credit_path"] = (
            s.model.issuer_path(s.post, s.model.issuer_index[out["issuer_id"]]).round(5).tolist()
        )
        return out

    @app.post("/api/value/term-sheet")
    def value_term_sheet(ts: TermSheet):
        s, _ = store.get()
        try:
            b = Bond(
                bond_id="ADHOC",
                issuer_id=ts.issuer_id,
                issue_date=s.date,
                maturity=ts.maturity,
                coupon=ts.coupon,
                freq=ts.freq,
                day_count=ts.day_count,
                sector=ts.sector,
                rating=ts.rating,
                secured=ts.secured,
                issue_size_cr=ts.issue_size_cr,
            )
            return s.value_term_sheet(b, retail=(ts.ticket == "retail"))
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/api/sectors")
    def sectors():
        s, _ = store.get()
        paths = s.model.sector_factor_path(s.post)
        return {
            "knot_ages_days": s.model.ages_F.tolist(),
            "factors": {k: v.round(5).tolist() for k, v in paths.items()},
        }

    @app.get("/api/model")
    def model_info():
        s, _ = store.get()
        return {
            "as_of": s.date.isoformat(),
            "hyper": s.post.hyper.as_dict(),
            "log_marginal": s.post.log_marginal,
            "fair_variance_kappa": s.kappa_fair,
            "conformal_quantiles": {
                g: {str(k): (None if not np.isfinite(v) else v) for k, v in q.items()} for g, q in s.quantiles.items()
            },
            "summary": store.summary,
        }

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        return (WEB_DIR / "index.html").read_text()

    @app.get("/report")
    def report():
        if report_path is None or not Path(report_path).exists():
            raise HTTPException(404, "no report generated yet - run `make run`")
        return FileResponse(report_path)

    return app


def load_app(artifacts: str | Path = "artifacts") -> FastAPI:
    a = Path(artifacts)
    with open(a / "snapshot.pkl", "rb") as fh:
        snap = pickle.load(fh)
    summary = json.loads((a / "summary.json").read_text()) if (a / "summary.json").exists() else {}
    return create_app(snap, summary, a / "report.html")

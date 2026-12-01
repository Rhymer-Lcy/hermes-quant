"""R14 (docs/research/ai_discovery_ledger.md): the 50/50 equity + CB forward-observation record,
and descriptive CB execution robustness for the R8 allocation. Read-only with respect to every
production file; writes only under results/research/forward/.

combined_5050.csv: the official equity paper curve (1M tier) and the official CB double-low paper
curve, combined 50/50, reset to 50/50 on each month's first trading day with 0.15% charged on the
moved amount. Rows dated on or before INCEPTION are historical reconstruction; later rows are
prospective. Re-running regenerates the whole file from the two official curves, so the record
needs no scheduled task; the rule is frozen by this file's committed content.

    python scripts/research/r14_forward_records.py            # forward record only
    python scripts/research/r14_forward_records.py --robust   # plus CB execution robustness
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hermes.paths import REPO_ROOT, RESULTS_DIR

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r8_allocation_robustness as r8  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "forward"
PROD = Path("F:/hermes-quant/results/paper")          # read only
INCEPTION = pd.Timestamp("2026-12-01")
TRANSFER = 0.0015


def combined_5050() -> dict:
    eq = pd.read_parquet(PROD / "curve_1000000.parquet")["equity"]
    cbc = pd.read_parquet(PROD / "cb_curve.parquet")["equity"]
    d = pd.DataFrame({"E": eq, "C": cbc}).dropna()
    book = r8.combine(d.pct_change().fillna(0.0), 0.5, "monthly", TRANSFER)
    out = pd.DataFrame({"E": d["E"] / d["E"].iloc[0], "C": d["C"] / d["C"].iloc[0], "B5050": book})
    out["phase"] = np.where(out.index <= INCEPTION, "reconstruction", "prospective")
    out.to_csv(OUT / "combined_5050.csv")
    res = {"inception": str(INCEPTION.date()), "first": str(out.index[0].date()),
           "last": str(out.index[-1].date()), "rows": len(out),
           "prospective_days": int((out["phase"] == "prospective").sum()),
           "reconstruction_return": {k: float(v.loc[:INCEPTION].iloc[-1] - 1) for k, v in out[["E", "C", "B5050"]].items()}}
    pro = out.loc[out.index >= out.index[out.index <= INCEPTION][-1]] if (out.index <= INCEPTION).any() else out
    if len(pro) > 1:
        res["prospective_return"] = {k: float(pro[k].iloc[-1] / pro[k].iloc[0] - 1) for k in ("E", "C", "B5050")}
    return res


def robustness() -> dict:
    """CB sleeve variants inside the R8 allocation (descriptive)."""
    from hermes.cb import data as cb
    from hermes.cb import signals as sig
    from hermes.cb.backtest import double_low_backtest
    from hermes.cb.paper import COST_PER_SIDE, FROZEN_FLOORS
    base = r8.curves(COST_PER_SIDE)
    bars, prem = cb.load_bars(), cb.load_premium()
    codes = sorted(set(bars["code"]) & set(prem["code"]))
    p = sig.panels(bars[bars["code"].isin(codes)], prem[prem["code"].isin(codes)])
    cc = p["close"]
    s = sig.month_end_signals(cc.index, "2018-01-01")
    _base, sa = sig.base_and_score(cc, p["em_close"], p["em_premium"])
    el = sig.apply_floor(_base, sig.turnover_metric(cc, p["volume"]), FROZEN_FLOORS)
    score = sa.where(el).loc[s].dropna(how="all").loc[:r8.END]
    idx = cc.index
    score = score[[idx.get_loc(t) + 2 < len(idx) for t in score.index]]
    late = score.copy()
    late.index = [idx[idx.get_loc(t) + 1] for t in score.index]          # decide one day later
    late = late[late.index.isin(idx)]
    out = {}
    variants = {"T+1 close, 5 bp": (score, COST_PER_SIDE), "T+2 close, 5 bp": (late, COST_PER_SIDE),
                "T+1 close, 15 bp": (score, 3 * COST_PER_SIDE), "T+2 close, 15 bp": (late, 3 * COST_PER_SIDE)}
    for name, (sc, cost) in variants.items():
        c = double_low_backtest(cc.loc[:r8.END], sc, 20, cost).equity
        r = base.copy()
        r["C"] = c.reindex(r.index).ffill().pct_change().fillna(0.0)
        out[name] = {"C": r8.stats((1 + r["C"]).cumprod()),
                     "5050_monthly": r8.stats(r8.combine(r, 0.5, "monthly", TRANSFER)),
                     "5050_monthly_cb-2%": r8.stats(r8.combine(r.assign(C=r["C"] - 0.02 / 244), 0.5, "monthly", TRANSFER))}
    out["E"] = r8.stats((1 + base["E"]).cumprod())
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"combined_5050": combined_5050()}
    if "--robust" in sys.argv:
        res["cb_execution_robustness"] = robustness()
    (OUT / "summary.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()

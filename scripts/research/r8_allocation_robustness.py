"""R8 (docs/research/ai_discovery_ledger.md): robustness of the equity + CB allocation on daily
values, and a read-only forward observation ledger of the two official paper records.

    python scripts/research/r8_allocation_robustness.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hermes.cb import data as cb
from hermes.cb import signals as sig
from hermes.cb.backtest import double_low_backtest
from hermes.cb.paper import COST_PER_SIDE, FROZEN_FLOORS
from hermes.data.lake import load_close_panel
from hermes.data.membership import MEMBERSHIP_PARQUET, membership_lookup
from hermes.live.strategy import DEPLOYED, deployed_signal
from hermes.paths import REPO_ROOT, RESULTS_DIR
from hermes.research.backtest.portfolio import signal_portfolio_backtest

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r8"
PROD_PAPER = Path("F:/hermes-quant/results/paper")         # read only
START, END = "2018-02-01", "2026-11-30"
TRANSFER = 0.0015


def curves(cb_cost: float):
    mdf = pd.read_parquet(MEMBERSHIP_PARQUET)
    asof = membership_lookup(mdf)
    union = sorted(mdf["code"].unique())
    close = load_close_panel(codes=union, field="close")
    pe = load_close_panel(codes=union, field="peTTM").reindex(close.index)
    e = signal_portfolio_backtest(close.loc["2017-12-01":END], deployed_signal(close, pe, asof, DEPLOYED),
                                  1_000_000, n_hold=10, members_asof=asof).equity
    bars, prem = cb.load_bars(), cb.load_premium()
    codes = sorted(set(bars["code"]) & set(prem["code"]))
    p = sig.panels(bars[bars["code"].isin(codes)], prem[prem["code"].isin(codes)])
    cc = p["close"]
    s = sig.month_end_signals(cc.index, "2018-01-01")
    base, sa = sig.base_and_score(cc, p["em_close"], p["em_premium"])
    el = sig.apply_floor(base, sig.turnover_metric(cc, p["volume"]), FROZEN_FLOORS)
    c = double_low_backtest(cc.loc[:END], sa.where(el).loc[s].dropna(how="all").loc[:END], 20,
                            cb_cost).equity
    d = pd.DataFrame({"E": e, "C": c}).loc[START:END].ffill().dropna()
    return d.pct_change().fillna(0.0)


def combine(ret: pd.DataFrame, w: float, rule: str, transfer: float) -> pd.Series:
    """Daily path of a two-sleeve book; rule 'monthly' resets to target at each month's first day,
    'band' only when a sleeve's weight drifts more than 10 pp from target."""
    we, wc = w, 1.0 - w
    per = ret.index.to_period("M")
    vals = []
    for i, (t, r) in enumerate(ret.iterrows()):
        tot = we + wc
        if i > 0 and per[i] != per[i - 1]:
            drift = abs(we / tot - w)
            if rule == "monthly" or drift > 0.10:
                moved = abs(we - w * tot)
                tot -= moved * transfer
                we, wc = w * tot, (1 - w) * tot
        we *= 1 + r["E"]
        wc *= 1 + r["C"]
        vals.append(we + wc)
    return pd.Series(vals, index=ret.index)


def stats(eq: pd.Series) -> dict:
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1)
    dd = eq / eq.cummax() - 1
    trough = dd.idxmin()
    return {"cagr": cagr, "maxdd": float(dd.min()), "calmar": cagr / abs(float(dd.min())),
            "trough": str(trough.date()), "vol": float(eq.pct_change().std() * np.sqrt(244))}


def forward_ledger():
    eq = pd.read_parquet(PROD_PAPER / "curve_1000000.parquet")["equity"]
    cbc = pd.read_parquet(PROD_PAPER / "cb_curve.parquet")
    cbs = cbc.iloc[:, 0] if cbc.shape[1] == 1 else cbc["equity"]
    d = pd.DataFrame({"E": eq, "C": cbs}).dropna()
    d = d.loc[d.index >= d["C"].first_valid_index()]
    r = d.pct_change().fillna(0.0)
    book = combine(r, 0.5, "monthly", TRANSFER)
    out = pd.DataFrame({"E": d["E"] / d["E"].iloc[0], "C": d["C"] / d["C"].iloc[0], "50/50": book})
    out.to_csv(OUT / "forward_observation.csv")
    return {k: float(v.iloc[-1] - 1) for k, v in out.items()} | {
        "from": str(out.index[0].date()), "to": str(out.index[-1].date()), "days": len(out),
        "maxdd": {k: float((v / v.cummax() - 1).min()) for k, v in out.items()}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = curves(COST_PER_SIDE)
    dbl = curves(2 * COST_PER_SIDE)
    res = {"E": stats((1 + base["E"]).cumprod()), "C": stats((1 + base["C"]).cumprod())}
    grid = {}
    for hc in (0.0, 0.01, 0.02, 0.03):
        for costs, rr in (("1x", base), ("2x", dbl)):
            r = rr.copy()
            r["C"] = r["C"] - hc / 244
            for w in (0.3, 0.5, 0.7):
                for rule in ("monthly", "band"):
                    grid[f"hc{hc:.0%}_cb{costs}_w{int(w * 100)}_{rule}"] = stats(combine(r, w, rule, TRANSFER))
    res["grid"] = grid
    key = "hc2%_cb2x_w50_monthly"
    g, e = grid[key], res["E"]
    res["rule"] = {"key": key, "dd_5pp_shallower": g["maxdd"] >= e["maxdd"] + 0.05,
                   "calmar_not_below_E": g["calmar"] >= e["calmar"]}
    res["robust"] = all(v for k, v in res["rule"].items() if k != "key")
    m = base.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    res["rolling36_corr"] = {"min": float(m["E"].rolling(36).corr(m["C"]).min()),
                             "max": float(m["E"].rolling(36).corr(m["C"]).max()),
                             "last": float(m["E"].rolling(36).corr(m["C"]).iloc[-1])}
    res["forward_observation"] = forward_ledger()
    (OUT / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("E", "C", "rule", "robust", "rolling36_corr",
                                          "forward_observation")}, indent=1))
    for k, v in grid.items():
        if "_w50_" in k or k.startswith("hc0%_cb1x"):
            print(f"{k:>28}: cagr {v['cagr']:+.1%} dd {v['maxdd']:.1%} calmar {v['calmar']:.2f}")


if __name__ == "__main__":
    main()

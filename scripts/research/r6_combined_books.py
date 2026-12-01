"""R6 (docs/research/ai_discovery_ledger.md): the deployed HS300 equity book and the frozen CB
double-low book held 50/50, rebalanced monthly.

    python scripts/research/r6_combined_books.py
"""
from __future__ import annotations

import json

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
OUT = RESULTS_DIR / "research" / "r6"
START, END = "2018-01-01", "2026-11-30"
SEED = 20261201


def stats(m: pd.Series) -> dict:
    eq = (1 + m).cumprod()
    yrs = len(m) / 12
    cagr = float(eq.iloc[-1] ** (1 / yrs) - 1)
    dd = float((eq / eq.cummax() - 1).min())
    return {"cagr": cagr, "maxdd": dd, "calmar": cagr / abs(dd) if dd < 0 else np.nan,
            "vol": float(m.std() * np.sqrt(12)), "total": float(eq.iloc[-1] - 1)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # equity sleeve: deployed strategy, full-history engine run
    mdf = pd.read_parquet(MEMBERSHIP_PARQUET)
    asof = membership_lookup(mdf)
    union = sorted(mdf["code"].unique())
    close = load_close_panel(codes=union, field="close")
    pe = load_close_panel(codes=union, field="peTTM").reindex(close.index)
    sig_eq = deployed_signal(close, pe, asof, DEPLOYED)
    px = close.loc["2017-12-01":END]
    eq_run = signal_portfolio_backtest(px, sig_eq, 1_000_000, n_hold=DEPLOYED.n_hold,
                                       members_asof=asof)
    # CB sleeve: frozen double-low
    bars, prem = cb.load_bars(), cb.load_premium()
    codes = sorted(set(bars["code"]) & set(prem["code"]))
    p = sig.panels(bars[bars["code"].isin(codes)], prem[prem["code"].isin(codes)])
    cclose = p["close"]
    signals = sig.month_end_signals(cclose.index, START)
    base, score_all = sig.base_and_score(cclose, p["em_close"], p["em_premium"])
    elig = sig.apply_floor(base, sig.turnover_metric(cclose, p["volume"]), FROZEN_FLOORS)
    score = score_all.where(elig).loc[signals].dropna(how="all")
    cb_run = double_low_backtest(cclose.loc[:END], score.loc[:END], 20, COST_PER_SIDE)

    m = pd.DataFrame({"E": eq_run.equity.resample("ME").last().pct_change(),
                      "C": cb_run.equity.resample("ME").last().pct_change()}).dropna()
    m = m.loc["2018-02-01":END]
    out = {"window": [str(m.index[0].date()), str(m.index[-1].date()), len(m)],
           "corr_monthly": float(m["E"].corr(m["C"]))}
    for name, w in {"E": 1.0, "C": 0.0, "50/50": 0.5, "70/30": 0.7, "30/70": 0.3}.items():
        out[name] = stats(w * m["E"] + (1 - w) * m["C"])
    # block bootstrap of the Calmar gap (50/50 minus E)
    rng = np.random.default_rng(SEED)
    n, blk = len(m), 12
    gaps = []
    for _ in range(2000):
        starts = rng.integers(0, n - blk + 1, size=int(np.ceil(n / blk)))
        idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:n]
        mm = m.iloc[idx].reset_index(drop=True)
        gaps.append(stats(0.5 * mm["E"] + 0.5 * mm["C"])["calmar"] - stats(mm["E"])["calmar"])
    gaps = np.array(gaps)
    out["calmar_gap_boot"] = {"p_gap_le_0": float((gaps <= 0).mean()),
                              "q05": float(np.nanquantile(gaps, 0.05)),
                              "median": float(np.nanmedian(gaps))}
    s, e, c = out["50/50"], out["E"], out["C"]
    out["criteria"] = {"calmar_above_both": s["calmar"] > max(e["calmar"], c["calmar"]),
                       "maxdd_10pp_shallower": s["maxdd"] >= e["maxdd"] + 0.10}
    out["verdict"] = "PASS" if all(out["criteria"].values()) else "FAIL"
    yearly = m.groupby(m.index.year).apply(lambda g: (1 + g).prod() - 1)
    yearly["50/50"] = m.assign(P=0.5 * m["E"] + 0.5 * m["C"]).groupby(m.index.year)["P"].apply(
        lambda g: (1 + g).prod() - 1)
    out["yearly"] = {int(k): {c: round(float(v), 4) for c, v in r.items()} for k, r in yearly.iterrows()}
    m.to_csv(OUT / "monthly.csv")
    (OUT / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

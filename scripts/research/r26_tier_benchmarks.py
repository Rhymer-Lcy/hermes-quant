"""R26 (docs/research/ai_discovery_ledger.md): the Hermes capital tiers against funded,
risk-comparable benchmarks, and where a W1000 book fits. DESCRIPTIVE.

Monthly returns from the 2019-02-28 month-end (the W1000 books are first invested on 2019-02-01,
so earlier months would credit the indices with a month the books never held) to 2026-06-22 (the
archived full-history deployed curves end there); a second table runs the W1000 books and the
indices to 2026-11-30. Read-only inputs:
  deployed   F:/hermes-quant/results/backtests/deployed_full_history/curve_{tier}.parquet (the
             production engine: HS300 value + light reversal, top 10, lots, costs)
  W1000      R22 curves (R12 simulator) for EW at 100M (funded) and the sticky books
  indices    CSI300 / CSI500 / CSI1000 total-return indices (csindex), less 0.5%/yr as an ETF
             fee-and-tracking proxy
  CB         the frozen double-low top-20 backtest (F:/hermes-quant/results/backtests/
             cb_double_low_top20.csv), used only for the 50/50 lines
Per line: CAGR, vol, maxDD, Sharpe (rf 0), Calmar, and monthly beta / alpha against the CSI300
and CSI1000 total-return proxies. Mixes are rebalanced monthly to fixed weights, without the
transfer cost R14 charges (0.15% on the moved amount would cost about 0.1%/yr here).

    python scripts/research/r26_tier_benchmarks.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from hermes.paths import DATA_DIR, REPO_ROOT, RESULTS_DIR

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
from r7_avoid_overlay import nw_t  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r26"
PROD = "F:/hermes-quant/results/backtests"
A, B = pd.Timestamp("2019-02-28"), pd.Timestamp("2026-06-22")
B_FULL = pd.Timestamp("2026-11-30")
TIERS = [10_000, 30_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000]
FEE = 0.005


def monthly(s: pd.Series, end=None) -> pd.Series:
    s = s.loc[A:end or B].dropna()
    return s.resample("ME").last().pct_change().dropna()


def stats(m: pd.Series, bench: dict) -> dict:
    eq = (1 + m).cumprod()
    yrs = len(m) / 12
    cagr = float(eq.iloc[-1] ** (1 / yrs) - 1)
    dd = float((eq / eq.cummax() - 1).min())
    out = {"cagr": cagr, "vol": float(m.std() * np.sqrt(12)), "maxdd_month_end": dd,
           "sharpe": float(m.mean() / m.std() * np.sqrt(12)), "calmar": cagr / -dd if dd < 0 else None}
    for k, b in bench.items():
        j = pd.concat([m, b], axis=1, keys=["y", "x"]).dropna()
        beta = float(np.polyfit(j["x"], j["y"], 1)[0])
        res = j["y"] - beta * j["x"]
        out[f"beta_{k}"] = beta
        out[f"alpha_ann_{k}"] = float(res.mean() * 12)
        out[f"alpha_t_{k}"] = nw_t(res)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx = pd.read_parquet(DATA_DIR / "wide" / "benchmarks_csindex.parquet")
    fee = (1 - FEE) ** (np.arange(len(idx)) / 244)
    lines = {f"ETF_{k}": monthly(idx[f"{k}_tr"] * fee) for k in ("csi300", "csi500", "csi1000")}
    bench = {"csi300": lines["ETF_csi300"], "csi1000": lines["ETF_csi1000"]}
    for t in TIERS:
        e = pd.read_parquet(f"{PROD}/deployed_full_history/curve_{t}.parquet")["equity"]
        lines[f"deployed_{t}"] = monthly(e)
    cb = pd.read_csv(f"{PROD}/cb_double_low_top20.csv", index_col=0, parse_dates=True).iloc[:, 0]
    lines["CB_top20"] = monthly(cb)
    w = pd.read_parquet(RESULTS_DIR / "research" / "r22" / "curves.parquet")
    for name in ("EW@100000000", "AV@100000000", "R200_AV_sticky@1000000", "R200_sticky@1000000",
                 "R100_AV_sticky@300000", "R100_AV_sticky@1000000", "R200_AV_sticky@3000000",
                 "EW@1000000"):
        lines["W1000_" + name] = monthly(w[name])
    mix = {"deployed_1M+CB": ("deployed_1000000", "CB_top20"),
           "W1000_R200_AV_sticky_1M+CB": ("W1000_R200_AV_sticky@1000000", "CB_top20"),
           "deployed_1M+W1000_R200_AV_sticky_1M": ("deployed_1000000", "W1000_R200_AV_sticky@1000000"),
           "ETF_csi1000+CB": ("ETF_csi1000", "CB_top20")}
    for k, (a, b) in mix.items():
        lines["mix5050_" + k] = (0.5 * lines[a] + 0.5 * lines[b]).dropna()
    lines["mix_third_deployed1M_W1000sticky1M_CB"] = (lines["deployed_1000000"] + lines["W1000_R200_AV_sticky@1000000"]
                                                     + lines["CB_top20"]).dropna() / 3
    res = {"window": [str(A.date()), str(B.date())], "lines": {k: stats(v, bench) for k, v in lines.items()},
           "months": {k: len(v) for k, v in lines.items()}}
    full = {f"ETF_{k}": monthly(idx[f"{k}_tr"] * fee, B_FULL) for k in ("csi300", "csi500", "csi1000")}
    full["csi2000_price"] = monthly(idx["csi2000_price"], B_FULL)
    for name in ("EW@100000000", "AV@100000000", "R200_AV_sticky@1000000", "R200_sticky@1000000",
                 "R100_AV_sticky@300000", "R100_AV_sticky@1000000", "R100_sticky@1000000"):
        full["W1000_" + name] = monthly(w[name], B_FULL)
    fb = {"csi300": full["ETF_csi300"], "csi1000": full["ETF_csi1000"]}
    res["full_window_to_2026_11_30"] = {k: stats(v, fb) for k, v in full.items()}
    c = pd.DataFrame({k: lines[k] for k in ("deployed_1000000", "W1000_R200_AV_sticky@1000000", "CB_top20",
                                            "ETF_csi300", "ETF_csi1000")}).dropna().corr()
    res["corr_monthly"] = c.round(3).to_dict()
    (OUT / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res["lines"].items():
        print(f"{k:45s} cagr {v['cagr'] * 100:6.2f} vol {v['vol'] * 100:5.1f} dd {v['maxdd_month_end'] * 100:6.1f} "
              f"sh {v['sharpe']:5.2f} b300 {v['beta_csi300']:5.2f} a300 {v['alpha_ann_csi300'] * 100:6.2f} "
              f"({v['alpha_t_csi300']:5.2f}) b1000 {v['beta_csi1000']:5.2f} a1000 {v['alpha_ann_csi1000'] * 100:6.2f} "
              f"({v['alpha_t_csi1000']:5.2f})")
    for k, v in res["full_window_to_2026_11_30"].items():
        print(f"FULL {k:40s} cagr {v['cagr'] * 100:6.2f} vol {v['vol'] * 100:5.1f} dd {v['maxdd_month_end'] * 100:6.1f} "
              f"sh {v['sharpe']:5.2f} b1000 {v['beta_csi1000']:5.2f} a1000 {v['alpha_ann_csi1000'] * 100:6.2f} "
              f"({v['alpha_t_csi1000']:5.2f})")
    print(c.round(2).to_string())


if __name__ == "__main__":
    main()

"""R7b (docs/research/ai_discovery_ledger.md): the R7 exclusion overlay on the untouched CSI500
cross-section, with price-limit no-fill.

    python scripts/research/r7b_csi500_holdout.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from hermes.paths import REPO_ROOT, RESULTS_DIR
from hermes.research.backtest.limits import limit_flags
from hermes.research.backtest.portfolio import signal_portfolio_backtest
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
from r7_avoid_overlay import nw_t  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r7b"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _hs, zz_asof, union = ep.membership()
    close = ep.load_close_panel(codes=union, field="close")
    pre = ep.load_close_panel(codes=union, field="preclose").reindex(close.index)
    r2 = pd.read_parquet(RESULTS_DIR / "research" / "r2" / "predictions.parquet")
    oos = sorted(r2["date"].unique())
    s4 = r2.pivot(index="date", columns="code", values="M4").reindex(index=oos, columns=close.columns)
    flat = pd.DataFrame(1.0, index=oos, columns=close.columns)
    start = close.index[close.index.get_loc(oos[0]) - 1]
    end = close.index[min(close.index.get_loc(oos[-1]) + 25, len(close.index) - 1)]
    px, lb = close.loc[start:end], limit_flags(close, pre).loc[start:end]
    run = lambda s, n: signal_portfolio_backtest(px, s, 100_000_000, n_hold=n, members_asof=zz_asof,
                                                 limit_block=lb)
    b, o = run(flat, 600), run(s4, 400)
    mon = lambda r: r.equity.resample("ME").last().pct_change().dropna()
    ex = (mon(o) - mon(b)).dropna()
    yearly = ex.groupby(ex.index.year).apply(lambda s: (1 + s).prod() - 1)
    stat = lambda r: {"net_total": float(r.equity.iloc[-1] / r.equity.iloc[0] - 1),
                      "maxdd": float((r.equity / r.equity.cummax() - 1).min()),
                      "avg_names": float(r.avg_names_held)}
    out = {"B": stat(b), "O4": stat(o), "excess_total": float((1 + ex).prod() - 1),
           "excess_ann": float(ex.mean() * 12), "te_ann": float(ex.std() * np.sqrt(12)),
           "nw_t": nw_t(ex), "years_pos": int((yearly > 0).sum()), "years": len(yearly),
           "yearly": {int(k): float(v) for k, v in yearly.items()}}
    out["criteria"] = {"nw_t_ge_2": out["nw_t"] >= 2, "excess_pos": out["excess_total"] > 0,
                       "years_ge_5": out["years_pos"] >= 5}
    out["verdict"] = "PASS" if all(out["criteria"].values()) else "FAIL"
    (OUT / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

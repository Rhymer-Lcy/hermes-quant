"""R18 (docs/research/ai_discovery_ledger.md): redemption-aware double-low. Names whose parity
(conversion value) was at least 130 on at least 10 of the last 30 sessions -- the zone in which a
forced-redemption clause (typically 15 of 30 days at >= 130% of the conversion price) can be
triggered -- are made ineligible; the frozen double-low book is otherwise unchanged.

    python scripts/research/r18_cb_redemption_aware.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from hermes.cb import data as cb
from hermes.cb import signals as sig
from hermes.cb.backtest import double_low_backtest
from hermes.cb.paper import COST_PER_SIDE, FROZEN_FLOORS
from hermes.paths import REPO_ROOT, RESULTS_DIR

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
from r7_avoid_overlay import nw_t  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r18"
END = "2026-11-30"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bars, prem = cb.load_bars(), cb.load_premium()
    codes = sorted(set(bars["code"]) & set(prem["code"]))
    p = sig.panels(bars[bars["code"].isin(codes)], prem[prem["code"].isin(codes)])
    cc = p["close"]
    s = sig.month_end_signals(cc.index, "2018-01-01")
    base, sa = sig.base_and_score(cc, p["em_close"], p["em_premium"])
    el = sig.apply_floor(base, sig.turnover_metric(cc, p["volume"]), FROZEN_FLOORS)
    score = sa.where(el).loc[s].dropna(how="all").loc[:END]
    score = score[[cc.index.get_loc(t) + 1 < len(cc.index) for t in score.index]]
    par = prem.pivot_table(index="date", columns="code", values="conv_value").reindex(cc.index)
    zone = ((par >= 130).rolling(30, min_periods=10).sum() >= 10).reindex(columns=score.columns, fill_value=False)
    masked = score.where(~zone.loc[score.index])
    mon = lambda e: e.resample("ME").last().pct_change().dropna()
    a = double_low_backtest(cc.loc[:END], masked, 20, COST_PER_SIDE).equity
    b = double_low_backtest(cc.loc[:END], score, 20, COST_PER_SIDE).equity
    ex = (mon(a) - mon(b)).dropna()
    yearly = ex.groupby(ex.index.year).apply(lambda x: (1 + x).prod() - 1)
    stat = lambda e: {"cagr": float((e.iloc[-1] / e.iloc[0]) ** (365.25 / (e.index[-1] - e.index[0]).days) - 1),
                      "maxdd": float((e / e.cummax() - 1).min())}
    out = {"aware": stat(a), "frozen": stat(b), "excess_ann": float(ex.mean() * 12),
           "te_ann": float(ex.std() * np.sqrt(12)), "nw_t": nw_t(ex),
           "yearly": {int(k): float(v) for k, v in yearly.items()},
           "zone_names_in_frozen_top20_mean": float(np.mean([int(zone.loc[t].reindex(score.loc[t].dropna().nsmallest(20).index).fillna(False).sum()) for t in score.index]))}
    out["verdict"] = "PASS" if (out["excess_ann"] > 0 and out["nw_t"] >= 2.0) else "FAIL"
    (OUT / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

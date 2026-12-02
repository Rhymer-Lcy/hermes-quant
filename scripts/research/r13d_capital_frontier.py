"""R13d (docs/research/ai_discovery_ledger.md): descriptive capital frontier of the R13b avoid book.

Reuses R13's W1000 universe and its stored M4 predictions (results/research/r13). At each month-end
2019-01..2026-10 and for capital 1M / 5M / 20M / 100M:
  EW        all 1,000 W1000 names, equal weight
  AV        the 800 names outside the predicted-worst 20% (the R13b book)
  S{k}      the k largest W1000 names by 250-day mean free-float cap, equal weight
  S{k}_AV   the k largest among the 800 kept names
for k in 100 and 200. Same simulator as R12/R13 (raw-price lots, commission minimum, stamp tax,
slippage, limit no-fill). Descriptive only: no verdict is attached.

    python scripts/research/r13d_capital_frontier.py
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from hermes.paths import REPO_ROOT, RESULTS_DIR
from hermes.research.backtest.limits import limit_flags
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r12_avoid_implementation as r12  # noqa: E402
import r13_overnight_wide as r13  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r13d"
CAPITALS = (100_000_000, 20_000_000, 5_000_000, 1_000_000)      # 100M first: the reproduction check


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hs, zz, _ = ep.membership()
    f = r13.load_all()
    close = f["close"]
    allsig = ep.month_ends(close.index, "2016-01-01")
    allsig = allsig[allsig.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    signals = allsig[(allsig >= r13.W_START) & (allsig <= r13.OOS_END)]
    uni, _u, _st = r13.build_w1000(f, signals, hs, zz)       # each list is sorted by float cap, largest first
    pred = pd.read_parquet(RESULTS_DIR / "research" / "r13" / "w1000_predictions.parquet")
    by = {t: g.set_index("code")["M4"] for t, g in pred.groupby("date")}

    D = r12.Data.__new__(r12.Data)
    D.close, D.dates = close, close.index
    k = (f["amount"] / f["volume"].where(f["volume"] > 0)) / ((f["open"] + f["high"] + f["low"] + close) / 4)
    D.raw = close * k.rolling(10, min_periods=1).median()
    D.val = close.ffill()
    D.last_valid = {c: close[c].last_valid_index() for c in close.columns}
    lf = limit_flags(close, f["preclose"])
    D.block_buy, D.block_sell = lf.eq(1), lf.eq(-1)
    oos = [t for t in signals if r13.OOS_START <= t <= r13.OOS_END and t in by]
    D.signals = oos

    books = {name: {} for name in ("EW", "AV", "S100", "S100_AV", "S200", "S200_AV")}
    overlap = []
    for t in oos:
        u = uni[t]
        rk = by[t].reindex(u).rank(pct=True)          # as R13b: rank within W1000, avoid the lowest 20%
        kept = [c for c in u if rk.get(c, 0.0) > 0.2]
        books["EW"][t] = {c: 1 / len(u) for c in u}
        books["AV"][t] = {c: 1 / len(kept) for c in kept}
        for kk in (100, 200):
            books[f"S{kk}"][t] = {c: 1 / kk for c in u[:kk]}
            books[f"S{kk}_AV"][t] = {c: 1 / kk for c in kept[:kk]}
        overlap.append(len(set(u[:100]) - set(kept[:100])))
    res = {"months": len(oos), "s100_names_swapped_by_avoid_mean": sum(overlap) / len(overlap), "by_capital": {}}
    for cap in CAPITALS:
        eq = {name: r12.simulate(D, cap, w) for name, w in books.items()}
        pd.DataFrame(eq).to_parquet(OUT / f"curves_{cap}.parquet")
        res["by_capital"][str(cap)] = {
            "stats": {name: r12.stats(e) for name, e in eq.items()},
            "AV_vs_EW": r12.paired(eq["AV"], eq["EW"]),
            "S100_AV_vs_S100": r12.paired(eq["S100_AV"], eq["S100"]),
            "S200_AV_vs_S200": r12.paired(eq["S200_AV"], eq["S200"]),
        }
        print(cap, json.dumps(res["by_capital"][str(cap)]["stats"]), flush=True)
        if cap == 100_000_000:                          # must reproduce R13's stored R13b curves
            ref = pd.read_parquet(RESULTS_DIR / "research" / "r13" / "curves.parquet")
            gap = {a: float((eq[a].reindex(ref.index) / ref[b] - 1).abs().max())
                   for a, b in (("AV", "M4_avoid"), ("EW", "EW"))}
            res["reproduces_r13b_max_rel_gap"] = gap
            if max(gap.values()) > 1e-9:
                raise SystemExit(f"R13d does not reproduce R13b: {gap}")
    (OUT / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

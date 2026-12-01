"""R11 (docs/research/ai_discovery_ledger.md): overnight vs intraday return decomposition.

    python scripts/research/r11_overnight_intraday.py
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
OUT = RESULTS_DIR / "research" / "r11"


def xs_ic(score: pd.DataFrame, lab: pd.DataFrame, uni) -> pd.Series:
    out = {}
    for t in lab.index:
        if t not in score.index:
            continue
        cols = [c for c in uni(t) if c in score.columns]
        j = pd.concat([score.loc[t, cols], lab.loc[t, cols]], axis=1).dropna()
        if len(j) > 50:
            out[t] = j.iloc[:, 0].corr(j.iloc[:, 1], method="spearman")
    return pd.Series(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hs, zz, union = ep.membership()
    uni = lambda t: hs(t) | zz(t)
    close = ep.load_close_panel(codes=union, field="close")
    opn = ep.load_close_panel(codes=union, field="open").reindex(close.index)
    pre = ep.load_close_panel(codes=union, field="preclose").reindex(close.index)
    on = opn / close.shift(1) - 1
    idr = close / opn - 1
    on20 = on.rolling(20, min_periods=15).sum()
    id20 = idr.rolling(20, min_periods=15).sum()
    r20 = close.pct_change(20, fill_method=None)
    signals = ep.month_ends(close.index, "2016-01-01")
    signals = signals[signals.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    signals = signals[signals <= pd.Timestamp("2026-10-31")]
    lab = ep.labels(close, signals)
    rk = lambda df: df.loc[signals].rank(axis=1, pct=True)
    tow = rk(id20) - rk(on20)
    # ON20 residual on r20, cross-sectionally per month (members only)
    resid = {}
    for t in signals:
        cols = [c for c in uni(t) if c in close.columns]
        x = pd.concat([on20.loc[t, cols], r20.loc[t, cols]], axis=1).dropna()
        if len(x) > 50:
            b = np.polyfit(x.iloc[:, 1], x.iloc[:, 0], 1)
            resid[t] = x.iloc[:, 0] - np.polyval(b, x.iloc[:, 1])
    resid = pd.DataFrame(resid).T
    ics = {"ON20": xs_ic(on20.loc[signals], lab, uni), "ID20": xs_ic(id20.loc[signals], lab, uni),
           "TOW": xs_ic(tow, lab, uni), "ON20_resid": xs_ic(resid, lab, uni),
           "R20": xs_ic(r20.loc[signals], lab, uni)}
    out = {k: {"mean_ic": float(v.mean()), "nw_t": nw_t(v), "months": len(v)} for k, v in ics.items()}
    # decile spread of -ON20 (higher = less overnight gain)
    rows = []
    for t in lab.index:
        cols = [c for c in uni(t) if c in close.columns]
        j = pd.concat([-on20.loc[t, cols], lab.loc[t, cols]], axis=1).dropna()
        if len(j) > 100:
            q = pd.qcut(j.iloc[:, 0].rank(method="first"), 10, labels=False)
            rows.append((j.iloc[:, 1] - j.iloc[:, 1].mean()).groupby(q).mean())
    out["deciles_negON20_excess_pct"] = (pd.DataFrame(rows).mean() * 100).round(3).tolist()
    out["primary_pass"] = bool(out["ON20"]["mean_ic"] < 0 and out["ON20"]["nw_t"] <= -2.0)

    # descriptive portfolio translation, OOS-equivalent window 2019-02..2026-10
    win = [t for t in signals if t >= pd.Timestamp("2019-02-01")]
    start = close.index[close.index.get_loc(win[0]) - 1]
    end = close.index[min(close.index.get_loc(win[-1]) + 25, len(close.index) - 1)]
    px, lb = close.loc[start:end], limit_flags(close, pre).loc[start:end]
    flat = pd.DataFrame(1.0, index=win, columns=close.columns)
    mon = lambda r: r.equity.resample("ME").last().pct_change().dropna()
    b = signal_portfolio_backtest(px, flat, 100_000_000, n_hold=600, members_asof=zz, limit_block=lb)
    o = signal_portfolio_backtest(px, -on20.loc[win], 100_000_000, n_hold=400, members_asof=zz, limit_block=lb)
    ex = (mon(o) - mon(b)).dropna()
    out["csi500_overlay_negON20"] = {"excess_ann": float(ex.mean() * 12), "te_ann": float(ex.std() * np.sqrt(12)),
                                     "nw_t": nw_t(ex)}
    t10 = signal_portfolio_backtest(px, tow.loc[win], 1_000_000, n_hold=10, members_asof=hs)
    eq = t10.equity
    out["hs300_top10_TOW"] = {"net_total": float(eq.iloc[-1] / eq.iloc[0] - 1),
                              "maxdd": float((eq / eq.cummax() - 1).min())}
    (OUT / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

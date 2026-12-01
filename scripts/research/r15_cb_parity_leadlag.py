"""R15 (docs/research/ai_discovery_ledger.md): does the stock lead its convertible bond?

At the close of day t, a CB's under-reaction is lag = beta * parity return - CB return, beta the
60-day rolling slope of CB on parity returns measured through t-1. Buy the 20 largest-lag CBs at
the open of t+1 and sell them at the close of t+1 (CB trading is T+0). Paired against the equal
weight of all eligible CBs over the same open-to-close window, minus 10 bp per day of costs.

    python scripts/research/r15_cb_parity_leadlag.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from hermes.cb import data as cb
from hermes.paths import REPO_ROOT, RESULTS_DIR

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r15"
START, END = pd.Timestamp("2018-01-01"), pd.Timestamp("2026-11-30")
SPLIT = pd.Timestamp("2022-01-01")
TOP, COST = 20, 0.0010


def nw_t(x, lags=5):
    x = np.asarray(pd.Series(x).dropna())
    n, e = len(x), x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b, p = cb.load_bars(), cb.load_premium()
    piv = lambda df, c: df.pivot_table(index="date", columns="code", values=c, aggfunc="last")
    close, opn, vol = piv(b, "close"), piv(b, "open"), piv(b, "volume")
    par = piv(p, "conv_value").reindex(close.index)
    cprem = piv(p, "conv_premium").reindex(close.index)
    rcb = close.pct_change(fill_method=None)
    rpar = par.pct_change(fill_method=None)
    rpar = rpar.where(rpar.abs() <= 0.205)                 # drop conversion-price resets
    beta = (rcb.rolling(60, min_periods=40).cov(rpar) / rpar.rolling(60, min_periods=40).var()).shift(1)
    beta = beta.clip(0.0, 1.5)
    lag = beta * rpar - rcb
    age = close.notna().cumsum()
    elig = ((close >= 80) & (close <= 200) & (vol > 0) & cprem.notna() & (age >= 20) & lag.notna())
    o2c = close / opn - 1
    nxt_o2c = o2c.shift(-1).where(opn.shift(-1).notna() & (vol.shift(-1) > 0))
    days, top_r, ew_r, ns, dec = [], [], [], [], []
    for t in close.index:
        if t < START or t > END:
            continue
        e = elig.loc[t]
        cand = lag.loc[t][e].dropna()
        cand = cand[nxt_o2c.loc[t].reindex(cand.index).notna()]
        if len(cand) < 60:
            continue
        r = nxt_o2c.loc[t].reindex(cand.index)
        sel = cand.sort_values(ascending=False).index[:TOP]
        days.append(t)
        top_r.append(float(r[sel].mean()))
        ew_r.append(float(r.mean()))
        ns.append(len(cand))
        q = pd.qcut(cand.rank(method="first"), 10, labels=False)
        dec.append((r - r.mean()).groupby(q).mean())
    s = pd.DataFrame({"top": top_r, "ew": ew_r, "n": ns}, index=pd.DatetimeIndex(days))
    s["paired_net"] = s["top"] - s["ew"] - COST
    s["abs_net"] = s["top"] - COST
    s.to_csv(OUT / "daily.csv")
    h1, h2 = s[s.index < SPLIT], s[s.index >= SPLIT]
    out = {"days": len(s), "eligible_median": float(s["n"].median()),
           "paired_net_mean_bp": float(s["paired_net"].mean() * 1e4), "paired_net_nw_t": nw_t(s["paired_net"]),
           "paired_gross_mean_bp": float((s["top"] - s["ew"]).mean() * 1e4),
           "half1_paired_net_bp": float(h1["paired_net"].mean() * 1e4), "half1_t": nw_t(h1["paired_net"]),
           "half2_paired_net_bp": float(h2["paired_net"].mean() * 1e4), "half2_t": nw_t(h2["paired_net"]),
           "abs_net_mean_bp": float(s["abs_net"].mean() * 1e4), "abs_net_t": nw_t(s["abs_net"]),
           "abs_net_ann": float((1 + s["abs_net"]).prod() ** (244 / len(s)) - 1),
           "deciles_lag_excess_bp": (pd.DataFrame(dec).mean() * 1e4).round(2).tolist(),
           "yearly_paired_net_bp": {int(y): float(g.mean() * 1e4) for y, g in s["paired_net"].groupby(s.index.year)}}
    out["criteria"] = {"mean_pos": out["paired_net_mean_bp"] > 0, "nw_t_ge_2": out["paired_net_nw_t"] >= 2.0,
                       "both_halves_pos": out["half1_paired_net_bp"] > 0 and out["half2_paired_net_bp"] > 0}
    out["verdict"] = "PASS" if all(out["criteria"].values()) else "FAIL"
    (OUT / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

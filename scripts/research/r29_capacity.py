"""R29 (docs/research/ai_discovery_ledger.md): capacity of the sticky avoid books. DESCRIPTIVE.

The R12 simulator charges a flat 5 bp slippage whatever the order size. For the sticky
representative 200-name books (R200_AV_sticky and R200_sticky, M4 avoid) on W1000 and W2000,
2019-01..2026-10, at 1M / 3M / 10M / 30M / 100M, every executed order is logged with its value and
the name's traded amount that day. The extra cost is estimated with the square-root law
(impact = Y * sigma_daily * sqrt(order value / daily amount); Y = 0.5, 0.7, 1.0 bracket the
estimates in Toth et al. 2011 and Frazzini, Israel and Moskowitz 2018), sigma_daily being the
name's 20-day return standard deviation. Reported per book and capital: median and p95
participation, share of orders above 5% / 10% of the day's amount, and the annual impact drag as a
fraction of equity. No verdict.

    python scripts/research/r29_capacity.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from hermes.paths import REPO_ROOT, RESULTS_DIR
from hermes.research.backtest.limits import limit_flags
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r12_avoid_implementation as r12  # noqa: E402
import r13_overnight_wide as r13  # noqa: E402
import r21_w2000_confirm as r21  # noqa: E402
import r22_capital_construction as r22  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r29"
CAPS = [1_000_000, 3_000_000, 10_000_000, 30_000_000, 100_000_000]
YS = (0.5, 0.7, 1.0)


def simulate_log(D, capital, wmap):
    """r12.simulate with an order log: (day index, column, traded value)."""
    from r12_avoid_implementation import BAND, COMM, LOT, MINC, SLIP, TRANSF, stamp
    cols = list(D.close.columns)
    ci = {c: i for i, c in enumerate(cols)}
    n = len(cols)
    units, cash = np.zeros(n), float(capital)
    dates = D.dates
    exec_of = {dates[dates.get_loc(t) + 1]: t for t in D.signals if dates.get_loc(t) + 1 < len(dates)}
    first = min(exec_of)
    val, px, raw = D.val.to_numpy(), D.close.to_numpy(), D.raw.to_numpy()
    bb, bs = D.block_buy.to_numpy(), D.block_sell.to_numpy()
    lv = np.array([dates.get_loc(D.last_valid[c]) if D.last_valid[c] is not None else -1 for c in cols])
    eq, log = [], []
    for i in range(dates.get_loc(first), len(dates)):
        d = dates[i]
        dead = (units > 0) & (lv < i)
        for j in np.where(dead)[0]:
            v = units[j] * val[lv[j], j]
            cash += v * (1 - SLIP) - max(COMM * v, MINC) - v * (stamp(d) + TRANSF)
            units[j] = 0.0
        if d in exec_of:
            w = wmap[exec_of[d]]
            pv = np.nan_to_num(val[i])
            total = cash + float(units @ pv)
            tgt = np.zeros(n)
            for c, x in w.items():
                tgt[ci[c]] = x * total
            p, r = px[i], raw[i]
            tradable = ~np.isnan(p) & ~np.isnan(r) & (r > 0)
            cur_sh = np.where(tradable, units * np.nan_to_num(p) / np.where(tradable, r, 1), 0)
            tgt_sh = np.where(tradable, np.floor(tgt / (np.where(tradable, r, 1) * (1 + SLIP) * LOT)) * LOT, cur_sh)
            delta = tgt_sh - cur_sh
            small = (cur_sh > 0) & (tgt_sh > 0) & (np.abs(delta) * np.nan_to_num(r) < BAND * tgt)
            delta[small | ~tradable] = 0
            for j in np.where((delta < 0) & ~np.nan_to_num(bs[i]).astype(bool))[0]:
                v = -delta[j] * r[j]
                cash += v * (1 - SLIP) - max(COMM * v, MINC) - v * (stamp(d) + TRANSF)
                units[j] -= -delta[j] * r[j] / p[j]
                if units[j] * p[j] < 1e-6:
                    units[j] = 0.0
                log.append((i, j, v))
            buy = np.where((delta > 0) & ~np.nan_to_num(bb[i]).astype(bool))[0]
            need = sum(delta[j] * r[j] * (1 + SLIP) + max(COMM * delta[j] * r[j], MINC) for j in buy)
            scale = min(1.0, cash / need) if need > 0 else 1.0
            for j in buy:
                q = np.floor(delta[j] * scale / LOT) * LOT
                if q <= 0:
                    continue
                v = q * r[j]
                cost = v * (1 + SLIP) + max(COMM * v, MINC) + v * TRANSF
                if cost > cash:
                    continue
                cash -= cost
                units[j] += v / p[j]
                log.append((i, j, v))
        eq.append(cash + float(units @ np.nan_to_num(val[i])))
    return pd.Series(eq, index=dates[dates.get_loc(first):]), log


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hs, zz, _ = ep.membership()
    f = r13.load_all()
    close = f["close"]
    allsig = ep.month_ends(close.index, "2016-01-01")
    allsig = allsig[allsig.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    signals = allsig[(allsig >= r13.W_START) & (allsig <= r13.OOS_END)]
    w1, w2, _ = r21.build_ranked(f, signals, hs, zz)
    oos = [t for t in signals if r13.OOS_START <= t <= r13.OOS_END]
    m4 = {"W1000": pd.read_parquet(RESULTS_DIR / "research" / "r13" / "w1000_predictions.parquet")
                  .rename(columns={"M4": "m4"}),
          "W2000": pd.read_parquet(RESULTS_DIR / "research" / "r21" / "w2000_table.parquet")}
    D = r12.Data.__new__(r12.Data)
    D.close, D.dates = close, close.index
    k = (f["amount"] / f["volume"].where(f["volume"] > 0)) / ((f["open"] + f["high"] + f["low"] + close) / 4)
    D.raw = close * k.rolling(10, min_periods=1).median()
    D.val = close.ffill()
    D.last_valid = {c: close[c].last_valid_index() for c in close.columns}
    lf = limit_flags(close, f["preclose"])
    D.block_buy, D.block_sell = lf.eq(1), lf.eq(-1)
    D.signals = oos
    amt = f["amount"].to_numpy()
    sig = close.pct_change(fill_method=None).rolling(20, min_periods=10).std().to_numpy()
    res = {}
    for uname, uni in (("W1000", w1), ("W2000", w2)):
        by = {t: g.set_index("code")["m4"].rank(pct=True) for t, g in m4[uname].groupby("date")}
        books, prev = {}, {}
        for t in oos:
            u = uni[t]
            kept = [c for c in u if by[t].get(c, 0.0) > 0.2]
            for nm, pool in (("R200_AV_sticky", kept), ("R200_sticky", list(u))):
                ks = set(pool)
                hold = [c for c in prev.get(nm, []) if c in ks]
                for c in r22.rep(pool, 200):
                    if len(hold) >= 200:
                        break
                    if c not in hold:
                        hold.append(c)
                if len(hold) < 200:
                    hold += [c for c in pool if c not in hold][:200 - len(hold)]
                books.setdefault(nm, {})[t] = {c: 1 / 200 for c in hold}
                prev[nm] = hold
        for nm, wmap in books.items():
            for cap in CAPS:
                eq, log = simulate_log(D, cap, wmap)
                if not log:
                    continue
                L = pd.DataFrame(log, columns=["i", "j", "v"])
                L["amt"] = amt[L["i"], L["j"]]
                L["sig"] = sig[L["i"], L["j"]]
                ok = L["amt"] > 0                # orders on a day with no recorded amount are counted, not priced
                n_noamt = int((~ok).sum())
                L = L[ok].copy()
                L["part"] = L["v"] / L["amt"]
                yrs = (eq.index[-1] - eq.index[0]).days / 365.25
                avg_eq = float(eq.mean())
                row = {"cagr": r12.stats(eq)["cagr"], "orders": len(L), "orders_without_amount": n_noamt,
                       "participation_median": float(L["part"].median()),
                       "participation_p95": float(L["part"].quantile(0.95)),
                       "share_orders_over_5pct": float((L["part"] > 0.05).mean()),
                       "share_orders_over_10pct": float((L["part"] > 0.10).mean())}
                for Y in YS:
                    cost = (Y * L["sig"].fillna(L["sig"].median()) * np.sqrt(L["part"].clip(lower=0))) * L["v"]
                    row[f"impact_drag_pct_per_year_Y{Y}"] = float(cost.sum() / avg_eq / yrs * 100)
                res.setdefault(uname, {}).setdefault(nm, {})[str(cap)] = row
                print(uname, nm, cap, json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""R22 (docs/research/ai_discovery_ledger.md): capital-constrained construction of the W1000 avoid
book. EXPLORATORY (W1000 has been seen); it chooses the construction R21 registers for W2000.

Months 2019-01..2026-10, the R12 simulator (raw-price 100-share lots, CNY 5 minimum commission,
stamp tax, 5 bp slippage, limit no-fill), capitals 300k / 1M / 3M / 10M, plus 100M as the funded
reference. Equal weight within each book. "kept" = W1000 names outside the R2 model's
predicted-worst 20% (as R13b).
  EW / AV            all 1,000 / the 800 kept
  L{k} / L{k}_AV     the k largest by 250-day mean float cap, of all / of the kept
  R{k} / R{k}_AV     representative sample: every (n/k)-th name of the cap-sorted list (spans
                     the whole size range, unlike L{k})
  R{k}[_AV]_sticky   R{k}[_AV] for k in 100 and 200, but last month's holdings stay while still
                     in the pool (kept, or W1000 for the plain version); only the free slots are
                     refilled from the representative order. Compared with each other, the plain
                     and avoid versions share the turnover rule (added after the first run showed
                     that the sticky avoid book had no matching plain comparator)
Reported per book and capital: CAGR, vol, maxDD, Sharpe (rf 0), mean cash share at rebalance,
annual one-way turnover, and the paired excess over the 100M EW book (the funded ideal) and
over the same construction without the avoid rule.

    python scripts/research/r22_capital_construction.py [workers]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

from hermes.paths import REPO_ROOT, RESULTS_DIR
from hermes.research.backtest.limits import limit_flags
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r12_avoid_implementation as r12  # noqa: E402
import r13_overnight_wide as r13  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r22"
CAPS = [300_000, 1_000_000, 3_000_000, 10_000_000, 100_000_000]
G: dict = {}


def simulate_u(D, capital: float, wmap: dict):
    """r12.simulate, plus the cash share and one-way traded value at each rebalance."""
    from r12_avoid_implementation import BAND, COMM, LOT, MINC, SLIP, TRANSF, stamp
    cols = list(D.close.columns)
    ci = {c: i for i, c in enumerate(cols)}
    n = len(cols)
    units = np.zeros(n)
    cash = float(capital)
    dates = D.dates
    exec_of = {dates[dates.get_loc(t) + 1]: t for t in D.signals if dates.get_loc(t) + 1 < len(dates)}
    first = min(exec_of)
    val, px, raw = D.val.to_numpy(), D.close.to_numpy(), D.raw.to_numpy()
    bb, bs = D.block_buy.to_numpy(), D.block_sell.to_numpy()
    lv = np.array([dates.get_loc(D.last_valid[c]) if D.last_valid[c] is not None else -1 for c in cols])
    eq, cash_share, traded = [], [], []
    for i in range(dates.get_loc(first), len(dates)):
        d = dates[i]
        dead = (units > 0) & (lv < i)
        if dead.any():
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
            tv = 0.0
            sell = (delta < 0) & ~np.nan_to_num(bs[i]).astype(bool)
            for j in np.where(sell)[0]:
                v = -delta[j] * r[j]
                tv += v
                cash += v * (1 - SLIP) - max(COMM * v, MINC) - v * (stamp(d) + TRANSF)
                units[j] -= -delta[j] * r[j] / p[j]
                if units[j] * p[j] < 1e-6:
                    units[j] = 0.0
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
                tv += v
                cash -= cost
                units[j] += v / p[j]
            tot = cash + float(units @ np.nan_to_num(val[i]))
            cash_share.append(cash / tot)
            traded.append(tv / 2 / tot)
        eq.append(cash + float(units @ np.nan_to_num(val[i])))
    return pd.Series(eq, index=dates[dates.get_loc(first):]), float(np.mean(cash_share)), float(np.sum(traded))


def rep(names: list, k: int) -> list:
    if len(names) <= k:
        return list(names)
    idx = np.floor(np.arange(k) * len(names) / k).astype(int)
    return [names[i] for i in idx]


def build():
    hs, zz, _ = ep.membership()
    f = r13.load_all()
    close = f["close"]
    allsig = ep.month_ends(close.index, "2016-01-01")
    allsig = allsig[allsig.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    signals = allsig[(allsig >= r13.W_START) & (allsig <= r13.OOS_END)]
    uni, _u, _st = r13.build_w1000(f, signals, hs, zz)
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
    books: dict = {}
    sticky_prev: dict = {}
    for t in oos:
        u = uni[t]                                            # cap-sorted, largest first
        rk = by[t].reindex(u).rank(pct=True)
        kept = [c for c in u if rk.get(c, 0.0) > 0.2]
        put = lambda name, names: books.setdefault(name, {}).__setitem__(t, {c: 1 / len(names) for c in names})
        put("EW", u)
        put("AV", kept)
        for kk in (100, 200, 300):
            put(f"L{kk}", u[:kk])
            put(f"L{kk}_AV", kept[:kk])
            put(f"R{kk}", rep(u, kk))
            put(f"R{kk}_AV", rep(kept, kk))
        for kk in (100, 200):
            for tag, pool in (("_AV", kept), ("", u)):
                name = f"R{kk}{tag}_sticky"
                ks = set(pool)
                hold = [c for c in sticky_prev.get(name, []) if c in ks]
                for c in rep(pool, kk):
                    if len(hold) >= kk:
                        break
                    if c not in hold:
                        hold.append(c)
                if len(hold) < kk:
                    hold += [c for c in pool if c not in hold][:kk - len(hold)]
                put(name, hold)
                sticky_prev[name] = hold
    return D, books


def init_worker():
    G["D"], G["books"] = build()


def run_one(job):
    name, cap = job
    eq, cs, to = simulate_u(G["D"], cap, G["books"][name])
    return name, cap, eq, cs, to


def main(workers: int):
    OUT.mkdir(parents=True, exist_ok=True)
    D, books = build()
    names = list(books)
    jobs = [(n, c) for c in CAPS for n in names]
    with mp.Pool(workers, initializer=init_worker) as pool:
        out = pool.map(run_one, jobs, chunksize=1)
    eqs = {(n, c): e for n, c, e, _, _ in out}
    meta = {(n, c): (cs, to) for n, c, _, cs, to in out}
    ref = eqs[("EW", 100_000_000)]
    ref13 = pd.read_parquet(RESULTS_DIR / "research" / "r13" / "curves.parquet")
    gap = float((eqs[("AV", 100_000_000)].reindex(ref13.index) / ref13["M4_avoid"] - 1).abs().max())
    res = {"months": len(D.signals), "reproduces_r13b_max_rel_gap": gap, "books": {}}
    if gap > 1e-9:
        raise SystemExit(f"does not reproduce R13b: {gap}")
    for (n, c), e in eqs.items():
        m = r12.monthly(e)
        st = r12.stats(e)
        st.update({"vol": float(m.std() * np.sqrt(12)), "sharpe": float(m.mean() / m.std() * np.sqrt(12)),
                   "cash_share_mean": meta[(n, c)][0],
                   "turnover_ann": meta[(n, c)][1] / (len(D.signals) / 12),
                   "vs_EW_100M": r12.paired(e, ref)})
        plain = n.replace("_AV", "") if "_AV" in n else ("EW" if n == "AV" else None)
        if plain and (plain, c) in eqs and plain != n:
            st["vs_plain_same_capital"] = r12.paired(e, eqs[(plain, c)])
        res["books"].setdefault(n, {})[str(c)] = st
    pd.DataFrame({f"{n}@{c}": e for (n, c), e in eqs.items()}).to_parquet(OUT / "curves.parquet")
    (OUT / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for n in names:
        print(n, {c: (round(v["cagr"] * 100, 2), round(v["maxdd"] * 100, 1), round(v["cash_share_mean"] * 100, 1))
                  for c, v in res["books"][n].items()}, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)

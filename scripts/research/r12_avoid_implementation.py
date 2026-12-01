"""R12 (docs/research/ai_discovery_ledger.md): can the R7 avoid signal be held in an implementable
HS300 book? Sparse, sector-stratified and cap-weighted constructions, each with and without the
M4 exclusion, simulated at nine capitals with raw-price lot sizing, the minimum commission, the
date-dependent stamp tax and limit no-fill; ML exclusion against simple-rule exclusion.

    python scripts/research/r12_avoid_implementation.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from hermes.data.lake import load_close_panel
from hermes.paths import PARQUET_DIR, REPO_ROOT, RESULTS_DIR
from hermes.research.backtest.limits import limit_flags
from hermes.research.factors import library as fl
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
from r7_avoid_overlay import nw_t  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r12"
R2 = RESULTS_DIR / "research" / "r2" / "predictions.parquet"
CAPS = [10_000, 30_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000, 20_000_000, 100_000_000]
COMM, MINC, TRANSF, SLIP, LOT = 2.5e-4, 5.0, 1e-5, 5e-4, 100
STAMP_CUT = pd.Timestamp("2023-08-28")
BAND = 0.20            # skip an order on a continuing holding if |change| < 20% of its target
AVOID_Q = 0.20


def stamp(d) -> float:
    return 1e-3 if d < STAMP_CUT else 5e-4


def sector_of(csrc) -> str:
    if not isinstance(csrc, str) or not csrc:
        return "U"
    return csrc[:3] if csrc.startswith("C") else csrc[:1]


class Data:
    def __init__(self):
        hs, _zz, union = ep.membership()
        self.hs = hs
        f = ep.load_fields(union)
        idx = f["close"].index
        ext = {k: load_close_panel(codes=union, field=k).reindex(idx)
               for k in ("open", "high", "low", "volume", "preclose")}
        close = f["close"]
        self.close = close
        k = (f["amount"] / ext["volume"].where(ext["volume"] > 0)) / (
            (ext["open"] + ext["high"] + ext["low"] + close) / 4)
        self.raw = close * k.rolling(10, min_periods=1).median()
        self.val = close.ffill()
        self.last_valid = {c: close[c].last_valid_index() for c in close.columns}
        lf = limit_flags(close, ext["preclose"])
        self.block_buy, self.block_sell = lf.eq(1), lf.eq(-1)
        self.fcap = fl.float_cap(f["amount"], f["turn"]).rolling(20, min_periods=10).mean()
        mask = ep.member_mask(idx, close.columns, hs)
        p = ep.feature_panels(f, mask)
        bad = {"vol20": p["vol20"], "turn20": p["turn20"], "maxret20": p["maxret20"],
               "r20": p["r20"], "low_ep": -p["ep"]}
        self.rule_panels = bad
        ind = pd.read_parquet(PARQUET_DIR / "industry_csrc.parquet")
        self.sector = {c: sector_of(s) for c, s in zip(ind["code"], ind["csrc"])}
        r2 = pd.read_parquet(R2)
        self.signals = sorted(r2["date"].unique())
        self.m4 = r2.pivot(index="date", columns="code", values="M4")
        self.dates = idx

    def members(self, t):
        m = [c for c in self.hs(t) if c in self.close.columns and not np.isnan(self.close.at[t, c])]
        return sorted(m)

    def avoid(self, t, mem, how):
        if how is None:
            return set()
        if how == "M4":
            s = self.m4.loc[t].reindex(mem).dropna()
            return set(s.index[s.rank(pct=True) <= AVOID_Q])
        if how == "composite":
            rk = pd.concat([v.loc[t].reindex(mem).rank(pct=True) for v in self.rule_panels.values()],
                           axis=1).mean(axis=1).dropna()
            return set(rk.index[rk.rank(pct=True) > 1 - AVOID_Q])
        s = self.rule_panels[how].loc[t].reindex(mem).dropna()
        return set(s.index[s.rank(pct=True) > 1 - AVOID_Q])


def weights(D: Data, t, kind: str, how) -> dict:
    mem = D.members(t)
    av = D.avoid(t, mem, how)
    cap = D.fcap.loc[t].reindex(mem).fillna(0.0)
    keep = [c for c in mem if c not in av]
    if kind == "EW":
        return {c: 1 / len(keep) for c in keep}
    if kind == "CW":
        w = cap.reindex(keep)
        return (w / w.sum()).to_dict()
    n = int(kind[1:])                              # S<n>: sector-stratified sparse
    sec = pd.Series({c: D.sector.get(c, "U") for c in mem})
    sw = cap.groupby(sec).sum()
    sw = sw / sw.sum()
    quota = (sw * n)
    slots = np.floor(quota).astype(int)
    rem = (quota - slots).sort_values(ascending=False)
    for s in rem.index[: n - slots.sum()]:
        slots[s] += 1
    out = {}
    for s, k in slots.items():
        if k <= 0:
            continue
        cand = cap[[c for c in sec.index[sec == s] if c not in av]].sort_values(ascending=False)
        pick = cand.iloc[:k]
        if pick.sum() <= 0:
            continue
        for c, v in pick.items():
            out[c] = sw[s] * v / pick.sum()
    tot = sum(out.values())
    return {c: v / tot for c, v in out.items()}


def simulate(D: Data, capital: float, wmap: dict) -> pd.Series:
    cols = list(D.close.columns)
    ci = {c: i for i, c in enumerate(cols)}
    n = len(cols)
    units = np.zeros(n)
    cash = float(capital)
    dates = D.dates
    exec_of = {dates[dates.get_loc(t) + 1]: t for t in D.signals if dates.get_loc(t) + 1 < len(dates)}
    first = min(exec_of)
    val = D.val.to_numpy()
    px = D.close.to_numpy()
    raw = D.raw.to_numpy()
    bb, bs = D.block_buy.to_numpy(), D.block_sell.to_numpy()
    lv = np.array([dates.get_loc(D.last_valid[c]) if D.last_valid[c] is not None else -1 for c in cols])
    eq = []
    for i in range(dates.get_loc(first), len(dates)):
        d = dates[i]
        # forced exit of names whose series has ended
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
            sell = (delta < 0) & ~np.nan_to_num(bs[i]).astype(bool)
            for j in np.where(sell)[0]:
                v = -delta[j] * r[j]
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
                cash -= cost
                units[j] += v / p[j]
        eq.append(cash + float(units @ np.nan_to_num(val[i])))
    return pd.Series(eq, index=dates[dates.get_loc(first):])


def monthly(eq: pd.Series) -> pd.Series:
    return eq.resample("ME").last().pct_change().dropna()


def paired(a: pd.Series, b: pd.Series) -> dict:
    ex = (monthly(a) - monthly(b)).dropna()
    yearly = ex.groupby(ex.index.year).apply(lambda s: (1 + s).prod() - 1)
    return {"excess_ann": float(ex.mean() * 12), "te_ann": float(ex.std() * np.sqrt(12)),
            "nw_t": nw_t(ex), "years_pos": int((yearly > 0).sum()), "years": len(yearly)}


def stats(eq: pd.Series) -> dict:
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"cagr": float((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1),
            "maxdd": float((eq / eq.cummax() - 1).min())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = Data()
    W = {}
    for kind in ("EW", "CW", "S20", "S30", "S50", "S100"):
        for how in (None, "M4"):
            W[(kind, how)] = {t: weights(D, t, kind, how) for t in D.signals}
    for how in ("composite", "vol20", "turn20", "maxret20", "r20", "low_ep"):
        W[("EW", how)] = {t: weights(D, t, "EW", how) for t in D.signals}

    res, curves = {}, {}
    for cap in CAPS:
        for kind in ("EW", "CW", "S20", "S30", "S50", "S100"):
            a = simulate(D, cap, W[(kind, "M4")])
            b = simulate(D, cap, W[(kind, None)])
            curves[(kind, "M4", cap)], curves[(kind, None, cap)] = a, b
            res[f"{kind}@{cap}"] = {"avoid": stats(a), "plain": stats(b), "paired": paired(a, b)}
        print(f"cap {cap} done", flush=True)
    bench = curves[("CW", None, 100_000_000)]
    for key in list(res):
        kind, cap = key.split("@")
        res[key]["avoid_vs_CW300_100M"] = paired(curves[(kind, "M4", int(cap))], bench)
        res[key]["plain_vs_CW300_100M"] = paired(curves[(kind, None, int(cap))], bench)

    big = 100_000_000
    rules = {how: simulate(D, big, W[("EW", how)]) for how in
             ("composite", "vol20", "turn20", "maxret20", "r20", "low_ep")}
    ew = curves[("EW", None, big)]
    em4 = curves[("EW", "M4", big)]
    res["rules_EW_100M"] = {h: paired(e, ew) for h, e in rules.items()} | {"M4": paired(em4, ew)}
    y = (monthly(em4) - monthly(ew)).dropna()
    x = (monthly(rules["composite"]) - monthly(ew)).reindex(y.index)
    beta = float(np.polyfit(x, y, 1)[0])
    res["incremental_M4_over_composite"] = {"beta": beta, "alpha_ann": float((y - beta * x).mean() * 12),
                                            "alpha_nw_t": nw_t(y - beta * x),
                                            "corr": float(np.corrcoef(x, y)[0, 1])}
    # turnover and binding of the avoid set
    sets = {t: D.avoid(t, D.members(t), "M4") for t in D.signals}
    keep = [len(sets[a] & sets[b]) / max(1, len(sets[a])) for a, b in zip(D.signals[:-1], D.signals[1:])]
    res["avoid_set_month_overlap"] = float(np.mean(keep))
    for kind in ("S20", "S30", "S50", "S100", "CW"):
        sub = []
        for t in D.signals:
            wp = W[(kind, None)][t]
            sub.append(sum(v for c, v in wp.items() if c in sets[t]))
        res[f"plain_{kind}_weight_in_avoid_set"] = float(np.mean(sub))

    # registered tests
    prim = res["S50@1000000"]["paired"]
    sec = {k: res[k]["paired"]["nw_t"] for k in ("S20@100000", "S30@500000", "S100@5000000", "CW@100000000")}
    p = {k: 1 - norm.cdf(v) for k, v in sec.items()}
    order = sorted(p, key=p.get)
    res["secondary_holm_p"] = {k: min(1.0, max(p[order[j]] * (len(order) - j) for j in range(order.index(k) + 1)))
                               for k in order}
    res["criteria"] = {"primary_excess_pos": prim["excess_ann"] > 0, "primary_nw_t_ge_2": prim["nw_t"] >= 2.0}
    res["verdict"] = "PASS" if all(res["criteria"].values()) else "FAIL"
    res["incremental_verdict"] = "PASS" if res["incremental_M4_over_composite"]["alpha_nw_t"] >= 2.0 else "FAIL"
    pd.DataFrame({f"{k[0]}_{k[1]}_{k[2]}": v for k, v in curves.items()}).to_parquet(OUT / "curves.parquet")
    (OUT / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("criteria", "verdict", "incremental_verdict",
                                          "incremental_M4_over_composite", "rules_EW_100M",
                                          "secondary_holm_p", "avoid_set_month_overlap")}, indent=1))
    for k, v in res.items():
        if "@" in k:
            print(f"{k:>16} paired {v['paired']['excess_ann']:+.2%} t {v['paired']['nw_t']:+.2f} "
                  f"TE {v['paired']['te_ann']:.2%} | avoid cagr {v['avoid']['cagr']:+.2%} "
                  f"vs CW {v['avoid_vs_CW300_100M']['excess_ann']:+.2%} TE {v['avoid_vs_CW300_100M']['te_ann']:.2%}")


if __name__ == "__main__":
    main()

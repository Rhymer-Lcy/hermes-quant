"""R9 (docs/research/ai_discovery_ledger.md): Shenwan level-1 industry rotation.

    python scripts/research/r9_industry_rotation.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import norm
from sklearn.linear_model import Ridge

from hermes.data.sw_indices import SW1_CODES, load_sw_indices
from hermes.paths import REPO_ROOT, RESULTS_DIR

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r9"
OOS_START, OOS_END = pd.Timestamp("2008-01-01"), pd.Timestamp("2026-10-31")
COST = 0.001
TOP = 5
SEED = 20261201
FEATS = ["r1", "r3", "r6", "mom12_1", "vol20", "vol60", "rel3", "mdd6", "dist_high", "skew60"]


def nw_t(x, lags=3):
    x = np.asarray(pd.Series(x).dropna())
    n, e = len(x), x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load_sw_indices()
    raw.index = pd.to_datetime(raw.index)
    px = raw[SW1_CODES].sort_index()
    hs = raw["sh.000300"].reindex(px.index)
    ret = px.pct_change(fill_method=None)
    f = {
        "r1": px.pct_change(21, fill_method=None), "r3": px.pct_change(63, fill_method=None),
        "r6": px.pct_change(126, fill_method=None),
        "mom12_1": px.shift(21) / px.shift(252) - 1,
        "vol20": ret.rolling(20, min_periods=15).std(), "vol60": ret.rolling(60, min_periods=40).std(),
        "rel3": px.pct_change(63, fill_method=None).sub(hs.pct_change(63, fill_method=None), axis=0),
        "mdd6": px / px.rolling(126, min_periods=80).max() - 1,
        "dist_high": px / px.rolling(250, min_periods=150).max(),
        "skew60": ret.rolling(60, min_periods=40).skew(),
    }
    idx = px.index
    ends = pd.Series(idx, index=idx).groupby(idx.to_period("M")).max()
    sig = pd.DatetimeIndex(ends[ends >= "2001-01-01"])
    sig = sig[sig.map(lambda s: idx.get_loc(s) + 1 < len(idx))]
    # label: next-day close after t -> next-day close after the next signal
    lab = {}
    for a, b in zip(sig[:-1], sig[1:]):
        pa, pb = idx.get_loc(a) + 1, idx.get_loc(b) + 1
        if pb < len(idx):
            lab[a] = px.iloc[pb] / px.iloc[pa] - 1
    lab = pd.DataFrame(lab).T
    rows = []
    for t in sig:
        avail = [c for c in SW1_CODES if not np.isnan(f["mom12_1"].loc[t, c])]
        if len(avail) < 10:
            continue
        x = pd.DataFrame({k: v.loc[t, avail] for k, v in f.items()})
        x["label"] = lab.loc[t, avail] if t in lab.index else np.nan
        x["date"], x["code"] = t, avail
        rows.append(x)
    d = pd.concat(rows, ignore_index=True)
    d[FEATS] = d.groupby("date")[FEATS].rank(pct=True) - 0.5
    d[FEATS] = d[FEATS].fillna(0.0)
    d["y"] = d.groupby("date")["label"].rank(pct=True) - 0.5
    months = sorted(d["date"].unique())
    preds = []
    for i, t in enumerate(months):
        if t < OOS_START or t > OOS_END:
            continue
        tr = d[d["date"].isin(months[:max(0, i - 1)]) & d["y"].notna()]
        te = d[d["date"] == t].copy()
        X, y = tr[FEATS].to_numpy(), tr["y"].to_numpy()
        te["I1"] = Ridge(alpha=10.0).fit(X, y).predict(te[FEATS].to_numpy())
        te["I2"] = LGBMRegressor(n_estimators=100, num_leaves=7, learning_rate=0.03,
                                 min_child_samples=50, subsample=0.8, subsample_freq=1,
                                 random_state=SEED, n_jobs=4, verbosity=-1).fit(X, y).predict(te[FEATS].to_numpy())
        te["I3"] = te[["I1", "I2"]].rank(pct=True).mean(axis=1)
        te["S1"], te["S2"] = te["mom12_1"], -te["r1"]
        preds.append(te)
    pr = pd.concat(preds, ignore_index=True)
    pr.to_parquet(OUT / "predictions.parquet", index=False)

    cands = ["I1", "I2", "I3", "S1", "S2"]
    rets, prev = {c: [] for c in cands + ["EW"]}, {c: set() for c in cands}
    dates = []
    for t, g in pr.groupby("date"):
        g = g.dropna(subset=["label"])
        if g.empty:
            continue
        dates.append(t)
        rets["EW"].append(g["label"].mean())
        for c in cands:
            pick = set(g.nlargest(TOP, c)["code"])
            turnover = len(pick ^ prev[c]) / (2 * TOP) if prev[c] else 1.0
            gross = g.set_index("code").loc[list(pick), "label"].mean()
            rets[c].append(gross - 2 * COST * turnover)
            prev[c] = pick
    m = pd.DataFrame(rets, index=pd.DatetimeIndex(dates))
    m.to_csv(OUT / "monthly.csv")
    out = {"oos": [str(m.index[0].date()), str(m.index[-1].date()), len(m)]}
    ic = {}
    for c in cands:
        ic[c] = float(pr.dropna(subset=["label"]).groupby("date").apply(
            lambda g: g[c].corr(g["label"], method="spearman"), include_groups=False).mean())
    for c in cands + ["EW"]:
        eq = (1 + m[c]).cumprod()
        ex = m[c] - m["EW"]
        yearly = ex.groupby(ex.index.year).apply(lambda s: (1 + s).prod() - 1)
        out[c] = {"cagr": float(eq.iloc[-1] ** (12 / len(m)) - 1),
                  "maxdd": float((eq / eq.cummax() - 1).min()), "net_total": float(eq.iloc[-1] - 1),
                  "excess_ann": float(ex.mean() * 12),
                  "nw_t": None if c == "EW" else nw_t(ex), "ic": ic.get(c),
                  "years_pos": int((yearly > 0).sum()), "years": len(yearly)}
    p = {c: 1 - norm.cdf(out[c]["nw_t"]) for c in cands}
    order = sorted(p, key=p.get)
    out["holm_p"] = {c: min(1.0, max(p[order[k]] * (len(cands) - k) for k in range(order.index(c) + 1)))
                     for c in order}
    i3 = out["I3"]
    out["criteria"] = {"nw_t_ge_2": i3["nw_t"] >= 2.0,
                       "net_above_S1_S2": i3["net_total"] > max(out["S1"]["net_total"], out["S2"]["net_total"]),
                       "years_ge_60pct": i3["years_pos"] >= 0.6 * i3["years"]}
    out["verdict"] = "PASS" if all(out["criteria"].values()) else "FAIL"
    (OUT / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("oos", "criteria", "verdict", "holm_p")}, indent=1))
    for c in cands + ["EW"]:
        v = out[c]
        print(f"{c:>3}: cagr {v['cagr']:+.1%} dd {v['maxdd']:.1%} ex/yr {v['excess_ann']:+.2%} "
              f"t {v['nw_t']} ic {v['ic']} yrs+ {v['years_pos']}/{v['years']}")


if __name__ == "__main__":
    main()

"""R7 (docs/research/ai_discovery_ledger.md): exclusion overlay on a broad HS300 book, the breadth
curve behind R2, and a downside classifier M8.

    python scripts/research/r7_avoid_overlay.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import norm

from hermes.live.strategy import DEPLOYED, deployed_signal
from hermes.paths import REPO_ROOT, RESULTS_DIR
from hermes.research.backtest.portfolio import signal_portfolio_backtest
from hermes.research.ml import eq_panel as ep

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r7"
R2 = RESULTS_DIR / "research" / "r2" / "predictions.parquet"
OOS_START, OOS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2026-10-31")
BIG = 100_000_000
SEED = 20261201


def nw_t(x, lags=3):
    x = np.asarray(pd.Series(x).dropna())
    n, e = len(x), x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n))


def train_m8(d, signals):
    months, preds = list(signals), []
    d = d.copy()
    d["bad"] = (d.groupby("date")["label"].rank(pct=True) <= 0.2).astype(float).where(d["label"].notna())
    for i, t in enumerate(months):
        if t < OOS_START or t > OOS_END:
            continue
        tr = d[d["date"].isin(months[:max(0, i - 1)]) & d["bad"].notna()]
        if tr["date"].nunique() < 36:
            continue
        te = d[d["date"] == t]
        clf = LGBMClassifier(n_estimators=400, num_leaves=31, learning_rate=0.03,
                             min_child_samples=200, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.7, random_state=SEED, n_jobs=6, verbosity=-1)
        clf.fit(tr[ep.FEATURES], tr["bad"])
        o = te[["date", "code", "in_hs300"]].copy()
        o["M8"] = -clf.predict_proba(te[ep.FEATURES])[:, 1]          # higher = safer
        preds.append(o)
    return pd.concat(preds, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hs_asof, zz_asof, union = ep.membership()
    f = ep.load_fields(union)
    close = f["close"]
    panels = ep.feature_panels(f, ep.member_mask(close.index, close.columns, hs_asof))
    signals = ep.month_ends(close.index, "2016-01-01")
    signals = signals[signals.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    lab = ep.labels(close, signals)
    d = ep.long_table(panels, lab, signals, hs_asof, zz_asof)
    m8 = train_m8(d, signals)
    m8.to_parquet(OUT / "m8_predictions.parquet", index=False)
    r2 = pd.read_parquet(R2)
    oos = sorted(set(r2["date"]) & set(m8["date"]))
    piv = lambda df, c: df.pivot(index="date", columns="code", values=c).reindex(index=oos, columns=close.columns)
    s4, s8 = piv(r2, "M4"), piv(m8, "M8")
    s0 = deployed_signal(close, f["peTTM"], hs_asof, DEPLOYED).loc[oos]
    flat = pd.DataFrame(1.0, index=oos, columns=close.columns)
    start = close.index[close.index.get_loc(oos[0]) - 1]
    end = close.index[min(close.index.get_loc(oos[-1]) + 25, len(close.index) - 1)]
    px = close.loc[start:end]
    run = lambda s, n, cap=BIG: signal_portfolio_backtest(px, s, cap, n_hold=n, members_asof=hs_asof)
    mon = lambda r: r.equity.resample("ME").last().pct_change().dropna()

    books = {"B": run(flat, 400), "O4": run(s4, 240), "O8": run(s8, 240)}
    out = {"oos": [str(pd.Timestamp(oos[0]).date()), str(pd.Timestamp(oos[-1]).date()), len(oos)]}
    mb = mon(books["B"])
    for k, r in books.items():
        eq = r.equity
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        ex = (mon(r) - mb).dropna()
        yearly = ex.groupby(ex.index.year).apply(lambda s: (1 + s).prod() - 1)
        out[k] = {"net_total": float(eq.iloc[-1] / eq.iloc[0] - 1),
                  "cagr": float((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1),
                  "maxdd": float((eq / eq.cummax() - 1).min()), "avg_names": float(r.avg_names_held),
                  "excess_total": float((1 + ex).prod() - 1), "excess_ann": float(ex.mean() * 12),
                  "te_ann": float(ex.std() * np.sqrt(12)),
                  "nw_t": None if k == "B" else nw_t(ex), "years_pos": int((yearly > 0).sum()),
                  "years": len(yearly), "yearly": {int(a): float(b) for a, b in yearly.items()}}
    p = {k: 1 - norm.cdf(out[k]["nw_t"]) for k in ["O4", "O8"]}
    order = sorted(p, key=p.get)
    out["holm_p"] = {k: min(1.0, max(p[order[j]] * (2 - j) for j in range(order.index(k) + 1))) for k in order}
    o4 = out["O4"]
    out["criteria"] = {"nw_t_ge_2": o4["nw_t"] >= 2.0, "excess_total_pos": o4["excess_total"] > 0,
                       "years_ge_5": o4["years_pos"] >= 5}
    out["verdict"] = "PASS" if all(out["criteria"].values()) else "FAIL"

    # descriptive: breadth curve and veto binding
    breadth = {}
    for n in (10, 30, 50, 100):
        for name, s in (("M0", s0), ("M4", s4)):
            r = run(s, n, 10_000_000)
            eq = r.equity
            breadth[f"{name}_top{n}"] = {"net_total": float(eq.iloc[-1] / eq.iloc[0] - 1),
                                         "maxdd": float((eq / eq.cummax() - 1).min())}
        ex = (mon(run(s4, n, 10_000_000)) - mon(run(s0, n, 10_000_000))).dropna()
        breadth[f"M4_minus_M0_top{n}_nw_t"] = nw_t(ex)
    out["breadth"] = breadth
    q8 = s8.rank(axis=1, pct=True)
    binds = []
    for t in oos:
        sc = s0.loc[t].dropna()
        sc = sc[sc.index.isin(list(hs_asof(t)))]
        top = sc.nlargest(10).index
        hsq = s8.loc[t][s8.loc[t].index.isin(list(hs_asof(t)))].rank(pct=True)
        binds.append(int((hsq.reindex(top) <= 0.2).sum()))
    out["veto_binds_per_month"] = float(np.mean(binds))
    (OUT / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

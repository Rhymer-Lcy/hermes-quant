"""R2 (docs/research/ai_discovery_ledger.md): equity cross-sectional ML on a wide PIT universe,
judged in the deployed HS300 top-10 book through the production engine.

    python scripts/research/r2_equity_ml.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import norm
from sklearn.linear_model import Ridge

from hermes.live.strategy import DEPLOYED, deployed_signal
from hermes.paths import REPO_ROOT, RESULTS_DIR
from hermes.research.backtest.portfolio import signal_portfolio_backtest
from hermes.research.ml import eq_panel as ep

assert "hermes-research" in str(REPO_ROOT), REPO_ROOT
OUT = RESULTS_DIR / "research" / "r2"
FEATURE_START = "2016-01-01"
OOS_START = pd.Timestamp("2019-01-01")
OOS_END = pd.Timestamp("2026-10-31")
MIN_TRAIN = 36
SEED = 20261201
CAPITAL = 1_000_000


def nw_t(x, lags=3):
    x = np.asarray(x.dropna())
    n, e = len(x), x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n))


def walk_forward(d, signals, feats):
    preds = []
    months = list(signals)
    for i, t in enumerate(months):
        if t < OOS_START or t > OOS_END:
            continue
        tr = d[d["date"].isin(months[:max(0, i - 1)]) & d["y"].notna()]
        te = d[d["date"] == t]
        if tr["date"].nunique() < MIN_TRAIN:
            continue
        X, y = tr[feats].to_numpy(), tr["y"].to_numpy()
        out = te[["date", "code", "in_hs300"]].copy()
        out["M1"] = Ridge(alpha=10.0).fit(X, y).predict(te[feats].to_numpy())
        m2 = LGBMRegressor(n_estimators=400, num_leaves=31, learning_rate=0.03,
                           min_child_samples=200, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, n_jobs=6,
                           verbosity=-1)
        out["M2"] = m2.fit(X, y).predict(te[feats].to_numpy())
        out["M4"] = out[["M1", "M2"]].rank(pct=True).mean(axis=1)
        preds.append(out)
        print(f"  {t.date()} train {tr['date'].nunique()} months {len(tr)} rows", flush=True)
    return pd.concat(preds, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hs_asof, zz_asof, union = ep.membership()
    f = ep.load_fields(union)
    close = f["close"]
    hs_mask = ep.member_mask(close.index, close.columns, hs_asof)
    panels = ep.feature_panels(f, hs_mask)
    signals = ep.month_ends(close.index, FEATURE_START)
    signals = signals[signals.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    lab = ep.labels(close, signals)
    d = ep.long_table(panels, lab, signals, hs_asof, zz_asof)
    print(f"long table {len(d)} rows, {d['date'].nunique()} months, HS300 rows {d['in_hs300'].sum()}")
    pr = walk_forward(d, signals, ep.FEATURES)
    pr.to_parquet(OUT / "predictions.parquet", index=False)

    dep = deployed_signal(close, f["peTTM"], hs_asof, DEPLOYED)
    oos = sorted(pr["date"].unique())
    sig = {"M0": dep.loc[oos]}
    for m in ["M1", "M2", "M4"]:
        sig[m] = pr.pivot(index="date", columns="code", values=m).reindex(columns=close.columns)
    hs_rank = lambda s: s.where(pd.DataFrame({t: close.columns.isin(list(hs_asof(t))) for t in s.index},
                                             index=close.columns).T).rank(axis=1, pct=True)
    sig["M5"] = 0.5 * hs_rank(sig["M0"]) + 0.5 * hs_rank(sig["M4"])

    # rank IC inside HS300
    lab_l = lab.stack().rename("label")
    lab_l.index.names = ["date", "code"]
    ic = {}
    for m, s in sig.items():
        st = s.stack().rename("s")
        st.index.names = ["date", "code"]
        j = st.to_frame().join(lab_l, how="inner").reset_index()
        j = j[[c in hs_asof(t) for t, c in zip(j["date"], j["code"])]]
        ic[m] = float(j.groupby("date").apply(lambda g: g["s"].corr(g["label"], method="spearman"),
                                              include_groups=False).mean())

    start = close.index[close.index.get_loc(oos[0]) - 1]
    end = close.index[min(close.index.get_loc(oos[-1]) + 25, len(close.index) - 1)]
    px = close.loc[start:end]
    runs = {m: signal_portfolio_backtest(px, s, CAPITAL, n_hold=10, members_asof=hs_asof)
            for m, s in sig.items()}
    mon = {m: r.equity.resample("ME").last().pct_change().dropna() for m, r in runs.items()}
    summary = {"ic_mean_hs300": ic, "oos": [str(pd.Timestamp(oos[0]).date()), str(pd.Timestamp(oos[-1]).date())]}
    for m, r in runs.items():
        eq = r.equity
        dd = float((eq / eq.cummax() - 1).min())
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        ex = (mon[m] - mon["M0"]).dropna()
        yearly = ex.groupby(ex.index.year).apply(lambda s: (1 + s).prod() - 1)
        summary[m] = {"net_total": float(eq.iloc[-1] / eq.iloc[0] - 1),
                      "cagr": float((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1), "maxdd": dd,
                      "excess_nw_t": None if m == "M0" else nw_t(ex),
                      "years_positive": int((yearly > 0).sum()), "years": len(yearly),
                      "yearly_excess": {int(k): float(v) for k, v in yearly.items()},
                      "avg_names": float(r.avg_names_held)}
    pd.DataFrame({m: r.equity for m, r in runs.items()}).to_csv(OUT / "equity.csv")
    p = {m: 1 - norm.cdf(summary[m]["excess_nw_t"]) for m in ["M1", "M2", "M4", "M5"]}
    order = sorted(p, key=p.get)
    holm = {m: min(1.0, max(p[order[k]] * (4 - k) for k in range(order.index(m) + 1))) for m in order}
    s4, s0 = summary["M4"], summary["M0"]
    crit = {"a_net_above_M0": s4["net_total"] > s0["net_total"],
            "b_nw_t_ge_2": s4["excess_nw_t"] >= 2.0,
            "c_years_ge_5_of_8": s4["years_positive"] >= 5,
            "d_maxdd_within_5pp": s4["maxdd"] >= s0["maxdd"] - 0.05}
    summary.update({"holm_p": holm, "criteria": crit, "verdict": "PASS" if all(crit.values()) else "FAIL"})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("ic_mean_hs300", "criteria", "verdict", "holm_p", "oos")}, indent=1))
    for m in sig:
        v = summary[m]
        print(f"{m}: net {v['net_total']:+.1%} cagr {v['cagr']:+.1%} dd {v['maxdd']:.1%} "
              f"t {v['excess_nw_t']} yrs+ {v['years_positive']}/{v['years']} names {v['avg_names']:.1f}")


if __name__ == "__main__":
    sys.exit(main())

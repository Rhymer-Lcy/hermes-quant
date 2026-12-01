"""Evaluate registered equity candidates exactly as R2 did: HS300 rank IC, production-engine
HS300 top-10 net curves, monthly excess over M0, Newey-West t, yearly excess, Holm.

    python scripts/research/eval_equity.py <study> <primary> <cand,cand,...> <pred.parquet:col[,col]>... [--months a..b]

Candidates named "rank:A+B" are within-month rank means of existing candidates (HS300 only).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from hermes.live.strategy import DEPLOYED, deployed_signal
from hermes.paths import REPO_ROOT, RESULTS_DIR
from hermes.research.backtest.portfolio import signal_portfolio_backtest
from hermes.research.ml import eq_panel as ep

assert "hermes-research" in str(REPO_ROOT)
CAPITAL = 1_000_000


def nw_t(x, lags=3):
    x = np.asarray(x.dropna())
    n, e = len(x), x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n))


def main(argv):
    study, primary, cands = argv[0], argv[1], argv[2].split(",")
    srcs = [a for a in argv[3:] if not a.startswith("--")]
    months = next((a.split("=")[1] for a in argv if a.startswith("--months=")), None)
    out = RESULTS_DIR / "research" / study
    out.mkdir(parents=True, exist_ok=True)
    hs_asof, _zz, union = ep.membership()
    close = ep.load_close_panel(codes=union, field="close")
    pe = ep.load_close_panel(codes=union, field="peTTM").reindex(close.index)
    hs_mask_m = lambda idx: pd.DataFrame({t: close.columns.isin(list(hs_asof(t))) for t in idx},
                                         index=close.columns).T
    sig = {}
    for s in srcs:
        path, cols = s.split(":")
        pr = pd.read_parquet(path)
        for c in cols.split(","):
            sig[c] = pr.pivot(index="date", columns="code", values=c).reindex(columns=close.columns)
    oos = sorted(set.intersection(*[set(v.dropna(how="all").index) for v in sig.values()]))
    if months:
        a, b = (pd.Timestamp(x) for x in months.split(".."))
        oos = [t for t in oos if a <= t <= b]
    sig = {k: v.loc[oos] for k, v in sig.items()}
    sig["M0"] = deployed_signal(close, pe, hs_asof, DEPLOYED).loc[oos]
    mask = hs_mask_m(oos)
    for c in cands:
        if c.startswith("rank:"):
            parts = c[5:].split("+")
            sig[c] = sum(sig[p].where(mask).rank(axis=1, pct=True) for p in parts) / len(parts)

    signals = ep.month_ends(close.index, "2016-01-01")
    signals = signals[signals.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    lab = ep.labels(close, signals)
    ic, ic_t = {}, {}
    for m, s in sig.items():
        per = []
        for t in oos:
            if t not in lab.index:
                continue
            a = s.loc[t].where(mask.loc[t])
            j = pd.concat([a, lab.loc[t]], axis=1).dropna()
            if len(j) > 30:
                per.append(j.iloc[:, 0].corr(j.iloc[:, 1], method="spearman"))
        per = pd.Series(per)
        ic[m], ic_t[m] = float(per.mean()), float(per.mean() / per.std() * np.sqrt(len(per)))

    start = close.index[close.index.get_loc(oos[0]) - 1]
    end = close.index[min(close.index.get_loc(oos[-1]) + 25, len(close.index) - 1)]
    px = close.loc[start:end]
    runs = {m: signal_portfolio_backtest(px, s, CAPITAL, n_hold=10, members_asof=hs_asof)
            for m, s in sig.items()}
    mon = {m: r.equity.resample("ME").last().pct_change().dropna() for m, r in runs.items()}
    summary = {"oos": [str(pd.Timestamp(oos[0]).date()), str(pd.Timestamp(oos[-1]).date()), len(oos)],
               "ic_mean_hs300": ic, "ic_t": ic_t}
    for m, r in runs.items():
        eq = r.equity
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        ex = (mon[m] - mon["M0"]).dropna()
        yearly = ex.groupby(ex.index.year).apply(lambda s: (1 + s).prod() - 1)
        summary[m] = {"net_total": float(eq.iloc[-1] / eq.iloc[0] - 1),
                      "cagr": float((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1),
                      "maxdd": float((eq / eq.cummax() - 1).min()),
                      "excess_nw_t": None if m == "M0" else nw_t(ex),
                      "years_positive": int((yearly > 0).sum()), "years": len(yearly)}
    pd.DataFrame({m: r.equity for m, r in runs.items()}).to_csv(out / "equity.csv")
    p = {m: 1 - norm.cdf(summary[m]["excess_nw_t"]) for m in cands}
    order = sorted(p, key=p.get)
    holm = {m: min(1.0, max(p[order[k]] * (len(cands) - k) for k in range(order.index(m) + 1)))
            for m in order}
    s1, s0 = summary[primary], summary["M0"]
    need_years = int(np.ceil(0.625 * s1["years"]))          # R2's 5 of 8
    crit = {"a_net_above_M0": s1["net_total"] > s0["net_total"],
            "b_nw_t_ge_2": s1["excess_nw_t"] >= 2.0,
            f"c_years_ge_{need_years}": s1["years_positive"] >= need_years,
            "d_maxdd_within_5pp": s1["maxdd"] >= s0["maxdd"] - 0.05}
    summary.update({"holm_p": holm, "criteria": crit,
                    "verdict": "PASS" if all(crit.values()) else "FAIL"})
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("oos", "criteria", "verdict", "holm_p")}, indent=1))
    for m in sig:
        v = summary[m]
        print(f"{m:>14}: IC {ic[m]:+.3f} (t {ic_t[m]:+.2f}) net {v['net_total']:+.1%} "
              f"cagr {v['cagr']:+.1%} dd {v['maxdd']:.1%} t {v['excess_nw_t']} "
              f"yrs+ {v['years_positive']}/{v['years']}")


if __name__ == "__main__":
    main(sys.argv[1:])

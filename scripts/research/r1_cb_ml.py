"""R1 (docs/research/ai_discovery_ledger.md): CB cross-sectional ML against frozen double-low.

Run exactly as registered. Writes results/research/r1/ (equity curves, monthly returns,
predictions, summary.json) under the research worktree only.

    python scripts/research/r1_cb_ml.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker, LGBMRegressor
from sklearn.linear_model import Ridge

from hermes.cb import data as cb
from hermes.cb import signals as sig
from hermes.cb.backtest import double_low_backtest
from hermes.cb.paper import COST_PER_SIDE, FROZEN_FLOORS
from hermes.paths import REPO_ROOT, RESULTS_DIR

assert "hermes-research" in str(REPO_ROOT), REPO_ROOT          # never the production checkout
OUT = RESULTS_DIR / "research" / "r1"
WINDOW_START = "2018-01-01"
OOS_START = pd.Timestamp("2020-01-01")
STRESS = ("2022-08-01", "2024-12-31")
MIN_TRAIN_MONTHS = 24
SEED = 20261201
FEATURES = ["price", "premium", "double_low", "bond_prem", "price_floor", "conv_value",
            "cv_mom5", "cv_mom20", "cv_mom60", "mom5", "mom20", "mom60", "vol20", "cv_vol20",
            "log_turn20", "turn_ratio", "dprem20", "log_age", "log_size"]


def build_panels():
    bars, prem = cb.load_bars(), cb.load_premium()
    codes = sorted(set(bars["code"]) & set(prem["code"]))
    bars, prem = bars[bars["code"].isin(codes)], prem[prem["code"].isin(codes)]
    p = sig.panels(bars, prem)
    close = p["close"]
    wide = lambda col: prem.pivot(index="date", columns="code", values=col).reindex(close.index)
    return close, p, wide("bond_premium"), wide("bond_floor"), wide("conv_value")


def features(close, p, bond_prem, bond_floor, conv_value, universe) -> dict[str, pd.DataFrame]:
    path = close.ffill(limit=5)
    cvf = conv_value.ffill(limit=5)
    ret = path.pct_change(fill_method=None)
    cv_ret = cvf.pct_change(fill_method=None)
    turn = sig.turnover_metric(close, p["volume"])
    turn5 = (close * p["volume"]).rolling(5, min_periods=3).median()
    listing = pd.to_datetime(universe.set_index("code")["listing_date"]).reindex(close.columns)
    age_days = pd.DataFrame(np.subtract.outer(close.index.values, listing.values).astype(
        "timedelta64[D]").astype(float), index=close.index, columns=close.columns)
    size = pd.to_numeric(universe.set_index("code")["issue_size"], errors="coerce").reindex(
        close.columns)
    f = {
        "price": p["em_close"], "premium": p["em_premium"],
        "double_low": p["em_close"] + p["em_premium"], "bond_prem": bond_prem,
        "price_floor": p["em_close"] / bond_floor, "conv_value": conv_value,
        "cv_mom5": cvf.pct_change(5, fill_method=None),
        "cv_mom20": cvf.pct_change(20, fill_method=None),
        "cv_mom60": cvf.pct_change(60, fill_method=None),
        "mom5": path.pct_change(5, fill_method=None), "mom20": path.pct_change(20, fill_method=None),
        "mom60": path.pct_change(60, fill_method=None),
        "vol20": ret.rolling(20, min_periods=10).std(),
        "cv_vol20": cv_ret.rolling(20, min_periods=10).std(),
        "log_turn20": np.log(turn.where(turn > 0)), "turn_ratio": turn5 / turn,
        "dprem20": p["em_premium"] - p["em_premium"].shift(20),
        "log_age": np.log1p(age_days.clip(lower=0)),
        "log_size": pd.DataFrame(np.log(np.tile(size.to_numpy(dtype=float), (len(close), 1))),
                                 index=close.index, columns=close.columns),
    }
    return f


def labels(close: pd.DataFrame, signals: pd.DatetimeIndex) -> pd.DataFrame:
    """Next-period holding return: execution close after signal t -> execution close after the
    next signal; a bond that dies in between is valued at its last close (terminal convention)."""
    dates = close.index
    path = close.ffill()
    rows = {}
    for a, b in zip(signals[:-1], signals[1:]):
        pa, pb = dates.get_loc(a) + 1, dates.get_loc(b) + 1
        if pb >= len(dates):
            continue
        entry = close.iloc[pa]                                  # must trade on entry
        rows[a] = (path.iloc[pb] / entry - 1.0).where(entry.notna())
    return pd.DataFrame(rows).T


def long_table(f, eligible, lab, signals):
    blocks = []
    for t in signals:
        el = eligible.loc[t]
        codes = el[el].index
        if len(codes) == 0:
            continue
        x = pd.DataFrame({k: v.loc[t, codes] for k, v in f.items()})
        x["label"] = lab.loc[t, codes] if t in lab.index else np.nan
        x["date"], x["code"] = t, codes
        blocks.append(x)
    d = pd.concat(blocks, ignore_index=True)
    d[FEATURES] = d.groupby("date")[FEATURES].rank(pct=True) - 0.5     # within-month ranks
    d[FEATURES] = d[FEATURES].fillna(0.0)
    d["y"] = d.groupby("date")["label"].rank(pct=True) - 0.5
    return d


def walk_forward(d: pd.DataFrame, signals: pd.DatetimeIndex) -> pd.DataFrame:
    months = list(signals)
    preds = []
    for i, t in enumerate(months):
        if t < OOS_START:
            continue
        train_months = months[:max(0, i - 1)]                   # purge: t-1's label ends after t
        tr = d[d["date"].isin(train_months) & d["y"].notna()]
        te = d[d["date"] == t]
        if tr["date"].nunique() < MIN_TRAIN_MONTHS or te.empty:
            continue
        X, y = tr[FEATURES].to_numpy(), tr["y"].to_numpy()
        out = te[["date", "code"]].copy()
        out["M1"] = Ridge(alpha=10.0).fit(X, y).predict(te[FEATURES].to_numpy())
        reg = LGBMRegressor(n_estimators=300, num_leaves=15, learning_rate=0.03,
                            min_child_samples=100, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
                            n_jobs=4, verbosity=-1)
        out["M2"] = reg.fit(X, y).predict(te[FEATURES].to_numpy())
        trs = tr.sort_values("date")
        rel = (trs.groupby("date")["y"].rank(pct=True) * 5).clip(upper=4.999).astype(int)
        rank = LGBMRanker(n_estimators=300, num_leaves=15, learning_rate=0.03,
                          min_child_samples=100, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=SEED, n_jobs=4, verbosity=-1)
        rank.fit(trs[FEATURES].to_numpy(), rel.to_numpy(),
                 group=trs.groupby("date", sort=True).size().to_numpy())
        out["M3"] = rank.predict(te[FEATURES].to_numpy())
        r = out[["M1", "M2", "M3"]].rank(pct=True)
        out["M4"] = r.mean(axis=1)
        preds.append(out)
        print(f"  {t.date()} train {tr['date'].nunique():>3} months {len(tr):>6} rows, "
              f"test {len(te)}", flush=True)
    return pd.concat(preds, ignore_index=True)


def monthly(eq: pd.Series) -> pd.Series:
    return eq.resample("ME").last().pct_change().dropna()


def nw_t(x: pd.Series, lags: int = 3) -> float:
    x = x.dropna().to_numpy()
    n, m = len(x), x.mean()
    e = x - m
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(m / np.sqrt(s / n))


def net(eq, a, b):
    part = eq.loc[a:b]
    return float(part.iloc[-1] / part.iloc[0] - 1.0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    close, p, bond_prem, bond_floor, conv_value = build_panels()
    calendar = close.index
    signals = sig.month_end_signals(calendar, WINDOW_START)
    signals = signals[signals.map(lambda s: calendar.get_loc(s) + 1 < len(calendar))]
    base, score_all = sig.base_and_score(close, p["em_close"], p["em_premium"])
    eligible = sig.apply_floor(base, sig.turnover_metric(close, p["volume"]), FROZEN_FLOORS)
    f = features(close, p, bond_prem, bond_floor, conv_value, cb.load_universe())
    lab = labels(close, signals)
    d = long_table(f, eligible, lab, signals)
    print(f"long table: {len(d)} bond-months, {d['date'].nunique()} signals "
          f"{signals[0].date()}..{signals[-1].date()}, labelled {d['y'].notna().sum()}")
    pr = walk_forward(d, signals)
    pr.to_parquet(OUT / "predictions.parquet", index=False)

    oos = sorted(pr["date"].unique())
    score_dl = score_all.where(eligible).loc[oos]
    ic = {}
    for m in ["M1", "M2", "M3", "M4"]:
        lab_m = d.set_index(["date", "code"])["label"]
        j = pr.set_index(["date", "code"])[m].to_frame().join(lab_m).dropna()
        ic[m] = float(j.groupby(level=0).apply(lambda g: g[m].corr(g["label"], method="spearman")).mean())
    j0 = d[d["date"].isin(oos)].dropna(subset=["label"])
    ic["M0"] = float(j0.groupby("date").apply(lambda g: (-g["double_low"]).corr(g["label"], method="spearman")).mean())

    curves, summary = {}, {"ic_mean": ic}
    for n in (20, 10):
        runs = {"M0": double_low_backtest(close, score_dl, n, COST_PER_SIDE)}
        for m in ["M1", "M2", "M3", "M4"]:
            s = pr.pivot(index="date", columns="code", values=m).reindex(columns=close.columns)
            runs[m] = double_low_backtest(close, -s, n, COST_PER_SIDE)
        if n == 20:
            runs["EW"] = double_low_backtest(close, score_dl, None, 0.0)
        base_m = monthly(runs["M0"].equity)
        for name, r in runs.items():
            mr = monthly(r.equity)
            ex = (mr - base_m).dropna()
            yearly = ex.groupby(ex.index.year).apply(lambda s: (1 + s).prod() - 1)
            summary[f"top{n}_{name}"] = {
                "net_total": r.total_return, "cagr": r.cagr, "maxdd": r.max_drawdown,
                "stress_net": net(r.equity, *STRESS),
                "turnover": float(r.rebalances["oneway_turnover"].mean()),
                "excess_nw_t": nw_t(ex) if name not in ("M0",) else None,
                "excess_mean_m": float(ex.mean()),
                "years_positive_excess": int((yearly > 0).sum()), "years": len(yearly),
                "yearly_excess": {int(k): float(v) for k, v in yearly.items()},
            }
            curves[f"top{n}_{name}"] = r.equity
    pd.DataFrame(curves).to_csv(OUT / "equity.csv")

    # registered verdict (primary M4, top-20) and Holm over M1-M4 on the t-stat
    from scipy.stats import norm
    pvals = {m: 1 - norm.cdf(summary[f"top20_{m}"]["excess_nw_t"]) for m in ["M1", "M2", "M3", "M4"]}
    order = sorted(pvals, key=pvals.get)
    holm = {m: min(1.0, max(pvals[order[k]] * (4 - k) for k in range(order.index(m) + 1)))
            for m in order}
    s4, s0 = summary["top20_M4"], summary["top20_M0"]
    crit = {
        "a_net_above_M0": s4["net_total"] > s0["net_total"],
        "b_nw_t_ge_2": s4["excess_nw_t"] >= 2.0,
        "c_years_ge_4_of_7": s4["years_positive_excess"] >= 4,
        "d_stress_not_below_M0": s4["stress_net"] >= s0["stress_net"],
        "e_maxdd_within_5pp": s4["maxdd"] >= s0["maxdd"] - 0.05,
    }
    summary.update({"one_sided_p": pvals, "holm_p": holm, "criteria": crit,
                    "verdict": "PASS" if all(crit.values()) else "FAIL",
                    "oos": [str(pd.Timestamp(oos[0]).date()), str(pd.Timestamp(oos[-1]).date())]})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("ic_mean", "criteria", "verdict", "holm_p", "oos")},
                     indent=1, default=str))
    for k, v in summary.items():
        if k.startswith("top"):
            print(f"{k:>10} net {v['net_total']:+.1%} cagr {v['cagr']:+.1%} dd {v['maxdd']:.1%} "
                  f"stress {v['stress_net']:+.1%} to {v['turnover']:.0%} "
                  f"t {v['excess_nw_t'] if v['excess_nw_t'] is None else round(v['excess_nw_t'], 2)} "
                  f"yrs+ {v['years_positive_excess']}/{v['years']}")


if __name__ == "__main__":
    sys.exit(main())

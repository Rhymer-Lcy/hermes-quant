"""R13 (docs/research/ai_discovery_ledger.md): confirmation on a universe no earlier study touched.

W1000 is a point-in-time CSI1000-like universe built from every A-share: at each month-end, names
with a bar that day, not ST, listed at least 365 days, NOT in HS300 or CSI500 that day, ranked by
250-day mean free-float cap; the top 1000 are kept.

R13a: the R11 direction (overnight gains predict higher, intraday gains lower returns), registered
      before this universe was opened. Fama-MacBeth with controls, rank IC, a never-union subset,
      and a long-only book.
R13b: the R2 model (trained on HS300/CSI500 members only, exactly as R2) used as an avoid filter
      on W1000 -- a third-universe test of R7.
R13c: the same model with ON20/ID20 added to its features.

    python scripts/research/r13_overnight_wide.py [n_jobs]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import norm
from sklearn.linear_model import Ridge

from hermes.paths import DATA_DIR, PARQUET_DIR, REPO_ROOT, RESULTS_DIR
from hermes.research.backtest.limits import limit_flags
from hermes.research.factors import library as fl
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
from r7_avoid_overlay import nw_t  # noqa: E402
import r12_avoid_implementation as r12  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r13"
WIDE = DATA_DIR / "wide"
FIELDS = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn", "peTTM",
          "pbMRQ", "psTTM", "pcfNcfTTM", "isST"]
CONTROLS = ["r20", "log_cap", "vol20", "turn20", "ep", "bp", "amihud20", "maxret20", "mom12_1"]
OOS_START, OOS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2026-10-31")
W_START = pd.Timestamp("2018-09-01")      # wide-lake valuation/turnover history starts 2018-01
NJOBS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
SEED = 20261201
BIG = 100_000_000


def load_all() -> dict[str, pd.DataFrame]:
    cols: dict[str, dict[str, pd.Series]] = {f: {} for f in FIELDS}
    files = sorted((PARQUET_DIR / "daily").glob("*.parquet")) + sorted((WIDE / "daily").glob("*.parquet"))
    for p in files:
        df = pd.read_parquet(p)
        if df.empty or "close" not in df:
            continue
        code = str(df["code"].iloc[0])
        df = df.drop_duplicates("date").set_index("date")
        for f in FIELDS:
            if f not in df:
                cols[f][code] = pd.Series(np.nan, index=df.index)
            elif f == "isST":
                cols[f][code] = df[f].astype(str).isin(["1", "True"]).astype(float).where(df[f].notna())
            else:
                cols[f][code] = df[f].astype(float)
    out = {f: pd.DataFrame(v).sort_index() for f, v in cols.items()}
    idx = out["close"].index
    return {k: v.reindex(idx) for k, v in out.items()}


def build_w1000(f, signals, hs, zz):
    basic = pd.read_parquet(WIDE / "stock_basic.parquet")
    ipo = pd.to_datetime(basic.set_index("code")["ipoDate"], errors="coerce")
    close = f["close"]
    nbars = close.notna().cumsum()
    # No historical ST flag in the wide lake: a main-board name whose daily moves stayed within
    # 5.2% for 60 sessions while touching ~5% at least twice is treated as ST-like.
    mv = (close / f["preclose"] - 1).abs()
    main = [c for c in close.columns if not c.split(".")[1].startswith(("300", "301", "688", "689"))]
    st_proxy = ((mv.rolling(60, min_periods=40).max() <= 0.052) &
                ((mv >= 0.048).rolling(60, min_periods=40).sum() >= 2) & f["isST"].isna())
    st_proxy.loc[:, ~close.columns.isin(main)] = False
    fcap = fl.float_cap(f["amount"], f["turn"]).rolling(250, min_periods=120).mean()
    union_codes = {p.stem.replace("_", ".") for p in (PARQUET_DIR / "daily").glob("*.parquet")}
    uni = {}
    for t in signals:
        ok = close.loc[t].notna() & (f["isST"].loc[t] != 1) & ~st_proxy.loc[t].fillna(False).astype(bool)
        listed = pd.Series({c: (ipo.get(c, pd.NaT) <= t - pd.Timedelta(days=365)) if pd.notna(ipo.get(c, pd.NaT))
                            else nbars.at[t, c] >= 240 for c in close.columns})
        idx_mem = hs(t) | zz(t)
        cand = fcap.loc[t][ok & listed & ~close.columns.isin(list(idx_mem))].dropna()
        uni[t] = list(cand.sort_values(ascending=False).index[:1000])
    return uni, union_codes, st_proxy


def ranks(x: pd.Series) -> pd.Series:
    return x.rank(pct=True) - 0.5


def fm(table: pd.DataFrame, xcols, ycol="yw") -> pd.DataFrame:
    rows = {}
    for t, g in table.groupby("date"):
        g = g.dropna(subset=[ycol])
        if len(g) < 100:
            continue
        X = np.column_stack([np.ones(len(g)), g[xcols].to_numpy()])
        rows[t] = np.linalg.lstsq(X, g[ycol].to_numpy(), rcond=None)[0][1:]
    return pd.DataFrame(rows, index=xcols).T


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hs, zz, _ = ep.membership()
    f = load_all()
    close = f["close"]
    allsig = ep.month_ends(close.index, "2016-01-01")
    allsig = allsig[allsig.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    allsig = allsig[allsig <= OOS_END]
    lab = ep.labels(close, allsig)
    signals = allsig[allsig >= W_START]
    panels = ep.feature_panels(f, ep.member_mask(close.index, close.columns, hs))
    on = f["open"] / close.shift(1) - 1
    idr = close / f["open"] - 1
    panels["on20"] = on.rolling(20, min_periods=15).sum()
    panels["id20"] = idr.rolling(20, min_periods=15).sum()
    w, union_codes, st_proxy = build_w1000(f, signals, hs, zz)
    print("W1000 built", {str(t.date()): len(v) for t, v in list(w.items())[::24]}, flush=True)

    blocks = []
    for t in signals:
        u = w[t]
        x = pd.DataFrame({k: v.loc[t].reindex(u) for k, v in panels.items()})
        y = lab.loc[t].reindex(u) if t in lab.index else pd.Series(np.nan, index=u)
        lo, hi = y.quantile([0.01, 0.99])
        x["label"], x["yw"] = y, y.clip(lo, hi)
        x["date"], x["code"] = t, u
        blocks.append(x)
    W = pd.concat(blocks, ignore_index=True)
    feats = [c for c in W.columns if c not in ("label", "yw", "date", "code")]
    W[feats] = W.groupby("date")[feats].rank(pct=True) - 0.5
    W[feats] = W[feats].fillna(0.0)
    W["never_union"] = ~W["code"].isin(union_codes)
    W["y"] = W.groupby("date")["label"].rank(pct=True) - 0.5
    out = {"w1000_months": int(W["date"].nunique()), "w1000_rows": len(W),
           "w1000_size_min": int(W.groupby("date").size().min()),
           "st_proxy_excluded_mean": float(np.mean([st_proxy.loc[t].sum() for t in signals])),
           "never_union_row_share": float(W["never_union"].mean()),
           "distinct_names": int(W["code"].nunique())}

    # R13a -- registered direction: ON20 positive given r20 and controls
    co = fm(W, ["on20"] + CONTROLS)
    ic = W.dropna(subset=["label"]).groupby("date").apply(lambda g: g["on20"].corr(g["label"], method="spearman"))
    sub = fm(W[W["never_union"]], ["on20"] + CONTROLS)
    both = fm(W, ["on20", "id20"] + [c for c in CONTROLS if c != "r20"])
    out["R13a"] = {"fm_on20_mean": float(co["on20"].mean()), "fm_on20_nw_t": nw_t(co["on20"]),
                   "ic_on20_mean": float(ic.mean()), "ic_on20_nw_t": nw_t(ic),
                   "never_union_fm_on20_nw_t": nw_t(sub["on20"]),
                   "fm_both_on20_nw_t": nw_t(both["on20"]), "fm_both_id20_nw_t": nw_t(both["id20"]),
                   "fm_all_controls_t": {c: nw_t(co[c]) for c in co.columns}}
    pre, post = co.index < pd.Timestamp("2021-01-01"), co.index >= pd.Timestamp("2021-01-01")
    out["R13a"]["fm_on20_t_2016_2020"] = nw_t(co["on20"][pre])
    out["R13a"]["fm_on20_t_2021_2026"] = nw_t(co["on20"][post])
    mret = close.pct_change(fill_method=None).where(ep.member_mask(close.index, close.columns, hs)).mean(axis=1)
    mvol = mret.rolling(20).std().reindex(co.index)
    hi = mvol > mvol.median()
    out["R13a"]["fm_on20_mean_high_mktvol"] = float(co["on20"][hi].mean())
    out["R13a"]["fm_on20_mean_low_mktvol"] = float(co["on20"][~hi].mean())
    dec = []
    for t, g in W.dropna(subset=["label"]).groupby("date"):
        q = pd.qcut(g["on20"].rank(method="first"), 10, labels=False)
        dec.append((g["label"] - g["label"].mean()).groupby(q).mean())
    out["R13a"]["deciles_on20_excess_pct"] = (pd.DataFrame(dec).mean() * 100).round(3).tolist()

    # predictions on W1000 from models trained on HS300/CSI500 members only (R2 recipe)
    lab_all = lab
    d = ep.long_table({k: v for k, v in panels.items()}, lab_all, allsig, hs, zz)
    months = list(allsig)
    pred = []
    for i, t in enumerate(months):
        if t < OOS_START:
            continue
        tr = d[d["date"].isin(months[:max(0, i - 1)]) & d["y"].notna()]
        te = W[W["date"] == t]
        o = te[["date", "code"]].copy()
        for tag, fs in (("M4", ep.FEATURES), ("M4x", ep.FEATURES + ["on20", "id20"])):
            m1 = Ridge(alpha=10.0).fit(tr[fs].to_numpy(), tr["y"].to_numpy()).predict(te[fs].to_numpy())
            m2 = LGBMRegressor(n_estimators=400, num_leaves=31, learning_rate=0.03, min_child_samples=200,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                               random_state=SEED, n_jobs=NJOBS, verbosity=-1)
            m2 = m2.fit(tr[fs].to_numpy(), tr["y"].to_numpy()).predict(te[fs].to_numpy())
            o[tag] = (pd.Series(m1).rank(pct=True).to_numpy() + pd.Series(m2).rank(pct=True).to_numpy()) / 2
        pred.append(o)
        print(f"  {t.date()} predicted {len(o)}", flush=True)
    pred = pd.concat(pred, ignore_index=True)
    pred.to_parquet(OUT / "w1000_predictions.parquet", index=False)
    Wp = W.merge(pred, on=["date", "code"])
    for tag in ("M4", "M4x"):
        icm = Wp.dropna(subset=["label"]).groupby("date").apply(lambda g: g[tag].corr(g["label"], method="spearman"))
        out[f"ic_{tag}"] = {"mean": float(icm.mean()), "nw_t": nw_t(icm)}

    # economic books on W1000 with the R12 simulator (fully invested, raw lots, costs, no-fill)
    D = r12.Data.__new__(r12.Data)
    D.close, D.dates = close, close.index
    k = (f["amount"] / f["volume"].where(f["volume"] > 0)) / ((f["open"] + f["high"] + f["low"] + close) / 4)
    D.raw = close * k.rolling(10, min_periods=1).median()
    D.val = close.ffill()
    D.last_valid = {c: close[c].last_valid_index() for c in close.columns}
    lf = limit_flags(close, f["preclose"])
    D.block_buy, D.block_sell = lf.eq(1), lf.eq(-1)
    oos = [t for t in signals if OOS_START <= t <= OOS_END]
    D.signals = oos
    by = {t: g.set_index("code") for t, g in Wp.groupby("date")}
    resid = {}
    for t in oos:
        g = W[W["date"] == t].set_index("code")
        b = np.polyfit(g["r20"], g["on20"], 1)
        resid[t] = g["on20"] - np.polyval(b, g["r20"])
    books = {
        "EW": {t: {c: 1 / len(w[t]) for c in w[t]} for t in oos},
        "M4_avoid": {}, "M4x_avoid": {}, "ON_top20": {},
    }
    for t in oos:
        g = by[t]
        for tag in ("M4", "M4x"):
            keep = g.index[g[tag].rank(pct=True) > 0.2]
            books[f"{tag}_avoid"][t] = {c: 1 / len(keep) for c in keep}
        top = resid[t].sort_values(ascending=False).index[:200]
        books["ON_top20"][t] = {c: 1 / len(top) for c in top}
    eqs = {k: r12.simulate(D, BIG, v) for k, v in books.items()}
    pd.DataFrame(eqs).to_parquet(OUT / "curves.parquet")
    out["books"] = {k: r12.stats(v) for k, v in eqs.items()}
    out["paired"] = {k: r12.paired(eqs[k], eqs["EW"]) for k in ("M4_avoid", "M4x_avoid", "ON_top20")}
    out["paired"]["M4x_vs_M4"] = r12.paired(eqs["M4x_avoid"], eqs["M4_avoid"])

    a = out["R13a"]
    out["R13a"]["primary"] = {"fm_on20_pos": a["fm_on20_mean"] > 0, "fm_on20_t_ge_2": a["fm_on20_nw_t"] >= 2.0}
    sec = {"ic_on20": a["ic_on20_nw_t"], "never_union": a["never_union_fm_on20_nw_t"],
           "ON_top20_book": out["paired"]["ON_top20"]["nw_t"]}
    p = {k2: 1 - norm.cdf(v) for k2, v in sec.items()}
    order = sorted(p, key=p.get)
    out["R13a"]["secondary_holm_p"] = {k2: min(1.0, max(p[order[j]] * (len(order) - j) for j in range(order.index(k2) + 1)))
                                       for k2 in order}
    out["R13a"]["verdict"] = "PASS" if all(out["R13a"]["primary"].values()) else "FAIL"
    pb = out["paired"]["M4_avoid"]
    out["R13b_verdict"] = "PASS" if (pb["excess_ann"] > 0 and pb["nw_t"] >= 2.0) else "FAIL"
    pc = out["paired"]["M4x_vs_M4"]
    out["R13c_verdict"] = "PASS" if (pc["excess_ann"] > 0 and pc["nw_t"] >= 2.0) else "FAIL"
    (OUT / "summary.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()

"""R21 (docs/research/ai_discovery_ledger.md): registered confirmation on W2000.

W2000 = ranks 1001-2000 of the ordering that defines W1000 (R13: non-HS300/CSI500, not ST or ST
proxy, >= 240 bars, 250-day mean free-float cap), month-ends 2018-09..2026-10; tests use the
2019-01..2026-10 months as R13b did. Every choice below was fixed on W1000 or on the discovery
universe (R20, R22, R23, R25) before any W2000 label, signal or book was computed.

Checks that stop the run before any test:
  - the lake expansion leaves W1000 unchanged (code sets equal to R13's stored predictions in
    every month), and W2000 is disjoint from W1000;
  - M4 rebuilt here for W1000 rows matches R13's stored M4 (Spearman >= 0.9999 every month).

Hypotheses (one-sided, NW t >= 2 for a pass; Holm over the seven reported alongside):
  H21a  M4 avoid book (equal weight minus predicted-worst 20%) over W2000 equal weight, 100M
  H21b  R16 formula: Fama-MacBeth coefficient > 0 with the 21 R2 features as controls
  H21c  ON20: Fama-MacBeth coefficient > 0 with R13a's nine controls
  H21d  R23 combined score: FM coefficient > 0 with the 21 features, the R16 score and ON20
  H21e  ensemble avoid (mean rank of M4, R16 score, ON20; drop the bottom 20%) over W2000 EW, 100M
  H21f  R25 model ({R25_MODEL}) avoid over W2000 EW, 100M
  H21g  R200_AV_sticky over R200_sticky at 1M (the capital-feasible construction, R22)
Descriptive: R25 avoid minus M4 avoid; sticky books at 300k/1M/3M against funded W2000 EW (100M)
and the CSI2000 / CSI1000 index proxies; correlation of W2000 and W1000 monthly avoid excess;
avoid excess in down and up months; characteristic decomposition as in R20.

    python scripts/research/r21_w2000_confirm.py
    python scripts/research/r21_w2000_confirm.py selftest   # the whole pipeline on W1000 instead:
        must reproduce R13b's book exactly; touches no W2000 label (run before the confirmation)
"""
from __future__ import annotations

import json
import sys

import joblib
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
import r12_avoid_implementation as r12  # noqa: E402
import r13_overnight_wide as r13  # noqa: E402
import r16_gp_alpha as r16  # noqa: E402
import r22_capital_construction as r22  # noqa: E402
import r23_gp_residual as r23  # noqa: E402
from r7_avoid_overlay import nw_t  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r21"
R25_MODEL = "reg"                 # fixed in the R21 registration (R25: simplest of the two best)
NJOBS = 16


def build_ranked(f, signals, hs, zz):
    """r13.build_w1000's ordering, kept to 2,000 names: returns (ranks 1-1000, ranks 1001-2000)."""
    close = f["close"]
    nbars = close.notna().cumsum()
    mv = (close / f["preclose"] - 1).abs()
    main_ = [c for c in close.columns if not c.split(".")[1].startswith(("300", "301", "688", "689"))]
    st_proxy = ((mv.rolling(60, min_periods=40).max() <= 0.052) &
                ((mv >= 0.048).rolling(60, min_periods=40).sum() >= 2) & f["isST"].isna())
    st_proxy.loc[:, ~close.columns.isin(main_)] = False
    fcap = fl.float_cap(f["amount"], f["turn"]).rolling(250, min_periods=120).mean()
    w1, w2 = {}, {}
    for t in signals:
        ok = close.loc[t].notna() & (f["isST"].loc[t] != 1) & ~st_proxy.loc[t].fillna(False).astype(bool)
        listed = nbars.loc[t] >= 240
        cand = fcap.loc[t][ok & listed & ~close.columns.isin(list(hs(t) | zz(t)))].dropna()
        order = list(cand.sort_values(ascending=False).index)
        w1[t], w2[t] = order[:1000], order[1000:2000]
    return w1, w2, st_proxy


def one_sided_p(t: float) -> float:
    return float(1 - norm.cdf(t))


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, ps[k] * (len(keys) - i)))
        out[k] = run
    return out


def main(selftest: bool = False):
    out_dir = OUT.parent / "r21_selftest" if selftest else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    hs, zz, _ = ep.membership()
    f = r13.load_all()
    close = f["close"]
    allsig = ep.month_ends(close.index, "2016-01-01")
    allsig = allsig[allsig.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    allsig = allsig[allsig <= r13.OOS_END]
    lab = ep.labels(close, allsig)
    signals = allsig[allsig >= r13.W_START]
    w1, w2, st_proxy = build_ranked(f, signals, hs, zz)
    ref = r13.build_w1000(f, signals, hs, zz)[0]
    pred13 = pd.read_parquet(RESULTS_DIR / "research" / "r13" / "w1000_predictions.parquet")
    by13 = {t: g.set_index("code")["M4"] for t, g in pred13.groupby("date")}
    oos = [t for t in signals if r13.OOS_START <= t <= r13.OOS_END]
    bad = [t for t in signals if w1[t] != ref[t]] + [t for t in oos if t in by13 and set(by13[t].index) != set(w1[t])]
    if bad:
        raise SystemExit(f"W1000 changed after the lake expansion in {len(bad)} months, first {bad[0].date()}")
    if selftest:
        w2 = w1
    elif any(set(w1[t]) & set(w2[t]) for t in signals):
        raise SystemExit("W1000 and W2000 overlap")
    union_codes = {p.stem.replace("_", ".") for p in (PARQUET_DIR / "daily").glob("*.parquet")}
    res: dict = {"w2000_size_min": int(min(len(w2[t]) for t in signals)),
                 "w2000_distinct_names": int(len(set().union(*[set(w2[t]) for t in signals]))),
                 "w2000_rows_from_union_lake": float(np.mean([np.mean([c in union_codes for c in w2[t]]) for t in oos]))}

    # signals
    panels = ep.feature_panels(f, ep.member_mask(close.index, close.columns, hs))
    base = r23.base_panels(f)
    panels["on20"] = base["on"].rolling(20, min_periods=15).sum()
    panels["id20"] = base["id"].rolling(20, min_periods=15).sum()
    panels["gp1"] = r23.r16_score(f, base)
    fj = r23.OUT / "formulas.json"
    if not fj.exists() and not selftest:
        raise SystemExit("R23 has not finished: its frozen formulas are part of R21")
    g2 = json.loads(fj.read_text(encoding="utf-8"))["final"] if fj.exists() else []
    panels["gp2"] = None
    if g2:
        v = None
        for r in g2:
            x = r16.evaluate(r16.parse(r["formula"]), base, {}).rank(axis=1, pct=True) * np.sign(r["train_t"])
            v = x if v is None else v + x
        panels["gp2"] = v
    if panels["gp2"] is None:
        del panels["gp2"]

    # M4 on W1000 (reproduction) and W2000: R13's recipe, union-member training rows only
    d = ep.long_table({k: panels[k] for k in ep.FEATURES}, lab, allsig, hs, zz)
    months = list(allsig)

    def wtable(uni):
        rows = []
        for t in oos:
            u = uni[t]
            x = pd.DataFrame({k: panels[k].loc[t].reindex(u) for k in panels})
            x = (x.rank(pct=True) - 0.5).fillna(0.0)
            x["label"] = lab.loc[t].reindex(u).to_numpy() if t in lab.index else np.nan
            x["date"], x["code"] = t, u
            rows.append(x)
        return pd.concat(rows, ignore_index=True)
    T1, T2 = wtable(w1), wtable(w2)
    m4_1, m4_2, rep_corr = [], [], []
    for t in oos:
        i = months.index(t)
        tr = d[d["date"].isin(months[:max(0, i - 1)]) & d["y"].notna()]
        X, y = tr[ep.FEATURES].to_numpy(), tr["y"].to_numpy()
        ridge = Ridge(alpha=10.0).fit(X, y)
        lgb = LGBMRegressor(n_estimators=400, num_leaves=31, learning_rate=0.03, min_child_samples=200,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                            random_state=r13.SEED, n_jobs=NJOBS, verbosity=-1).fit(X, y)
        for T, sink in ((T1, m4_1), (T2, m4_2)):
            te = T[T["date"] == t]
            Xt = te[ep.FEATURES].to_numpy()
            s = (pd.Series(ridge.predict(Xt)).rank(pct=True).to_numpy() +
                 pd.Series(lgb.predict(Xt)).rank(pct=True).to_numpy()) / 2
            sink.append(pd.Series(s, index=te["code"].to_numpy(), name=t))
        rep_corr.append(m4_1[-1].corr(by13[t].reindex(m4_1[-1].index), method="spearman"))
        print(f"  {t.date()} M4 rebuilt, reproduction corr {rep_corr[-1]:.6f}", flush=True)
    res["m4_reproduction_min_spearman"] = float(min(rep_corr))
    if min(rep_corr) < 0.9999:
        raise SystemExit(f"M4 rebuild does not reproduce R13 (min Spearman {min(rep_corr)})")
    T2["m4"] = np.concatenate([s.reindex(T2.loc[T2["date"] == s.name, "code"]).to_numpy() for s in m4_2])

    # R25 model on W2000 (features ranked within W2000, as M4 is applied)
    sc = []
    for t in oos:
        mdl = joblib.load(RESULTS_DIR / "research" / "r25" / "models" / f"models_{t.year}.joblib")
        te = T2[T2["date"] == t]
        Xt = te[mdl["feats"]].to_numpy()
        if R25_MODEL == "cls":
            sc.append(-mdl["cls"].predict_proba(Xt)[:, 1])
        elif R25_MODEL == "mlp":
            import r25_ml_objectives as r25
            sc.append(r25.predict_mlp(mdl["mlp"], Xt))
        else:
            sc.append(mdl[R25_MODEL].predict(Xt))
    T2["r25"] = np.concatenate(sc)
    for c in ("m4", "gp1", "on20", "r25"):
        T2["r_" + c] = T2.groupby("date")[c].rank(pct=True)
    T2["ens"] = T2[["r_m4", "r_gp1", "r_on20"]].mean(axis=1)
    T2["r_ens"] = T2.groupby("date")["ens"].rank(pct=True)
    T2["yw"] = T2.groupby("date")["label"].transform(lambda s: s.clip(s.quantile(0.01), s.quantile(0.99)))
    T2.to_parquet(out_dir / "w2000_table.parquet", index=False)

    # Fama-MacBeth hypotheses
    co_b = r13.fm(T2, ["gp1"] + ep.FEATURES)
    co_c = r13.fm(T2, ["on20"] + r13.CONTROLS)
    res["H21b_gp1_fm"] = {"mean": float(co_b["gp1"].mean()), "nw_t": nw_t(co_b["gp1"])}
    res["H21c_on20_fm"] = {"mean": float(co_c["on20"].mean()), "nw_t": nw_t(co_c["on20"])}
    if "gp2" in T2:
        co_d = r13.fm(T2, ["gp2", "gp1", "on20"] + ep.FEATURES)
        res["H21d_gp2_fm"] = {"mean": float(co_d["gp2"].mean()), "nw_t": nw_t(co_d["gp2"]),
                              "formulas": [r["formula"] for r in g2]}
    else:
        res["H21d_gp2_fm"] = {"mean": None, "nw_t": None, "note": "R23 produced no formula: not testable"}

    # books (R12 simulator)
    D = r12.Data.__new__(r12.Data)
    D.close, D.dates = close, close.index
    k = (f["amount"] / f["volume"].where(f["volume"] > 0)) / ((f["open"] + f["high"] + f["low"] + close) / 4)
    D.raw = close * k.rolling(10, min_periods=1).median()
    D.val = close.ffill()
    D.last_valid = {c: close[c].last_valid_index() for c in close.columns}
    lf = limit_flags(close, f["preclose"])
    D.block_buy, D.block_sell = lf.eq(1), lf.eq(-1)
    D.signals = oos
    by = {t: g.set_index("code") for t, g in T2.groupby("date")}
    books: dict = {}
    prev: dict = {}
    for t in oos:
        u = w2[t]
        g = by[t]
        books.setdefault("EW", {})[t] = {c: 1 / len(u) for c in u}
        for nm, col in (("AV_m4", "r_m4"), ("AV_ens", "r_ens"), ("AV_r25", "r_r25")):
            kept = [c for c in u if g[col].get(c, 0.0) > 0.2]
            books.setdefault(nm, {})[t] = {c: 1 / len(kept) for c in kept}
        kept = [c for c in u if g["r_m4"].get(c, 0.0) > 0.2]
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
    big = 100_000_000
    eq = {nm: r12.simulate(D, big, books[nm]) for nm in ("EW", "AV_m4", "AV_ens", "AV_r25")}
    for cap in (300_000, 1_000_000, 3_000_000):
        for nm in ("R200_AV_sticky", "R200_sticky"):
            eq[f"{nm}@{cap}"] = r12.simulate(D, cap, books[nm])
    pd.DataFrame(eq).to_parquet(out_dir / "curves.parquet")
    res["H21a_m4_avoid"] = r12.paired(eq["AV_m4"], eq["EW"])
    if selftest:
        c13 = pd.read_parquet(RESULTS_DIR / "research" / "r13" / "curves.parquet")
        res["selftest_av_rel_gap_vs_r13b"] = float((eq["AV_m4"].reindex(c13.index) / c13["M4_avoid"] - 1).abs().max())
        res["selftest_ew_rel_gap_vs_r13"] = float((eq["EW"].reindex(c13.index) / c13["EW"] - 1).abs().max())
    res["H21e_ens_avoid"] = r12.paired(eq["AV_ens"], eq["EW"])
    res["H21f_r25_avoid"] = r12.paired(eq["AV_r25"], eq["EW"])
    res["H21g_sticky_1M"] = r12.paired(eq["R200_AV_sticky@1000000"], eq["R200_sticky@1000000"])
    tstats = {"H21a": res["H21a_m4_avoid"]["nw_t"], "H21b": res["H21b_gp1_fm"]["nw_t"],
              "H21c": res["H21c_on20_fm"]["nw_t"], "H21d": res["H21d_gp2_fm"]["nw_t"],
              "H21e": res["H21e_ens_avoid"]["nw_t"], "H21f": res["H21f_r25_avoid"]["nw_t"],
              "H21g": res["H21g_sticky_1M"]["nw_t"]}
    signs_ok = {"H21b": res["H21b_gp1_fm"]["mean"] > 0, "H21c": res["H21c_on20_fm"]["mean"] > 0,
                "H21d": (res["H21d_gp2_fm"]["mean"] or 0) > 0}
    ps = {h: one_sided_p(t) for h, t in tstats.items() if t is not None}
    hp = holm(ps)
    res["verdicts"] = {h: {"t": tstats[h], "p_one_sided": ps.get(h), "holm_p": hp.get(h),
                           "pass_t2": bool(tstats[h] is not None and tstats[h] >= 2.0 and signs_ok.get(h, True)),
                           "pass_holm_5pct": bool(hp.get(h, 1.0) <= 0.05 and signs_ok.get(h, True))}
                       for h in tstats}

    # descriptive
    res["desc"] = {"stats_100M": {k: r12.stats(eq[k]) for k in ("EW", "AV_m4", "AV_ens", "AV_r25")},
                   "r25_minus_m4": r12.paired(eq["AV_r25"], eq["AV_m4"]),
                   "sticky": {k: {**r12.stats(v), "vs_funded_EW_100M": r12.paired(v, eq["EW"])}
                              for k, v in eq.items() if "@" in k}}
    idx = pd.read_parquet(DATA_DIR / "wide" / "benchmarks_csindex.parquet")
    lo, hi = eq["EW"].index[0], eq["EW"].index[-1]
    for col in ("csi2000_price", "csi1000_tr"):
        s = idx[col].loc[lo:hi].dropna()
        res["desc"][f"{col}_cagr"] = float((s.iloc[-1] / s.iloc[0]) ** (365.25 / (s.index[-1] - s.index[0]).days) - 1)
    m2 = (r12.monthly(eq["AV_m4"]) - r12.monthly(eq["EW"])).dropna()
    c13 = pd.read_parquet(RESULTS_DIR / "research" / "r13" / "curves.parquet")
    m1 = (r12.monthly(c13["M4_avoid"]) - r12.monthly(c13["EW"])).dropna()
    res["desc"]["corr_w2000_w1000_m4_avoid_excess"] = float(m1.corr(m2))
    mk = r12.monthly(eq["EW"])
    res["desc"]["m4_avoid_down_months"] = {"ann_pct": float(m2[mk < 0].mean() * 1200), "nw_t": nw_t(m2[mk < 0])}
    res["desc"]["m4_avoid_up_months"] = {"ann_pct": float(m2[mk >= 0].mean() * 1200), "nw_t": nw_t(m2[mk >= 0])}
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(selftest=len(sys.argv) > 1 and sys.argv[1] == "selftest")

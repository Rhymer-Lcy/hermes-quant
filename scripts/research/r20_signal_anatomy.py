"""R20 (docs/research/ai_discovery_ledger.md): anatomy of the three W1000 signals. EXPLORATORY.

W1000 has already been used by R13 and R16, so nothing here is a test. The output chooses what
R21 registers for W2000 (ranks 1001-2000), which no analysis has opened. Signals, each oriented so
that high = expected to do better, ranked within W1000 each month-end 2019-01..2026-10:
  m4   the R2 model (ridge + LGBM, trained on HS300/CSI500 members only; R13's stored predictions)
  gp   the frozen R16 formula
  on   ON20, 20-day sum of overnight returns (R13a)
Analyses use the month labels (execution close after t to the execution close after the next
month-end, gross of costs) unless stated:
  corr        mean monthly Spearman between signals; overlap of their bottom quintiles
  fm          Fama-MacBeth of the label rank on the signals plus the 21 R2 features
  avoid       equal weight minus each signal's bottom 20%, and simple ensembles
  decompose   monthly avoid excess regressed on W1000 long-short characteristic returns
  industry    industry-neutral avoid; the avoid set's industry tilt (CSRC, current, not PIT)
  condition   excess by market state and by size tercile
  mechanism   avoid set's characteristics and subsequent distress (limit-down days, ST proxy,
              disappearance) against the kept names
  decay       excess of month t's avoid set over months t+1..t+3

    python scripts/research/r20_signal_anatomy.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from hermes.paths import PARQUET_DIR, REPO_ROOT, RESULTS_DIR
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r13_overnight_wide as r13  # noqa: E402
import r16_gp_alpha as r16  # noqa: E402
from r7_avoid_overlay import nw_t  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r20"
SIGS = ["m4", "gp", "on"]
CHARS = ["log_cap", "ep", "bp", "vol20", "r20", "mom12_1", "amihud20", "turn20", "maxret20", "beta60"]


def industry_map() -> pd.Series:
    d = pd.read_parquet(PARQUET_DIR / "industry_csrc.parquet")
    s = d.set_index("code")["csrc"].dropna().astype(str)
    s = s.where(~s.str.startswith("C"), s.str[:3])            # manufacturing by division
    return s.where(s.str.startswith("C"), s.str[:1])


def ols_nw(y: np.ndarray, X: np.ndarray, names: list[str], lags: int = 3) -> dict:
    X = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    n = len(y)
    xe = X * e[:, None]
    S = xe.T @ xe
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        g = xe[k:].T @ xe[:-k]
        S += w * (g + g.T)
    XtXi = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtXi @ S @ XtXi))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    out = {"alpha_ann": float(b[0] * 12), "alpha_t": float(b[0] / se[0]), "r2": float(r2)}
    out.update({nm: {"b": float(b[i + 1]), "t": float(b[i + 1] / se[i + 1])} for i, nm in enumerate(names)})
    return out


def summary(x: pd.Series) -> dict:
    x = x.dropna()
    return {"mean_pct_month": float(x.mean() * 100), "ann_pct": float(x.mean() * 1200), "nw_t": nw_t(x),
            "months": len(x), "share_pos": float((x > 0).mean())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hs, zz, _ = ep.membership()
    f = r13.load_all()
    close = f["close"]
    allsig = ep.month_ends(close.index, "2016-01-01")
    allsig = allsig[allsig.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    allsig = allsig[allsig <= r13.OOS_END]
    lab = ep.labels(close, allsig)
    signals = allsig[allsig >= r13.W_START]
    uni, _union, st_proxy = r13.build_w1000(f, signals, hs, zz)
    panels = ep.feature_panels(f, ep.member_mask(close.index, close.columns, hs))
    on = (f["open"] / close.shift(1) - 1).rolling(20, min_periods=15).sum()
    frozen = json.loads((r16.OUT / "formulas.json").read_text(encoding="utf-8"))["final"]
    gpv = [(r16.evaluate(r16.parse(r["formula"]), r16.base_panels(f), {}), np.sign(r["train_t"])) for r in frozen]
    pred = pd.read_parquet(RESULTS_DIR / "research" / "r13" / "w1000_predictions.parquet")
    m4 = {t: g.set_index("code")["M4"] for t, g in pred.groupby("date")}
    ind = industry_map()
    fcap_raw = np.exp(panels["log_cap"])
    ret = close.pct_change(fill_method=None)
    lim_dn = (close / f["preclose"] - 1) <= -0.095

    months = [t for t in signals if t in m4 and t in lab.index]
    nxt = {a: b for a, b in zip(allsig[:-1], allsig[1:])}
    rows = []
    for t in months:
        u = uni[t]
        x = pd.DataFrame(index=pd.Index(u, name="code"))
        x["m4"] = m4[t].reindex(u)
        x["gp"] = sum(sg * v.loc[t].reindex(u).rank(pct=True).fillna(0.5) for v, sg in gpv)
        x["on"] = on.loc[t].reindex(u)
        for c in ep.FEATURES:
            x["f_" + c] = panels[c].loc[t].reindex(u)
        x["label"] = lab.loc[t].reindex(u)
        for h in (1, 2, 3):                                  # later months' labels of the same names
            tt = t
            for _ in range(h):
                tt = nxt.get(tt)
            x[f"label_h{h + 1}"] = lab.loc[tt].reindex(u) if tt is not None and tt in lab.index else np.nan
        x["fcap"] = fcap_raw.loc[t].reindex(u)
        x["ind"] = ind.reindex(u).fillna("NA").to_numpy()
        i0 = close.index.get_loc(t)
        win = slice(i0 + 1, min(i0 + 22, len(close.index)))
        x["limdn_next"] = lim_dn.iloc[win].reindex(columns=u).sum().to_numpy()
        win12 = slice(i0 + 1, min(i0 + 253, len(close.index)))
        x["st12"] = st_proxy.iloc[win12].reindex(columns=u).any().to_numpy() | \
            (f["isST"].iloc[win12].reindex(columns=u) == 1).any().to_numpy()
        x["gone12"] = close.iloc[win12].reindex(columns=u).notna().iloc[-21:].sum().to_numpy() == 0 \
            if i0 + 253 <= len(close.index) else np.nan
        x["crash_next"] = x["label"] < -0.2
        x["date"] = t
        rows.append(x.reset_index())
    W = pd.concat(rows, ignore_index=True)
    for s in SIGS + ["f_" + c for c in ep.FEATURES]:
        W["r_" + s] = W.groupby("date")[s].rank(pct=True)
    W["y"] = W.groupby("date")["label"].rank(pct=True) - 0.5
    W["ens"] = W[["r_m4", "r_gp", "r_on"]].mean(axis=1)
    W["ens2"] = W[["r_m4", "r_gp"]].mean(axis=1)
    W["r_ens"] = W.groupby("date")["ens"].rank(pct=True)
    W["r_ens2"] = W.groupby("date")["ens2"].rank(pct=True)
    W["ew"] = W.groupby("date")["label"].transform("mean")
    res: dict = {"months": len(months), "rows": len(W), "first": str(months[0].date()), "last": str(months[-1].date())}

    # corr and overlap
    pairs = [("m4", "gp"), ("m4", "on"), ("gp", "on")]
    res["corr"] = {f"{a}-{b}": float(W.groupby("date").apply(lambda g: g[a].corr(g[b], method="spearman")).mean())
                   for a, b in pairs}
    res["bottom20_jaccard"] = {}
    for a, b in pairs:
        jac = W.groupby("date").apply(lambda g: ((g["r_" + a] <= 0.2) & (g["r_" + b] <= 0.2)).sum() /
                                      ((g["r_" + a] <= 0.2) | (g["r_" + b] <= 0.2)).sum())
        res["bottom20_jaccard"][f"{a}-{b}"] = float(jac.mean())

    # Fama-MacBeth: signals jointly, with the 21 features
    Z = W.copy()
    fc = ["r_f_" + c for c in ep.FEATURES]
    Z[["r_" + s for s in SIGS] + fc] = Z[["r_" + s for s in SIGS] + fc].fillna(0.5) - 0.5
    Z["yw"] = Z.groupby("date")["label"].transform(lambda s: s.clip(s.quantile(0.01), s.quantile(0.99)))
    for spec, cols in (("each_alone_with_21", None), ("joint", ["r_m4", "r_gp", "r_on"]),
                       ("joint_with_21", ["r_m4", "r_gp", "r_on"] + fc)):
        if cols is None:
            res["fm_" + spec] = {s: nw_t(r13.fm(Z, ["r_" + s] + fc)["r_" + s]) for s in SIGS}
        else:
            co = r13.fm(Z, cols)
            res["fm_" + spec] = {c: nw_t(co[c]) for c in cols[:3]}

    # avoid books (gross, label based): EW minus bottom 20% of a score
    def avoid_excess(col: str, frac: float = 0.2, data=W) -> pd.Series:
        return data.groupby("date").apply(lambda g: g.loc[g[col] > frac, "label"].mean() - g["label"].mean())
    av = {s: avoid_excess("r_" + s) for s in SIGS + ["ens", "ens2"]}
    av["any_two_of_three"] = W.groupby("date").apply(
        lambda g: g.loc[((g[["r_m4", "r_gp", "r_on"]] <= 0.2).sum(axis=1) < 2), "label"].mean() - g["label"].mean())
    av["union_m4_gp"] = W.groupby("date").apply(
        lambda g: g.loc[(g["r_m4"] > 0.2) & (g["r_gp"] > 0.2), "label"].mean() - g["label"].mean())
    for fr in (0.1, 0.3, 0.4):
        av[f"m4_bottom{int(fr * 100)}"] = avoid_excess("r_m4", fr)
        av[f"ens_bottom{int(fr * 100)}"] = avoid_excess("r_ens", fr)
    res["avoid_gross"] = {k: summary(v) for k, v in av.items()}
    res["avoid_gross_corr"] = {f"{a}-{b}": float(av[a].corr(av[b])) for a, b in pairs}

    # factor decomposition (W1000 long-short characteristic returns, top 30% minus bottom 30%)
    fac = pd.DataFrame({c: W.groupby("date").apply(
        lambda g: g.loc[g["r_f_" + c] > 0.7, "label"].mean() - g.loc[g["r_f_" + c] <= 0.3, "label"].mean())
        for c in CHARS})
    mkt = W.groupby("date")["label"].mean()
    top200_gp = W.groupby("date").apply(lambda g: g.nlargest(200, "gp")["label"].mean()) - mkt
    res["decompose"] = {}
    targets = {"m4_avoid": av["m4"], "gp_avoid": av["gp"], "on_avoid": av["on"], "ens_avoid": av["ens"],
               "gp_top200": top200_gp}
    for nm, y in targets.items():
        idx = y.dropna().index.intersection(fac.dropna().index)
        res["decompose"][nm] = {
            "raw": summary(y),
            "mkt_only": ols_nw(y[idx].to_numpy(), mkt[idx].to_numpy()[:, None], ["mkt"]),
            "mkt_and_chars": ols_nw(y[idx].to_numpy(), np.column_stack([mkt[idx], fac.loc[idx]]), ["mkt"] + CHARS)}
    res["char_factor_returns"] = {c: summary(fac[c]) for c in CHARS}

    # industry
    W["r_m4_ind"] = W.groupby(["date", "ind"])["m4"].rank(pct=True)
    small = W.groupby(["date", "ind"])["m4"].transform("size") < 10
    W.loc[small, "r_m4_ind"] = W.loc[small, "r_m4"]          # small industries: universe rank
    res["industry"] = {"m4_avoid_industry_neutral": summary(avoid_excess("r_m4_ind")),
                       "industries": int(W["ind"].nunique()),
                       "unknown_industry_share": float((W["ind"] == "NA").mean())}
    tilt = (W[W["r_m4"] <= 0.2].groupby("ind").size() / (W["r_m4"] <= 0.2).sum()
            - W.groupby("ind").size() / len(W)).sort_values()
    res["industry"]["avoid_share_minus_universe_share_pp"] = {
        "most_under": {k: round(v * 100, 2) for k, v in tilt.head(5).items()},
        "most_over": {k: round(v * 100, 2) for k, v in tilt.tail(5).items()}}

    # conditional
    dn = mkt < 0
    disp = W.groupby("date")["label"].std()
    res["condition"] = {}
    for s in ("m4", "gp", "on", "ens"):
        y = av[s]
        res["condition"][s] = {
            "down_months": summary(y[dn]), "up_months": summary(y[~dn]),
            "high_dispersion": summary(y[disp > disp.median()]), "low_dispersion": summary(y[disp <= disp.median()]),
            "2019_2021": summary(y[y.index < pd.Timestamp("2022-01-01")]),
            "2022_2026": summary(y[y.index >= pd.Timestamp("2022-01-01")])}
    W["size_t"] = W.groupby("date")["fcap"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    res["size_terciles"] = {}
    for k, nm in ((0, "small"), (1, "mid"), (2, "large")):
        sub = W[W["size_t"] == k].copy()
        sub["r_m4_s"] = sub.groupby("date")["m4"].rank(pct=True)
        sub["r_gp_s"] = sub.groupby("date")["gp"].rank(pct=True)
        res["size_terciles"][nm] = {"m4_avoid": summary(avoid_excess("r_m4_s", data=sub)),
                                    "gp_avoid": summary(avoid_excess("r_gp_s", data=sub)),
                                    "tercile_ew_minus_w1000_ew": summary(sub.groupby("date")["label"].mean() - mkt)}

    # mechanism: who is avoided, and what happens to them
    A, K = W[W["r_m4"] <= 0.2], W[W["r_m4"] > 0.2]
    res["mechanism"] = {
        "feature_rank_mean_avoid_vs_kept": {c: [round(float(A["r_f_" + c].mean()), 3), round(float(K["r_f_" + c].mean()), 3)]
                                            for c in ep.FEATURES},
        "limit_down_days_next_month": [float(A["limdn_next"].mean()), float(K["limdn_next"].mean())],
        "share_label_below_minus20pct": [float(A["crash_next"].mean()), float(K["crash_next"].mean())],
        "st_or_st_proxy_within_12m": [float(A["st12"].mean()), float(K["st12"].mean())],
        "no_bar_in_month_12": [float(A["gone12"].dropna().mean()), float(K["gone12"].dropna().mean())],
        "median_fcap_bn": [float(A["fcap"].median() / 1e9), float(K["fcap"].median() / 1e9)],
        "label_mean_pct": [float(A["label"].mean() * 100), float(K["label"].mean() * 100)],
        "label_median_pct": [float(A["label"].median() * 100), float(K["label"].median() * 100)],
        "label_p10_pct": [float(A["label"].quantile(0.1) * 100), float(K["label"].quantile(0.1) * 100)],
        "label_p90_pct": [float(A["label"].quantile(0.9) * 100), float(K["label"].quantile(0.9) * 100)]}
    res["mechanism"]["note"] = "pairs are [avoid set, kept names]; pooled over months"

    # decay: month t's avoid set, later months
    res["decay"] = {}
    for h in (2, 3, 4):
        colh = f"label_h{h}"
        y = W.groupby("date").apply(lambda g: g.loc[g["r_m4"] > 0.2, colh].mean() - g[colh].mean())
        res["decay"][f"m4_month_{h}"] = summary(y)
    turn_keep = []
    prev = None
    for t, g in W.groupby("date"):
        cur = set(g.loc[g["r_m4"] <= 0.2, "code"])
        if prev is not None:
            turn_keep.append(len(cur & prev) / max(1, len(cur)))
        prev = cur
    res["decay"]["avoid_set_persistence"] = float(np.mean(turn_keep))
    W.to_parquet(OUT / "w1000_signals.parquet", index=False)
    (OUT / "anatomy.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

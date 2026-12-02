"""R25 (docs/research/ai_discovery_ledger.md): alternative learning objectives for the avoid signal,
trained on small caps as well. EXPLORATORY on W1000; the chosen model is confirmed on W2000 by R21.

R2's model (M4) was trained only on HS300/CSI500 members and used for an exclusion it was never
trained for. R25 trains on the discovery universe (HS300 + CSI500 members + W1000; W2000 never
enters) with 24 features (the 21 R2 features, ON20, ID20 and the R16 score), refit every January
on all months whose label is known, and compares objectives:
  reg     LGBM regression on the within-month label rank (M4's LGBM half, more data)
  cls     LGBM binary classifier for the bottom label quintile; score = -probability
  rank    LGBM lambdarank on label quintiles, one group per month
  mlp     2x64 MLP on the label rank, 5 seeds averaged (GPU)
Evaluated on W1000 months 2019-01..2026-09 (out of time, not out of universe): rank IC, and the
gross label-based avoid excess (equal weight minus the bottom 20%), against M4's stored
predictions. Models are saved per refit year for R21.

    python scripts/research/r25_ml_objectives.py
"""
from __future__ import annotations

import json
import sys

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor

from hermes.paths import REPO_ROOT, RESULTS_DIR
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r13_overnight_wide as r13  # noqa: E402
import r23_gp_residual as r23  # noqa: E402
from r7_avoid_overlay import nw_t  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r25"
FEATS = ep.FEATURES + ["on20", "id20", "gp1"]
SEED = 20261215
LGB = dict(n_estimators=400, num_leaves=31, learning_rate=0.03, min_child_samples=200, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, n_jobs=16, verbosity=-1)


def table():
    """Discovery-universe rows (with a W1000 flag) carrying the 24 feature ranks and labels."""
    hs, zz, _ = ep.membership()
    f = r13.load_all()
    close = f["close"]
    allsig = ep.month_ends(close.index, "2016-01-01")
    allsig = allsig[allsig.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    allsig = allsig[allsig <= r13.OOS_END]
    lab = ep.labels(close, allsig)
    w1000, _u, _st = r13.build_w1000(f, allsig[allsig >= r13.W_START], hs, zz)
    panels = ep.feature_panels(f, ep.member_mask(close.index, close.columns, hs))
    base = r23.base_panels(f)
    panels["gp1"] = r23.r16_score(f, base)
    panels["on20"] = base["on"].rolling(20, min_periods=15).sum()
    panels["id20"] = base["id"].rolling(20, min_periods=15).sum()
    blocks = []
    for t in allsig:
        wl = set(w1000.get(t, []))
        u = sorted((hs(t) | zz(t) | wl) & set(close.columns))
        x = pd.DataFrame({k: panels[k].loc[t].reindex(u) for k in FEATS})
        x = (x.rank(pct=True) - 0.5).fillna(0.0)
        y = lab.loc[t].reindex(u) if t in lab.index else pd.Series(np.nan, index=u)
        x["label"] = y.to_numpy()
        x["y"] = y.rank(pct=True).to_numpy() - 0.5
        x["date"], x["code"] = t, u
        x["w1000"] = x["code"].isin(wl)
        blocks.append(x)
    return pd.concat(blocks, ignore_index=True)


def fit_mlp(X: np.ndarray, y: np.ndarray, seed: int):
    import torch
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    Xt, yt = torch.tensor(X, dtype=torch.float32, device=dev), torch.tensor(y, dtype=torch.float32, device=dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(20):                                      # epochs
        perm = torch.randperm(len(Xt), generator=g).to(dev)
        for i in range(0, len(Xt), 4096):
            b = perm[i:i + 4096]
            opt.zero_grad()
            loss = ((net(Xt[b]).squeeze(1) - yt[b]) ** 2).mean()
            loss.backward()
            opt.step()
    return net.cpu().eval()


def predict_mlp(nets, X: np.ndarray) -> np.ndarray:
    import torch
    with torch.no_grad():
        Xt = torch.tensor(X, dtype=torch.float32)
        return np.mean([n(Xt).squeeze(1).numpy() for n in nets], axis=0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    d = table()
    months = sorted(d["date"].unique())
    test = [t for t in months if r13.OOS_START <= t <= r13.OOS_END]
    preds = []
    for year in sorted({t.year for t in test}):
        ty = [t for t in test if t.year == year]
        i0 = months.index(ty[0])
        tr = d[d["date"].isin(months[:max(0, i0 - 1)]) & d["y"].notna()]   # labels known at the first test month
        X, y = tr[FEATS].to_numpy(), tr["y"].to_numpy()
        q = tr.groupby("date")["label"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
        m_reg = LGBMRegressor(**LGB).fit(X, y)
        m_cls = LGBMClassifier(**LGB).fit(X, (q == 0).astype(int))
        trs = tr.assign(q=q.to_numpy()).sort_values("date")
        m_rank = LGBMRanker(**LGB).fit(trs[FEATS].to_numpy(), trs["q"].astype(int).to_numpy(),
                                       group=trs.groupby("date").size().to_numpy())
        nets = [fit_mlp(X, y, SEED + s) for s in range(5)]
        joblib.dump({"reg": m_reg, "cls": m_cls, "rank": m_rank, "mlp": nets, "feats": FEATS,
                     "train_months": [str(t.date()) for t in months[:max(0, i0 - 1)]]},
                    OUT / "models" / f"models_{year}.joblib")
        te = d[d["date"].isin(ty) & d["w1000"]]
        Xt = te[FEATS].to_numpy()
        o = te[["date", "code", "label"]].copy()
        o["reg"] = m_reg.predict(Xt)
        o["cls"] = -m_cls.predict_proba(Xt)[:, 1]
        o["rank"] = m_rank.predict(Xt)
        o["mlp"] = predict_mlp(nets, Xt)
        preds.append(o)
        print(f"{year}: trained on {len(tr)} rows, predicted {len(o)}", flush=True)
    P = pd.concat(preds, ignore_index=True)
    m4 = pd.read_parquet(RESULTS_DIR / "research" / "r13" / "w1000_predictions.parquet")[["date", "code", "M4"]]
    P = P.merge(m4, on=["date", "code"], how="inner")
    P.to_parquet(OUT / "w1000_predictions.parquet", index=False)
    res = {"months": int(P["date"].nunique()), "rows": len(P), "models": {}}
    avs = {}
    for k in ("M4", "reg", "cls", "rank", "mlp"):
        P["r"] = P.groupby("date")[k].rank(pct=True)
        g = P.dropna(subset=["label"]).groupby("date")
        ic = g.apply(lambda x: x[k].corr(x["label"], method="spearman"))
        av = g.apply(lambda x: x.loc[x["r"] > 0.2, "label"].mean() - x["label"].mean())
        avs[k] = av
        b10 = g.apply(lambda x: x.loc[x["r"] <= 0.2, "label"].mean() - x["label"].mean())
        res["models"][k] = {"ic_mean": float(ic.mean()), "ic_nw_t": nw_t(ic),
                            "avoid_excess_ann_pct": float(av.mean() * 1200), "avoid_nw_t": nw_t(av),
                            "bottom20_excess_ann_pct": float(b10.mean() * 1200),
                            "avoid_2022_on_ann_pct": float(av[av.index >= pd.Timestamp("2022-01-01")].mean() * 1200),
                            "avoid_2022_on_nw_t": nw_t(av[av.index >= pd.Timestamp("2022-01-01")])}
        if k != "M4":
            res["models"][k]["corr_with_M4"] = float(P.groupby("date").apply(
                lambda x: x[k].corr(x["M4"], method="spearman")).mean())
            dd = (av - avs["M4"]).dropna()
            res["models"][k]["avoid_minus_M4_avoid"] = {"ann_pct": float(dd.mean() * 1200), "nw_t": nw_t(dd)}
    (OUT / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

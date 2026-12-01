"""R10 (docs/research/ai_discovery_ledger.md): fitted-Q-iteration exposure policy pooled across 32
index series, against buy-and-hold, 200-day trend and volatility targeting.

    python scripts/research/r10_offline_rl.py [n_jobs]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from hermes.data.sw_indices import SW1_CODES, load_sw_indices
from hermes.paths import REPO_ROOT, RESULTS_DIR

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r10"
ACTIONS = np.array([0.0, 0.5, 1.0])
COST = 0.0005
GAMMA, ITERS = 0.9, 8
FEATS = ["r1", "r5", "r20", "r60", "v20", "v60", "ma50", "ma200", "dd250"]
SEED = 20261201
NJOBS = int(sys.argv[1]) if len(sys.argv) > 1 else 8


def features(px: pd.Series) -> pd.DataFrame:
    r = px.pct_change(fill_method=None)
    return pd.DataFrame({
        "r1": r, "r5": px.pct_change(5, fill_method=None), "r20": px.pct_change(20, fill_method=None),
        "r60": px.pct_change(60, fill_method=None), "v20": r.rolling(20).std(), "v60": r.rolling(60).std(),
        "ma50": px / px.rolling(50).mean() - 1, "ma200": px / px.rolling(200).mean() - 1,
        "dd250": px / px.rolling(250).max() - 1, "next": r.shift(-1)}).dropna(subset=FEATS)


def build():
    raw = load_sw_indices()
    raw.index = pd.to_datetime(raw.index)
    frames = []
    for c in SW1_CODES + ["sh.000300"]:
        f = features(raw[c].dropna())
        f["asset"] = c
        frames.append(f)
    return pd.concat(frames)


def model():
    return LGBMRegressor(n_estimators=150, num_leaves=15, learning_rate=0.05, min_child_samples=500,
                         subsample=0.7, subsample_freq=1, random_state=SEED, n_jobs=NJOBS, verbosity=-1)


def fqi(tr: pd.DataFrame, gamma: float):
    """Q(s, prev, a) from transitions; the next state's prev exposure is the action taken."""
    tr = tr.dropna(subset=["next"])
    X0 = tr[FEATS].to_numpy()
    nxt = tr.groupby("asset")[FEATS].shift(-1)
    ok = nxt.notna().all(axis=1).to_numpy()
    Xn = nxt.to_numpy()
    rows, prevs, acts = [], [], []
    for p in ACTIONS:
        for a in ACTIONS:
            rows.append(X0)
            prevs.append(np.full(len(X0), p))
            acts.append(np.full(len(X0), a))
    X = np.column_stack([np.vstack(rows), np.concatenate(prevs), np.concatenate(acts)])
    prev, act = X[:, -2], X[:, -1]
    nextr = np.tile(tr["next"].to_numpy(), 9)
    reward = act * nextr - COST * np.abs(act - prev)
    okk = np.tile(ok, 9)
    q = None
    for _ in range(ITERS if gamma > 0 else 1):
        target = reward.copy()
        if q is not None and gamma > 0:
            # V(s') = max_a' Q(s', prev=a, a')
            Xn_t = np.tile(np.nan_to_num(Xn), (9, 1))
            vals = np.column_stack([q.predict(np.column_stack([Xn_t, act, np.full(len(act), a2)]))
                                    for a2 in ACTIONS])
            target = reward + gamma * np.where(okk, vals.max(axis=1), 0.0)
        q = model().fit(X, target)
    return q


def run_policy(q, f: pd.DataFrame) -> pd.Series:
    pos, out = 0.0, []
    X = f[FEATS].to_numpy()
    for i in range(len(f)):
        vals = q.predict(np.column_stack([np.tile(X[i], (3, 1)), np.full(3, pos), ACTIONS]))
        a = ACTIONS[int(np.argmax(vals))]
        out.append(a * f["next"].iat[i] - COST * abs(a - pos))
        pos = a
    return pd.Series(out, index=f.index)


def rule_returns(f: pd.DataFrame, expo: pd.Series) -> pd.Series:
    e = expo.reindex(f.index).fillna(0.0)
    return e * f["next"] - COST * e.diff().abs().fillna(e.abs())


def sharpe(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(244)) if x.std() > 0 else 0.0


def maxdd(x):
    eq = (1 + pd.Series(x).fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = build()
    res = {}
    for y in range(2010, 2027):
        cut = pd.Timestamp(f"{y}-01-01")
        tr = data[data.index < cut]
        q1, q2 = fqi(tr, GAMMA), fqi(tr, 0.0)
        te = data[(data.index >= cut) & (data.index < pd.Timestamp(f"{y + 1}-01-01"))]
        for asset, f in te.groupby("asset"):
            f = f.dropna(subset=["next"])
            if f.empty:
                continue
            ann_vol = f["v60"] * np.sqrt(244)
            rows = {"P1": run_policy(q1, f), "P2": run_policy(q2, f),
                    "BH": rule_returns(f, pd.Series(1.0, index=f.index)),
                    "R1": rule_returns(f, (f["ma200"] > 0).astype(float)),
                    "R2": rule_returns(f, (np.minimum(1.0, 0.15 / ann_vol) * 2).round() / 2)}
            res.setdefault(asset, []).append(pd.DataFrame(rows))
        print(f"year {y} done", flush=True)
    per = {a: pd.concat(v) for a, v in res.items()}
    pd.concat(per, names=["asset"]).to_parquet(OUT / "daily_returns.parquet")
    hs = per["sh.000300"]
    stats = {k: {"sharpe": sharpe(hs[k]), "maxdd": maxdd(hs[k]),
                 "cagr": float((1 + hs[k].fillna(0)).prod() ** (244 / len(hs)) - 1)} for k in hs}
    best = max(["R1", "R2"], key=lambda k: stats[k]["sharpe"])
    rng = np.random.default_rng(SEED)
    n, blk = len(hs), 21
    gaps = []
    for _ in range(2000):
        st = rng.integers(0, n - blk + 1, size=n // blk + 1)
        ix = np.concatenate([np.arange(s, s + blk) for s in st])[:n]
        b = hs.iloc[ix]
        gaps.append(sharpe(b["P1"]) - sharpe(b[best]))
    gaps = np.array(gaps)
    p = float((gaps <= 0).mean())
    ind = {a: sharpe(d["P1"]) - max(sharpe(d["R1"]), sharpe(d["R2"])) for a, d in per.items() if a != "sh.000300"}
    ind_bh = {a: sharpe(d["P1"]) - sharpe(d["BH"]) for a, d in per.items() if a != "sh.000300"}
    out = {"hs300": stats, "best_rule": best, "gap_point": stats["P1"]["sharpe"] - stats[best]["sharpe"],
           "boot_p_gap_le_0": p,
           "criteria": {"boot_p_lt_005": p < 0.05, "dd_shallower_than_bh": stats["P1"]["maxdd"] > stats["BH"]["maxdd"]},
           "industries_mean_gap_vs_best_rule": float(np.mean(list(ind.values()))),
           "industries_share_P1_beats_best_rule": float(np.mean([v > 0 for v in ind.values()])),
           "industries_mean_gap_vs_bh": float(np.mean(list(ind_bh.values()))),
           "mean_exposure_P1_hs300": None}
    out["verdict"] = "PASS" if all(out["criteria"].values()) else "FAIL"
    (OUT / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

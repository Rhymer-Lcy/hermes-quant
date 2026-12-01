"""R4 (docs/research/ai_discovery_ledger.md): Kronos zero-shot monthly scores for HS300 members.

    python scripts/research/r4_kronos.py run <model: small|base> <gpu> <shard> <nshards>
    python scripts/research/r4_kronos.py collect
Run from the repo root on 199; KRONOS_DIR points at the cloned Kronos repo + weights.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from hermes.data.lake import load_close_panel
from hermes.paths import RESULTS_DIR
from hermes.research.ml import eq_panel as ep

KRONOS_DIR = os.environ.get("KRONOS_DIR", "/home/ubuntu/lcy/hermes-research/kronos")
OUT = RESULTS_DIR / "research" / "r4"
FIRST, LAST = pd.Timestamp("2024-09-30"), pd.Timestamp("2026-10-30")
LOOKBACK, HORIZON, SAMPLES = 400, 22, 5


def run(model_name: str, gpu: int, shard: int, nshards: int):
    sys.path.insert(0, f"{KRONOS_DIR}/repo")
    from model import Kronos, KronosPredictor, KronosTokenizer
    OUT.mkdir(parents=True, exist_ok=True)
    hs_asof, _zz, _u = ep.membership()
    members = sorted(set().union(*[hs_asof(t) for t in pd.date_range(FIRST, LAST, freq="ME")]))
    fields = {f: load_close_panel(codes=members, field=f) for f in
              ["open", "high", "low", "close", "volume", "amount"]}
    idx = fields["close"].index
    signals = [t for t in ep.month_ends(idx, "2024-09-01") if FIRST <= t <= LAST]
    signals = signals[shard::nshards]
    tok = KronosTokenizer.from_pretrained(f"{KRONOS_DIR}/w/NeoQuasar/Kronos-Tokenizer-base")
    mdl = Kronos.from_pretrained(f"{KRONOS_DIR}/w/NeoQuasar/Kronos-{model_name}")
    pred = KronosPredictor(mdl, tok, device=f"cuda:{gpu}", max_context=512)
    rows = []
    for t in signals:
        p = idx.get_loc(t)
        win = idx[p - LOOKBACK + 1:p + 1]
        future = pd.Series(pd.bdate_range(t + pd.Timedelta(days=1), periods=HORIZON))
        dfs, xs, ys, codes = [], [], [], []
        for c in sorted(hs_asof(t)):
            if c not in fields["close"].columns:
                continue
            df = pd.DataFrame({k: v.loc[win, c].to_numpy() for k, v in fields.items()})
            if df["close"].isna().mean() > 0.05 or np.isnan(df["close"].iloc[-1]):
                continue
            df = df.ffill().bfill()
            dfs.append(df)
            xs.append(pd.Series(win))
            ys.append(future)
            codes.append(c)
        np.random.seed(20261201)
        import torch
        torch.manual_seed(20261201)
        chunk = int(os.environ.get("KRONOS_CHUNK", "400"))
        outs = []
        for k in range(0, len(dfs), chunk):
            outs += pred.predict_batch(dfs[k:k + chunk], xs[k:k + chunk], ys[k:k + chunk],
                                       pred_len=HORIZON, T=1.0, top_p=0.9,
                                       sample_count=SAMPLES, verbose=False)
        for c, o in zip(codes, outs):
            rows.append((t, c, float(o["close"].iloc[-1] / o["close"].iloc[0] - 1.0)))
        print(f"{model_name} {t.date()} {len(codes)} names", flush=True)
    pd.DataFrame(rows, columns=["date", "code", f"K_{model_name}"]).to_parquet(
        OUT / f"pred_{model_name}_{shard}.parquet", index=False)


def collect():
    out = None
    for name in ["small", "base"]:
        parts = sorted(OUT.glob(f"pred_{name}_*.parquet"))
        d = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        out = d if out is None else out.merge(d, on=["date", "code"], how="outer")
    out.rename(columns={"K_small": "K1", "K_base": "K2"}).to_parquet(OUT / "predictions.parquet", index=False)
    print(out.groupby("date").size().describe())


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    else:
        collect()

"""R3 (docs/research/ai_discovery_ledger.md): GRU sequence model on the R2 cross-section.

Stage 1 (`prep`): build the R2 long table plus 60-day sequences -> results/research/r3/data.npz.
Stage 2 (`train <year> <gpu>`): fit five seeds on months whose label realized before that
year's first OOS signal; write predictions for that year's OOS months.
Stage 3 (`collect`): merge the per-year predictions into predictions.parquet.

    python scripts/research/r3_gru.py prep
    python scripts/research/r3_gru.py train 2019 0      # one process per OOS year
    python scripts/research/r3_gru.py collect
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from hermes.data.lake import load_close_panel
from hermes.paths import RESULTS_DIR
from hermes.research.ml import eq_panel as ep

OUT = RESULTS_DIR / "research" / "r3"
SEQ = 60
DAILY = ["ret", "lturn", "range", "ma20", "lamt"]
OOS_START, OOS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2026-10-31")
SEEDS = [11, 22, 33, 44, 55]


def prep():
    OUT.mkdir(parents=True, exist_ok=True)
    hs_asof, zz_asof, union = ep.membership()
    f = ep.load_fields(union)
    close = f["close"]
    idx = close.index
    hi = load_close_panel(codes=union, field="high").reindex(idx)
    lo = load_close_panel(codes=union, field="low").reindex(idx)
    hs_mask = ep.member_mask(idx, close.columns, hs_asof)
    panels = ep.feature_panels(f, hs_mask)
    signals = ep.month_ends(idx, "2016-01-01")
    signals = signals[signals.map(lambda s: idx.get_loc(s) + 1 < len(idx))]
    lab = ep.labels(close, signals)
    d = ep.long_table(panels, lab, signals, hs_asof, zz_asof)
    daily = {
        "ret": close.pct_change(fill_method=None),
        "lturn": np.log(f["turn"].where(f["turn"] > 0)),
        "range": (hi - lo) / close,
        "ma20": close / close.rolling(20, min_periods=15).mean() - 1.0,
        "lamt": np.log(f["amount"].where(f["amount"] > 0)),
    }
    cube = np.stack([daily[k].to_numpy(dtype=np.float32) for k in DAILY], axis=-1)  # T x N x F
    col = {c: j for j, c in enumerate(close.columns)}
    seqs = np.zeros((len(d), SEQ, len(DAILY)), dtype=np.float32)
    for t, g in d.groupby("date"):
        p = idx.get_loc(t)
        cols = [col[c] for c in g["code"]]
        win = cube[p - SEQ + 1:p + 1][:, cols, :]                     # SEQ x n x F
        mu = np.nanmean(win, axis=1, keepdims=True)
        sd = np.nanstd(win, axis=1, keepdims=True) + 1e-6
        z = np.nan_to_num((win - mu) / sd, nan=0.0).clip(-5, 5)
        seqs[g.index.to_numpy()] = np.transpose(z, (1, 0, 2))
    np.savez_compressed(OUT / "data.npz", seqs=seqs, stat=d[ep.FEATURES].to_numpy(np.float32),
                        y=d["y"].to_numpy(np.float32))
    d[["date", "code", "in_hs300", "y", "label"]].to_parquet(OUT / "meta.parquet", index=False)
    print(f"prep: {len(d)} samples, seqs {seqs.shape}")


def train(year: int, gpu: int):
    import torch
    from torch import nn
    dev = torch.device(f"cuda:{gpu}")
    z = np.load(OUT / "data.npz")
    meta = pd.read_parquet(OUT / "meta.parquet")
    months = sorted(meta["date"].unique())
    oos = [m for m in months if pd.Timestamp(m).year == year and OOS_START <= m <= OOS_END]
    if not oos:
        return
    first = months.index(oos[0])
    train_months = months[:max(0, first - 1)]                         # one-month purge
    val_months = train_months[-12:]
    fit_months = train_months[:-12]
    lab_ok = meta["y"].notna().to_numpy()
    sel = lambda ms: np.flatnonzero(meta["date"].isin(ms).to_numpy() & lab_ok)
    i_fit, i_val = sel(fit_months), sel(val_months)
    i_te = np.flatnonzero(meta["date"].isin(oos).to_numpy())
    S, X, Y = (torch.from_numpy(z[k]) for k in ("seqs", "stat", "y"))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(S.shape[2], 64, num_layers=2, batch_first=True, dropout=0.1)
            self.head = nn.Sequential(nn.Linear(64 + X.shape[1], 64), nn.ReLU(), nn.Dropout(0.1),
                                      nn.Linear(64, 1))

        def forward(self, s, x):
            h, _ = self.gru(s)
            return self.head(torch.cat([h[:, -1], x], dim=1)).squeeze(1)

    def batches(ix, bs, shuffle, rng):
        ix = rng.permutation(ix) if shuffle else ix
        for k in range(0, len(ix), bs):
            b = ix[k:k + bs]
            yield S[b].to(dev), X[b].to(dev), Y[b].to(dev)

    preds = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Net().to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        best, best_state, bad = np.inf, None, 0
        for epoch in range(30):
            net.train()
            for s, x, y in batches(i_fit, 1024, True, rng):
                opt.zero_grad()
                loss = ((net(s, x) - y) ** 2).mean()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = np.mean([((net(s, x) - y) ** 2).mean().item()
                              for s, x, y in batches(i_val, 4096, False, rng)])
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 4:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            p = np.concatenate([net(S[i_te[k:k + 4096]].to(dev), X[i_te[k:k + 4096]].to(dev)).cpu().numpy()
                                for k in range(0, len(i_te), 4096)])
        preds.append(p)
        print(f"year {year} seed {seed}: epochs {epoch + 1} best val {best:.5f}", flush=True)
    out = meta.iloc[i_te][["date", "code", "in_hs300"]].copy()
    out["M6"] = np.mean(preds, axis=0)
    out.to_parquet(OUT / f"pred_{year}.parquet", index=False)


def collect():
    parts = sorted(OUT.glob("pred_*.parquet"))
    pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).to_parquet(
        OUT / "predictions.parquet", index=False)
    print(f"collected {len(parts)} years")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep()
    elif cmd == "train":
        train(int(sys.argv[2]), int(sys.argv[3]))
    else:
        collect()

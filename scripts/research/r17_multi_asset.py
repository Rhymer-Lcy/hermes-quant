"""R17 (docs/research/ai_discovery_ledger.md): multi-asset extensions of the R8 allocation, and an
ETF momentum rotation.

R17a: the deployed equity sleeve (E), the CB double-low sleeve (C), a gold ETF (518880) and a 5-year
      treasury ETF (511010), combined by 60-day inverse volatility, against the R8 50/50 E+C book.
      Primary run: CB -2%/yr with doubled CB costs (the R8 stress) AND gold's daily returns demeaned
      over the sample, so gold contributes diversification but not its 2018-2026 rally.
R17b: top-2 of six ETFs by 60-day return, monthly, with an absolute-momentum switch to the treasury
      ETF, against the equal weight of the six.

    python scripts/research/r17_multi_asset.py
"""
from __future__ import annotations

import json
import sys

import akshare as ak
import numpy as np
import pandas as pd

from hermes.cb.paper import COST_PER_SIDE
from hermes.paths import DATA_DIR, REPO_ROOT, RESULTS_DIR

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r8_allocation_robustness as r8  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r17"
ETF_DIR = DATA_DIR / "etf"
ETFS = {"hs300": "sh510300", "csi500": "sh510500", "chinext": "sz159915", "gold": "sh518880",
        "tbond5": "sh511010", "nasdaq": "sh513100"}
TRANSFER = 0.0015
SEED = 20261201


def etf_returns() -> pd.DataFrame:
    ETF_DIR.mkdir(parents=True, exist_ok=True)
    cols = {}
    for k, s in ETFS.items():
        p = ETF_DIR / f"{s}.parquet"
        if not p.exists():
            d = ak.stock_zh_a_hist_tx(symbol=s, start_date="20120101", end_date="20261130", adjust="qfq")
            d.to_parquet(p, index=False)
        d = pd.read_parquet(p)
        cols[k] = d.assign(date=pd.to_datetime(d["date"])).set_index("date")["close"]
    return pd.DataFrame(cols).sort_index()


def book(ret: pd.DataFrame, weight_fn, transfer=TRANSFER) -> pd.Series:
    """Daily path; weights decided at each month's last close from data through it, applied from
    the next day; moved value pays `transfer`."""
    per = ret.index.to_period("M")
    w = None
    hold = None
    vals, v = [], 1.0
    for i, t in enumerate(ret.index):
        if hold is not None:
            hold = hold * (1 + ret.iloc[i].fillna(0.0).to_numpy())
            v = hold.sum()
        vals.append(v)
        last_of_month = i + 1 < len(ret.index) and per[i] != per[i + 1]
        if last_of_month or hold is None:
            w = weight_fn(ret.iloc[: i + 1])
            if w is None:
                continue
            target = v * w
            moved = 0.0 if hold is None else np.abs(target - hold).sum() / 2
            v -= moved * transfer
            hold = v * w
    return pd.Series(vals, index=ret.index)


def inv_vol(cols):
    def f(hist: pd.DataFrame):
        h = hist[cols].tail(60)
        if len(h) < 40:
            return None
        iv = 1 / h.std().replace(0, np.nan)
        w = (iv / iv.sum()).reindex(hist.columns).fillna(0.0)
        return w.to_numpy()
    return f


def fixed(wdict):
    def f(hist):
        return pd.Series(wdict).reindex(hist.columns).fillna(0.0).to_numpy()
    return f


def rotation(hist: pd.DataFrame):
    h = hist.tail(60)
    if len(h) < 60 or h.isna().any().any():
        return None
    mom = (1 + h).prod() - 1
    top = mom.sort_values(ascending=False).index[:2]
    w = pd.Series(0.0, index=hist.columns)
    for c in top:
        w["tbond5" if mom[c] <= 0 else c] += 0.5
    return w.to_numpy()


def sharpe(r):
    r = pd.Series(r).dropna()
    return float(r.mean() / r.std() * np.sqrt(244))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    etf = etf_returns()
    er = etf.pct_change(fill_method=None)
    base, dbl = r8.curves(COST_PER_SIDE), r8.curves(2 * COST_PER_SIDE)
    res = {"etf_first_dates": {k: str(etf[k].first_valid_index().date()) for k in etf}}

    def sleeves(rr, haircut, demean_gold):
        s = pd.DataFrame({"E": rr["E"], "C": rr["C"] - haircut / 244}).join(er[["gold", "tbond5"]], how="left")
        s = s.fillna(0.0)
        if demean_gold:
            s["gold"] = s["gold"] - s["gold"].mean()
        return s

    runs = {}
    for name, rr, hc, dm in (("plain", base, 0.0, False), ("stress", dbl, 0.02, False),
                             ("stress_gold_demeaned", dbl, 0.02, True)):
        s = sleeves(rr, hc, dm)
        runs[name] = {"P0_5050": r8.stats(book(s, fixed({"E": 0.5, "C": 0.5}))),
                      "P1_invvol4": r8.stats(book(s, inv_vol(["E", "C", "gold", "tbond5"]))),
                      "P2_35_35_15_15": r8.stats(book(s, fixed({"E": 0.35, "C": 0.35, "gold": 0.15, "tbond5": 0.15}))),
                      "E": r8.stats((1 + s["E"]).cumprod())}
    res["R17a"] = runs
    p = runs["stress_gold_demeaned"]
    res["R17a_criteria"] = {"dd_5pp_shallower": p["P1_invvol4"]["maxdd"] >= p["P0_5050"]["maxdd"] + 0.05,
                            "calmar_higher": p["P1_invvol4"]["calmar"] > p["P0_5050"]["calmar"]}
    res["R17a_verdict"] = "PASS" if all(res["R17a_criteria"].values()) else "FAIL"

    # R17b rotation, from the first date all six ETFs trade + 60 days
    six = er.loc[etf.dropna().index[0]:"2026-11-30"].fillna(0.0)
    rot = book(six, rotation, transfer=0.001)
    ew = book(six, fixed({k: 1 / 6 for k in ETFS}), transfer=0.001)
    start = rot.index[60]
    rr_, re_ = rot.loc[start:].pct_change().dropna(), ew.loc[start:].pct_change().dropna()
    rng = np.random.default_rng(SEED)
    n, blk = len(rr_), 21
    gaps = []
    for _ in range(2000):
        st = rng.integers(0, n - blk + 1, size=n // blk + 1)
        ix = np.concatenate([np.arange(a, a + blk) for a in st])[:n]
        gaps.append(sharpe(rr_.iloc[ix]) - sharpe(re_.iloc[ix]))
    p_gap = float((np.array(gaps) <= 0).mean())
    res["R17b"] = {"from": str(start.date()), "rotation": r8.stats(rot.loc[start:]) | {"sharpe": sharpe(rr_)},
                   "equal_weight": r8.stats(ew.loc[start:]) | {"sharpe": sharpe(re_)},
                   "boot_p_gap_le_0": p_gap, "verdict": "PASS" if p_gap < 0.05 else "FAIL"}
    (OUT / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

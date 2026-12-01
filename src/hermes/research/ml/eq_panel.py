"""Point-in-time equity panel for cross-sectional learning (registered study R2).

Every feature at signal date t uses lake data at or before the close of t. Cross-sectional
ranks are taken within the TRAINING cross-section of t (HS300 or CSI500 members as of t), so no
name outside the then-current universe influences another name's value (IRON RULE 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...data.lake import load_close_panel
from ...data.membership import CSI500_MEMBERSHIP_PARQUET, MEMBERSHIP_PARQUET, membership_lookup
from ..factors import library as fl

FEATURES = ["ep", "bp", "sp", "cfp", "r5", "r20", "r60", "r120", "mom12_1", "vol20", "vol60",
            "vol120", "maxret20", "skew60", "turn20", "turnstd20", "turn_ratio", "amihud20",
            "log_cap", "dist_high", "beta60"]


def membership():
    hs = pd.read_parquet(MEMBERSHIP_PARQUET)
    zz = pd.read_parquet(CSI500_MEMBERSHIP_PARQUET)
    return membership_lookup(hs), membership_lookup(zz), sorted(set(hs["code"]) | set(zz["code"]))


def load_fields(codes: list[str]) -> dict[str, pd.DataFrame]:
    out = {f: load_close_panel(codes=codes, field=f) for f in
           ["close", "amount", "turn", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]}
    idx = out["close"].index
    return {k: v.reindex(idx) for k, v in out.items()}


def member_mask(index: pd.DatetimeIndex, columns, asof) -> pd.DataFrame:
    """Daily boolean panel: member as of each day's latest snapshot."""
    cols = pd.Index(columns)
    return pd.DataFrame({d: cols.isin(list(asof(d))) for d in index}, index=cols).T


def feature_panels(f: dict[str, pd.DataFrame], hs_mask: pd.DataFrame) -> dict[str, pd.DataFrame]:
    close = f["close"]
    ret = close.pct_change(fill_method=None)
    turn = f["turn"]
    mkt = ret.where(hs_mask).mean(axis=1)                       # EW HS300-member daily return
    cov = ret.rolling(60, min_periods=40).cov(mkt)
    beta = cov.div(mkt.rolling(60, min_periods=40).var(), axis=0)
    p = {
        "ep": fl.earnings_yield(f["peTTM"]), "bp": fl.book_yield(f["pbMRQ"]),
        "sp": (1.0 / f["psTTM"]).where(f["psTTM"] > 0),
        "cfp": (1.0 / f["pcfNcfTTM"]).where(f["pcfNcfTTM"] > 0),
        "r5": fl.trailing_return(close, 5), "r20": fl.trailing_return(close, 20),
        "r60": fl.trailing_return(close, 60), "r120": fl.trailing_return(close, 120),
        "mom12_1": fl.momentum(close, 250, 20),
        "vol20": ret.rolling(20, min_periods=15).std(), "vol60": ret.rolling(60, min_periods=40).std(),
        "vol120": ret.rolling(120, min_periods=80).std(),
        "maxret20": ret.rolling(20, min_periods=15).max(),
        "skew60": ret.rolling(60, min_periods=40).skew(),
        "turn20": turn.rolling(20, min_periods=15).mean(),
        "turnstd20": turn.rolling(20, min_periods=15).std(),
        "turn_ratio": turn.rolling(5, min_periods=3).mean() / turn.rolling(60, min_periods=40).mean(),
        "amihud20": (ret.abs() / f["amount"].where(f["amount"] > 0)).rolling(20, min_periods=15).mean(),
        "log_cap": np.log(fl.float_cap(f["amount"], turn)),
        "dist_high": close / close.rolling(250, min_periods=120).max(),
        "beta60": beta,
    }
    return p


def month_ends(index: pd.DatetimeIndex, start: str) -> pd.DatetimeIndex:
    ends = pd.Series(index, index=index).groupby(index.to_period("M")).max()
    return pd.DatetimeIndex(ends[ends >= start])


def labels(close: pd.DataFrame, signals: pd.DatetimeIndex) -> pd.DataFrame:
    """Return from the execution close after t to the execution close after the next signal.
    A name with no close on the entry day is unlabelled (it could not be bought); a name that
    stops trading in the holding period is valued at its last close (the engine's forced exit)."""
    dates = close.index
    path = close.ffill()
    rows = {}
    for a, b in zip(signals[:-1], signals[1:]):
        pa, pb = dates.get_loc(a) + 1, dates.get_loc(b) + 1
        if pb >= len(dates):
            continue
        entry = close.iloc[pa]
        rows[a] = (path.iloc[pb] / entry - 1.0).where(entry.notna())
    return pd.DataFrame(rows).T


def long_table(panels: dict[str, pd.DataFrame], lab: pd.DataFrame, signals, hs_asof, zz_asof,
               extra: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    blocks = []
    for t in signals:
        hs, zz = hs_asof(t), zz_asof(t)
        uni = sorted((hs | zz) & set(panels["ep"].columns))
        x = pd.DataFrame({k: v.loc[t, uni] for k, v in panels.items()})
        if extra:
            for k, v in extra.items():
                x[k] = v.loc[t].reindex(uni) if t in v.index else np.nan
        x["label"] = lab.loc[t, uni].to_numpy() if t in lab.index else np.nan
        x["date"], x["code"] = t, uni
        x["in_hs300"] = x["code"].isin(hs)
        blocks.append(x)
    d = pd.concat(blocks, ignore_index=True)
    cols = [c for c in d.columns if c not in ("label", "date", "code", "in_hs300")]
    d[cols] = d.groupby("date")[cols].rank(pct=True) - 0.5
    d[cols] = d[cols].fillna(0.0)
    d["y"] = d.groupby("date")["label"].rank(pct=True) - 0.5
    return d

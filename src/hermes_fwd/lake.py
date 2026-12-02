"""FWD-1 forward lake: extend the research panels (r13.load_all: the HS300/CSI500 union snapshot plus
the wide lake, both through 2026-11-30) with daily bars captured after 2026-11-30.

Daily sources, in order of preference per (code, day):
  bs  BaoStock unadjusted bars from fwd_backfill.py (exchange-consistent, carries P/S and P/CF)
  tx  Tencent snapshot (fwd_capture.py)
A day with neither source, or a suspended day (no trade), has no bar, as in the Tencent history.

Adjustment: the history is forward-adjusted as of its pull date. A forward day's adjusted close is
the previous adjusted close times (1 + the exchange % change), which is measured against the
exchange's ex-rights previous close, so dividends and splits after 2026-11-30 do not show up as
price moves; open, high, low and the previous close are scaled by the same day's factor
(adjusted close / unadjusted close). The history is never rewritten.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HIST_END = pd.Timestamp("2026-11-30")
FIELDS = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn", "peTTM", "pbMRQ",
          "psTTM", "pcfNcfTTM", "isST"]


def tx_bars(path: Path) -> pd.DataFrame:
    s = pd.read_parquet(path)
    day = pd.Timestamp(path.stem.split("_")[1])
    s = s[s["stamp"].astype(str).str[:8] == day.strftime("%Y%m%d")]
    traded = (s["volume_lots"] > 0) & (s["open"] > 0) & (s["close"] > 0)
    s = s[traded]
    # Tencent reports STAR-market (sh.688/sh.689) volume in shares and every other board in lots of
    # 100 (reconciled against BaoStock on 2026-12-02: ratio 100.0 on 615 of 615 STAR names, 1.0 elsewhere)
    star = s["code"].str.startswith(("sh.688", "sh.689")).to_numpy()
    return pd.DataFrame({
        "date": day, "code": s["code"], "open": s["open"], "high": s["high"], "low": s["low"],
        "close": s["close"], "preclose": s["preclose"], "pct": s["pct"],
        "volume": s["volume_lots"] * np.where(star, 1.0, 100.0), "amount": s["amount_wan"] * 1e4,
        "turn": s["turn"],
        "peTTM": s["pe"], "pbMRQ": s["pb"], "psTTM": np.nan, "pcfNcfTTM": np.nan,
        "isST": s["name"].astype(str).str.contains("ST").astype(float), "src": "tx"})


def bs_bars(path: Path) -> pd.DataFrame:
    b = pd.read_parquet(path)
    for c in ("open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg", "peTTM",
              "pbMRQ", "psTTM", "pcfNcfTTM"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b = b[(b["tradestatus"].astype(str) == "1") & (b["volume"] > 0)]
    return pd.DataFrame({
        "date": pd.to_datetime(b["date"]), "code": b["code"], "open": b["open"], "high": b["high"],
        "low": b["low"], "close": b["close"], "preclose": b["preclose"], "pct": b["pctChg"],
        "volume": b["volume"], "amount": b["amount"], "turn": b["turn"], "peTTM": b["peTTM"],
        "pbMRQ": b["pbMRQ"], "psTTM": b["psTTM"], "pcfNcfTTM": b["pcfNcfTTM"],
        "isST": (b["isST"].astype(str) == "1").astype(float), "src": "bs"})


def forward_rows(root: Path) -> pd.DataFrame:
    """All captured forward days, one row per (code, date), BaoStock preferred."""
    parts = [tx_bars(p) for p in sorted((root / "spot").glob("tx_*.parquet"))]
    parts += [bs_bars(p) for p in sorted((root / "bs").glob("*/bars.parquet"))]
    if not parts:
        return pd.DataFrame(columns=["date", "code", "src"])
    rows = pd.concat(parts, ignore_index=True)
    rows = rows[rows["date"] > HIST_END]
    rows["pref"] = (rows["src"] != "bs").astype(int)
    rows = rows.sort_values(["code", "date", "pref"]).drop_duplicates(["code", "date"], keep="first")
    return rows.drop(columns="pref").reset_index(drop=True)


def extend(f: dict[str, pd.DataFrame], rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Append forward days to r13.load_all-style panels (date x code); new codes become columns."""
    if rows.empty:
        return f
    days = pd.DatetimeIndex(sorted(rows["date"].unique()))
    codes = f["close"].columns.union(pd.Index(rows["code"].unique()))
    hist_close = f["close"].reindex(columns=codes)
    last_adj = hist_close.ffill().iloc[-1]                     # NaN for names new since the history
    piv = {k: rows.pivot(index="date", columns="code", values=k).reindex(index=days, columns=codes)
           for k in ("open", "high", "low", "close", "preclose", "pct", "volume", "amount", "turn",
                     "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM", "isST")}
    adj = pd.DataFrame(np.nan, index=days, columns=codes)
    prev = last_adj.copy()
    for d in days:
        g = 1 + piv["pct"].loc[d] / 100
        a = prev * g
        a = a.where(prev.notna(), piv["close"].loc[d])        # first bar of a new name: unadjusted
        a = a.where(piv["close"].loc[d].notna())
        adj.loc[d] = a
        prev = a.combine_first(prev)
    k = adj / piv["close"]
    new = {"close": adj, "open": piv["open"] * k, "high": piv["high"] * k, "low": piv["low"] * k,
           "preclose": adj / (1 + piv["pct"] / 100), "volume": piv["volume"], "amount": piv["amount"],
           "turn": piv["turn"], "peTTM": piv["peTTM"], "pbMRQ": piv["pbMRQ"], "psTTM": piv["psTTM"],
           "pcfNcfTTM": piv["pcfNcfTTM"], "isST": piv["isST"]}
    out = {}
    for fld in FIELDS:
        h = f[fld].reindex(columns=codes)
        out[fld] = pd.concat([h, new[fld]]).sort_index()
    return out

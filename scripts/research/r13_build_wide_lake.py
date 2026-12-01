"""R13 data: a separate research lake `data/wide/daily/` holding every SH/SZ A-share (main board,
ChiNext, STAR; listed or delisted since 2015) that is NOT already in the HS300/CSI500-union lake.
The production-layout lake is never written.

Sources (public, no account, through AkShare): Tencent daily klines (forward-adjusted OHLC and
volume) and Eastmoney's valuation history (raw close, free-float cap and shares, PE-TTM, PB, PCF,
PS; starts 2018-01-02). BaoStock was the first choice, but on 2026-12-01 it served about 125
rows/s per session (12-23 s per series, >14 h serially) and parallel anonymous sessions returned
truncated series (round 1000/1500/2000-row results with failed logouts); Eastmoney's kline
endpoint refused connections the same day. Derived: preclose = previous adjusted close; turnover
% = volume / free-float shares; amount = volume x raw close (approximate). No historical ST flag is available; isST is
left NaN and the study proxies it (see r13_overnight_wide.py).

    python scripts/research/r13_build_wide_lake.py codes
    python scripts/research/r13_build_wide_lake.py pull K N      # shard K of N, resumable
    python scripts/research/r13_build_wide_lake.py compare       # vendor check on union names
"""
from __future__ import annotations

import sys
import time

import akshare as ak
import requests
import numpy as np
import pandas as pd

from hermes.paths import DATA_DIR, PARQUET_DIR, REPO_ROOT

assert "hermes-research" in str(REPO_ROOT)
WIDE = DATA_DIR / "wide"
START, END = "20160101", "20261130"


def is_equity(num: str) -> bool:
    return num.startswith(("600", "601", "603", "605", "688", "689", "000", "001", "002", "003", "300", "301"))


def bs_code(num: str) -> str:
    return ("sh." if num.startswith("6") else "sz.") + num


def build_codes():
    WIDE.mkdir(parents=True, exist_ok=True)
    cur = ak.stock_info_a_code_name()
    nums = set(cur.iloc[:, 0].astype(str).str.zfill(6))
    sh = ak.stock_info_sh_delist(symbol="全部")
    sz = ak.stock_info_sz_delist(symbol="终止上市公司")
    dl = pd.concat([sh.iloc[:, [0, 3]].set_axis(["num", "out"], axis=1),
                    sz.iloc[:, [0, 3]].set_axis(["num", "out"], axis=1)])
    dl["num"] = dl["num"].astype(str).str.zfill(6)
    dl["out"] = pd.to_datetime(dl["out"], errors="coerce")
    dl = dl[dl["out"].isna() | (dl["out"] >= pd.Timestamp("2015-01-01"))]
    nums |= set(dl["num"])
    nums = {n for n in nums if is_equity(n)}
    have = {p.stem.replace("_", ".") for p in (PARQUET_DIR / "daily").glob("*.parquet")}
    codes = sorted(bs_code(n) for n in nums if bs_code(n) not in have)
    pd.DataFrame({"code": codes}).to_parquet(WIDE / "codes.parquet", index=False)
    dl.to_parquet(WIDE / "delisted.parquet", index=False)
    print(f"equities {len(nums)} (delisted since 2015: {len(set(dl['num']) & nums)}), "
          f"in union lake {len(nums) - len(codes)}, to pull {len(codes)}")


TX_WINDOWS = [("2016-01-01", "2018-07-31"), ("2018-08-01", "2020-12-31"), ("2021-01-01", "2023-06-30"),
              ("2023-07-01", "2025-12-31"), ("2026-01-01", "2026-11-30")]


def tencent_qfq(code: str) -> pd.DataFrame:
    """Forward-adjusted daily bars from Tencent's kline endpoint (the one AkShare's
    stock_zh_a_hist_tx wraps). It returns at most 640 bars per request, counted back from the
    window end, so the 2016-2026 span is requested in five windows of fewer than 640 sessions."""
    sym = code.replace(".", "")
    rows = []
    for a, b in TX_WINDOWS:
        r = requests.get("https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
                         params={"param": f"{sym},day,{a},{b},640,qfq"}, timeout=20)
        data = r.json().get("data")
        if not isinstance(data, dict) or sym not in data:
            continue
        k = data[sym].get("qfqday") or data[sym].get("day") or []
        if len(k) >= 640:
            raise RuntimeError(f"{code} window {a}..{b} hit the 640-bar cap")
        rows += [x[:6] for x in k]
    h = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "lots"]).drop_duplicates("date")
    for c in ("open", "close", "high", "low", "lots"):
        h[c] = pd.to_numeric(h[c], errors="coerce")
    return h.sort_values("date").reset_index(drop=True)


def fetch(code: str) -> pd.DataFrame:
    num = code.split(".")[1]
    h = tencent_qfq(code)
    if h.empty:
        return pd.DataFrame()
    h["date"] = pd.to_datetime(h["date"])
    lots = h.pop("lots").astype(float)
    h["volume"] = lots if num.startswith(("688", "689")) else lots * 100   # Tencent: STAR in shares
    h["preclose"] = h["close"].shift(1)
    h["pctChg"] = (h["close"] / h["preclose"] - 1) * 100
    try:
        v = ak.stock_value_em(symbol=num)
        v = v.iloc[:, [0, 1, 4, 6, 7, 9, 11, 12]]
        v.columns = ["date", "raw_close", "fcap", "fshares", "peTTM", "pbMRQ", "pcfNcfTTM", "psTTM"]
        v["date"] = pd.to_datetime(v["date"])
        h = h.merge(v, on="date", how="left")
    except Exception:  # noqa: BLE001 -- no valuation history: keep prices, the rest NaN
        for c in ("raw_close", "fcap", "fshares", "peTTM", "pbMRQ", "pcfNcfTTM", "psTTM"):
            h[c] = np.nan
    h["turn"] = h["volume"] / h["fshares"] * 100
    h["amount"] = h["volume"] * h["raw_close"]
    h["code"], h["isST"], h["source"] = code, np.nan, "tencent+eastmoney"
    return h[h["date"] <= pd.Timestamp("2026-11-30")]


def pull(k: int, n: int):
    out = WIDE / "daily"
    out.mkdir(parents=True, exist_ok=True)
    codes = pd.read_parquet(WIDE / "codes.parquet")["code"].tolist()[k::n]
    todo = [c for c in codes if not (out / f"{c.replace('.', '_')}.parquet").exists()]
    print(f"shard {k}/{n}: {len(codes)} codes, {len(todo)} to pull", flush=True)
    err = []
    for i, c in enumerate(todo, 1):
        for attempt in range(3):
            try:
                df = fetch(c)
                df.to_parquet(out / f"{c.replace('.', '_')}.parquet", index=False)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    err.append((c, str(exc)[:100]))
                time.sleep(2 + 3 * attempt)
        if i % 200 == 0:
            print(f"  shard {k}: {i}/{len(todo)} errors {len(err)}", flush=True)
        time.sleep(0.3)
    print(f"shard {k} done, errors {len(err)}: {err[:5]}", flush=True)


def compare():
    """Eastmoney vs the BaoStock union lake on overlapping names: returns, turnover, PE, cap."""
    files = sorted((PARQUET_DIR / "daily").glob("*.parquet"))[::150][:10]
    for p in files:
        b = pd.read_parquet(p).set_index("date")
        code = str(b["code"].iloc[0])
        e = fetch(code).set_index("date")
        j = b.join(e, rsuffix="_em", how="inner")
        j = j[j.index >= pd.Timestamp("2018-01-02")]
        rb, re_ = j["close"].pct_change(), j["close_em"].pct_change()
        on_b = j["open"] / j["close"].shift() - 1
        on_e = j["open_em"] / j["close_em"].shift() - 1
        fc_b = j["amount"] / (j["turn"] / 100)
        print(f"{code}: rows {len(j)} ret corr {rb.corr(re_):.4f} max|dret| {(rb - re_).abs().max():.4f} share|dret|>1e-3 {((rb - re_).abs() > 1e-3).mean():.4f} "
              f"overnight corr {on_b.corr(on_e):.4f} turn ratio med {(j['turn_em'] / j['turn']).median():.3f} "
              f"pe ratio med {(j['peTTM_em'] / j['peTTM']).median():.3f} "
              f"fcap ratio med {(j['fcap'] / fc_b).median():.3f}")


if __name__ == "__main__":
    {"codes": lambda: build_codes(), "compare": lambda: compare(),
     "pull": lambda: pull(int(sys.argv[2]), int(sys.argv[3]))}[sys.argv[1]]()

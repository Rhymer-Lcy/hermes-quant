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
    python scripts/research/r13_build_wide_lake.py valuation     # valuation history only (cached)
    python scripts/research/r13_build_wide_lake.py candidates    # possible W1000 names
    python scripts/research/r13_build_wide_lake.py pull K N      # prices, shard K of N, resumable
    python scripts/research/r13_build_wide_lake.py delisted      # delisted names from BaoStock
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


def valuation(code: str) -> pd.DataFrame:
    """Eastmoney valuation history, cached under data/wide/valuation/."""
    p = WIDE / "valuation" / f"{code.replace('.', '_')}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    v = ak.stock_value_em(symbol=code.split(".")[1])
    v = v.iloc[:, [0, 1, 4, 6, 7, 9, 11, 12]]
    v.columns = ["date", "raw_close", "fcap", "fshares", "peTTM", "pbMRQ", "pcfNcfTTM", "psTTM"]
    v["date"] = pd.to_datetime(v["date"])
    p.parent.mkdir(parents=True, exist_ok=True)
    v.to_parquet(p, index=False)
    return v


def pull_valuation():
    codes = pd.read_parquet(WIDE / "codes.parquet")["code"].tolist()
    have = {p.stem.replace("_", ".") for p in (WIDE / "daily").glob("*.parquet")}
    err = []
    for i, c in enumerate([c for c in codes if c not in have], 1):
        try:
            valuation(c)
        except Exception as exc:  # noqa: BLE001
            err.append((c, str(exc)[:80]))
        if i % 500 == 0:
            print(f"  valuation {i}, errors {len(err)}", flush=True)
        time.sleep(0.2)
    print(f"valuation done, errors {len(err)}: {err[:5]}", flush=True)


def candidates(top: int = 1600):
    """Codes that could ever enter W1000: at any month-end 2018-09..2026-10, within the `top`
    largest non-HS300/CSI500 names by 250-day mean free-float cap. A superset of W1000 because
    W1000 additionally filters ST, listing age and a bar on the day, then keeps 1000. Union-lake
    names are already on disk and need no pull."""
    from hermes.data.lake import load_close_panel
    from hermes.research.factors import library as fl
    from hermes.research.ml import eq_panel as ep
    hs, zz, union = ep.membership()
    amt = load_close_panel(codes=union, field="amount")
    trn = load_close_panel(codes=union, field="turn").reindex(amt.index)
    fc = {c: s for c, s in fl.float_cap(amt, trn).items()}
    for p in (WIDE / "valuation").glob("*.parquet"):
        v = pd.read_parquet(p, columns=["date", "fcap"]).drop_duplicates("date")
        fc[p.stem.replace("_", ".")] = v.set_index("date")["fcap"]
    for p in (WIDE / "daily").glob("*.parquet"):
        c = p.stem.replace("_", ".")
        if c not in fc:
            v = pd.read_parquet(p)
            if v.empty or "fcap" not in v:
                continue
            fc[c] = v.drop_duplicates("date").set_index("date")["fcap"].astype(float)
    panel = pd.DataFrame(fc).sort_index()
    m = panel.rolling(250, min_periods=120).mean()
    ends = ep.month_ends(panel.index, "2018-09-01")
    ends = ends[ends <= pd.Timestamp("2026-10-31")]
    keep = set()
    for t in ends:
        row = m.loc[t].drop(labels=list(hs(t) | zz(t)), errors="ignore").dropna()
        keep |= set(row.sort_values(ascending=False).index[:top])
    todo = pd.read_parquet(WIDE / "codes.parquet")["code"]
    cand = sorted(set(todo) & keep)
    pd.DataFrame({"code": cand}).to_parquet(WIDE / "candidates.parquet", index=False)
    print(f"candidates among wide codes: {len(cand)} of {len(todo)}; ever-top-{top} names {len(keep)}")


def _quiet_window() -> bool:
    """True inside 18:30-21:30 Beijing, when the production paper jobs (and their retries) use BaoStock."""
    now = pd.Timestamp.utcnow() + pd.Timedelta(hours=8)
    hm = now.hour * 60 + now.minute
    return 18 * 60 + 30 <= hm <= 21 * 60 + 30


def bs_defect(df: pd.DataFrame, code: str, out_date=None) -> str | None:
    """BaoStock pages results in 500 rows and can silently lose the later pages or return another
    code's rows (seen 2026-12-02: 23 of 1,081 files ended on a 500-row boundary, one held 500 rows
    of the neighbouring code). A series is rejected when it carries a foreign code, or when its
    length is a multiple of 500 and it ends before both the pull end and the delisting date."""
    if df.empty:
        return None
    if (df["code"] != code).any():
        return "foreign rows"
    last = pd.to_datetime(df["date"]).max()
    end = pd.Timestamp("2026-11-24")
    if out_date is not None:
        end = min(end, out_date - pd.Timedelta(days=10))
    if len(df) % 500 == 0 and last < end:
        return f"{len(df)} rows ending {last.date()}"
    return None


def _guarded_bars(code: str, fetcher, tries: int = 3) -> pd.DataFrame:
    dl = pd.read_parquet(WIDE / "delisted.parquet")
    out = dl.loc[dl["num"].astype(str) == code.split(".")[1], "out"]
    out_date = pd.Timestamp(out.iloc[0]) if len(out) else None
    why = None
    for _ in range(tries):
        df = fetcher(code, "2016-01-01", "2026-11-30")
        why = bs_defect(df, code, out_date)
        if why is None:
            return df
        print(f"  {code}: rejected ({why}), retrying", flush=True)
        time.sleep(30)
    raise RuntimeError(f"{code}: baostock series rejected {tries} times ({why})")


def pull_delisted(codes=None):
    """Delisted names have no Eastmoney valuation history, so they come from BaoStock (one serial
    session, 60 s socket timeout), with free-float cap = amount / turnover. Pauses while the
    production jobs run."""
    import socket

    from hermes.data.ingest import _daily_bars_reloginning
    from hermes.data.sources import baostock_source as bss
    socket.setdefaulttimeout(60)
    if codes is None:
        dl = pd.read_parquet(WIDE / "delisted.parquet")
        have_union = {p.stem.replace("_", ".") for p in (PARQUET_DIR / "daily").glob("*.parquet")}
        codes = sorted({bs_code(n) for n in dl["num"] if is_equity(n)} - have_union)
    out = WIDE / "daily"
    todo = [c for c in codes if not (out / f"{c.replace('.', '_')}.parquet").exists()]
    print(f"baostock: {len(codes)} codes, {len(todo)} to pull", flush=True)
    err = []
    i = 0
    while i < len(todo):
        if _quiet_window():
            time.sleep(60)
            continue
        with bss.session():
            while i < len(todo) and not _quiet_window():
                c = todo[i]
                if (out / f"{c.replace('.', '_')}.parquet").exists():   # taken by the other puller
                    i += 1
                    continue
                try:
                    df = _guarded_bars(c, _daily_bars_reloginning)
                    if not df.empty:
                        df["fcap"] = df["amount"] / (df["turn"].where(df["turn"] > 0) / 100)
                        df["source"] = "baostock"
                    df.to_parquet(out / f"{c.replace('.', '_')}.parquet", index=False)
                except Exception as exc:  # noqa: BLE001
                    err.append((c, str(exc)[:80]))
                i += 1
                if i % 25 == 0:
                    print(f"  delisted {i}/{len(todo)} errors {len(err)}", flush=True)
                time.sleep(0.3)
    print(f"delisted done, errors {len(err)}: {err[:5]}", flush=True)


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
        h = h.merge(valuation(code), on="date", how="left")
    except Exception:  # noqa: BLE001 -- no valuation history: keep prices, the rest NaN
        for c in ("raw_close", "fcap", "fshares", "peTTM", "pbMRQ", "pcfNcfTTM", "psTTM"):
            h[c] = np.nan
    h["turn"] = h["volume"] / h["fshares"] * 100
    h["amount"] = h["volume"] * h["raw_close"]
    h["code"], h["isST"], h["source"] = code, np.nan, "tencent+eastmoney"
    return h[h["date"] <= pd.Timestamp("2026-11-30")]


def pull(k: int, n: int, listfile: str | None = None):
    """listfile: a code list under data/wide/ (R20 uses candidates_w2000.parquet)."""
    out = WIDE / "daily"
    out.mkdir(parents=True, exist_ok=True)
    src = WIDE / (listfile or ("candidates.parquet" if (WIDE / "candidates.parquet").exists() else "codes.parquet"))
    codes = pd.read_parquet(src)["code"].tolist()[k::n]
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
                time.sleep(600)                     # a refusal (HTTP 501) clears after a long pause
        if i % 200 == 0:
            print(f"  shard {k}: {i}/{len(todo)} errors {len(err)}", flush=True)
        time.sleep(0.6)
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
     "valuation": lambda: pull_valuation(), "candidates": lambda: candidates(),
     "delisted": lambda: pull_delisted(),
     "bscand": lambda: pull_delisted(pd.read_parquet(WIDE / "candidates.parquet")["code"].tolist()[::-1]),
     "pull": lambda: pull(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None)}[sys.argv[1]]()

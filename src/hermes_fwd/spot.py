"""Daily all-market snapshots for the forward research lake (cycle 5). Research only.

Two independent public sources, both fetched with the proxy bypassed (the CN hosts refuse or
drop connections through the local proxy):
  em  Eastmoney clist: every SH/SZ/BJ A-share with raw OHLC, previous close, % change against the
      exchange's (ex-rights adjusted) previous close, volume (lots), amount, turnover %, PE (TTM and
      dynamic), PB, total and float market value.
  tx  Tencent batch quotes (qt.gtimg.cn), 60 codes per request, for a code list: raw OHLC,
      previous close, volume, amount, turnover, PE, PB, market values, quote timestamp.
A snapshot taken after 15:00 Beijing and before the next session's call auction is that day's
final bar. Each call writes data/forward/spot/{src}_{YYYYMMDD}.parquet and refuses to overwrite.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

NOPROXY = {"http": None, "https": None}
EM_URL = "https://push2.eastmoney.com/api/qt/clist/get"
EM_FIELDS = {"f12": "num", "f13": "mkt", "f14": "name", "f2": "close", "f3": "pct", "f17": "open",
             "f15": "high", "f16": "low", "f18": "preclose", "f5": "volume_lots", "f6": "amount",
             "f8": "turn", "f115": "pe_ttm", "f9": "pe_dyn", "f23": "pb", "f20": "mv_total",
             "f21": "mv_float"}
EM_FS = "m:0 t:6,m:0 t:80,m:1 t:2,m:1 t:23,m:0 t:81 s:2048"


def _get(url, params=None, tries=6, timeout=15):
    err = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout, proxies=NOPROXY,
                             headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200 and r.text:
                return r
            err = f"HTTP {r.status_code}"
        except Exception as exc:  # noqa: BLE001
            err = str(exc)[:120]
        time.sleep(2 + 3 * k)
    raise RuntimeError(f"{url}: {err}")


def em_snapshot(page_size: int = 100) -> pd.DataFrame:
    rows, pn, total = [], 1, None
    while total is None or len(rows) < total:
        r = _get(EM_URL, {"pn": pn, "pz": page_size, "po": 1, "np": 1, "fltt": 2, "invt": 2, "fid": "f12",
                          "fs": EM_FS, "fields": ",".join(EM_FIELDS)}).json()
        data = r.get("data") or {}
        total = int(data.get("total", 0))
        diff = data.get("diff") or []
        if not diff:
            break
        rows += diff
        pn += 1
        time.sleep(0.4)
    df = pd.DataFrame(rows).rename(columns=EM_FIELDS)
    if total is None or len(df) != total or df["num"].duplicated().any():
        raise RuntimeError(f"eastmoney snapshot incomplete: {len(df)} rows of {total}")
    for c in df.columns:
        if c not in ("num", "name", "mkt"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


TX_COLS = {3: "close", 4: "preclose", 5: "open", 6: "volume_lots", 30: "stamp", 32: "pct", 33: "high",
           34: "low", 37: "amount_wan", 38: "turn", 39: "pe", 44: "mv_float_yi", 45: "mv_total_yi", 46: "pb"}


def tx_snapshot(codes: list[str], batch: int = 60) -> pd.DataFrame:
    """codes like 'sh.600000'."""
    rows = []
    for i in range(0, len(codes), batch):
        part = [c.replace(".", "") for c in codes[i:i + batch]]
        r = _get("http://qt.gtimg.cn/q=" + ",".join(part))
        for line in r.content.decode("gbk", errors="replace").split(";"):
            if "=" not in line or '"' not in line:
                continue
            key, val = line.strip().split("=", 1)
            f = val.strip('"').split("~")
            if len(f) < 47:
                continue
            rec = {"code": key.replace("v_", "")[:2] + "." + key.replace("v_", "")[2:], "name": f[1]}
            rec.update({nm: f[k] for k, nm in TX_COLS.items()})
            rows.append(rec)
        time.sleep(0.3)
    df = pd.DataFrame(rows)
    for c in TX_COLS.values():
        if c != "stamp":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def save(df: pd.DataFrame, root: Path, src: str, day: str) -> Path:
    p = root / f"{src}_{day}.parquet"
    if p.exists():
        raise FileExistsError(p)
    root.mkdir(parents=True, exist_ok=True)
    df = df.assign(captured_at=pd.Timestamp.now(tz="Asia/Shanghai").isoformat())
    df.to_parquet(p, index=False)
    return p

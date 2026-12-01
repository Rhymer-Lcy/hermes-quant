"""R13 data: pull forward-adjusted daily bars for every A-share (SH/SZ main, ChiNext, STAR) that
traded at any month-end since 2015 and is NOT already in the HS300/CSI500-union lake, into a
separate research lake `data/wide/daily/`. Also stores BaoStock's stock_basic table (listing and
delisting dates) at `data/wide/stock_basic.parquet`. The production-layout lake is never written.

    python scripts/research/r13_build_wide_lake.py codes      # build data/wide/codes.parquet
    python scripts/research/r13_build_wide_lake.py pull K N   # pull shard K of N (resumable)
"""
from __future__ import annotations

import sys
import time

import baostock as bs
import pandas as pd

from hermes.data.ingest import _daily_bars_reloginning
from hermes.data.sources import baostock_source as bss
from hermes.paths import DATA_DIR, PARQUET_DIR, REPO_ROOT

assert "hermes-research" in str(REPO_ROOT)
WIDE = DATA_DIR / "wide"
START, END = "2015-01-01", "2026-11-30"


def is_equity(code: str) -> bool:
    num = code.split(".")[-1]
    if code.startswith("sh."):
        return num.startswith(("600", "601", "603", "605", "688", "689"))
    return num.startswith(("000", "001", "002", "003", "300", "301"))


def build_codes():
    WIDE.mkdir(parents=True, exist_ok=True)
    days = pd.date_range("2015-01-01", END, freq="ME")
    seen = set()
    with bss.session():
        for d in days:
            # walk back to a trading day
            for k in range(8):
                day = (d - pd.Timedelta(days=k)).strftime("%Y-%m-%d")
                rs = bs.query_all_stock(day=day)
                rows = []
                while rs.error_code == "0" and rs.next():
                    rows.append(rs.get_row_data())
                if rows:
                    seen.update(r[0] for r in rows if is_equity(r[0]))
                    break
        rs = bs.query_stock_basic()
        basic = []
        while rs.error_code == "0" and rs.next():
            basic.append(rs.get_row_data())
        basic = pd.DataFrame(basic, columns=rs.fields)
    basic.to_parquet(WIDE / "stock_basic.parquet", index=False)
    have = {p.stem.replace("_", ".") for p in (PARQUET_DIR / "daily").glob("*.parquet")}
    codes = sorted(seen - have)
    pd.DataFrame({"code": codes}).to_parquet(WIDE / "codes.parquet", index=False)
    print(f"traded equities {len(seen)}, already in lake {len(seen & have)}, to pull {len(codes)}")


def pull(k: int, n: int):
    out = WIDE / "daily"
    out.mkdir(parents=True, exist_ok=True)
    codes = pd.read_parquet(WIDE / "codes.parquet")["code"].tolist()[k::n]
    todo = [c for c in codes if not (out / f"{c.replace('.', '_')}.parquet").exists()]
    print(f"shard {k}/{n}: {len(codes)} codes, {len(todo)} to pull", flush=True)
    err = []
    with bss.session():
        for i, c in enumerate(todo, 1):
            try:
                df = _daily_bars_reloginning(c, START, END)
                (df if not df.empty else pd.DataFrame({"date": [], "code": []})).to_parquet(
                    out / f"{c.replace('.', '_')}.parquet", index=False)
            except Exception as exc:  # noqa: BLE001
                err.append((c, str(exc)[:120]))
            if i % 100 == 0:
                print(f"  shard {k}: {i}/{len(todo)} errors {len(err)}", flush=True)
            time.sleep(0.15)
    print(f"shard {k} done, errors {len(err)}: {err[:5]}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "codes":
        build_codes()
    else:
        pull(int(sys.argv[2]), int(sys.argv[3]))

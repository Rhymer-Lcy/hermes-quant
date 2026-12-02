"""FWD-1 BaoStock backfill (research only): unadjusted daily bars with the exchange % change and the
valuation fields, for days the snapshot missed and for each month-end (P/S and P/CF exist only here).

    python scripts/research/fwd_backfill.py START END [codes.parquet]

Pulls [START, END] for every listed A-share in the latest data/forward/codes/stock_basic_*.parquet
(or the given list) through one BaoStock session, adjustflag=3 (unadjusted). Resumable: each code's
rows land in data/forward/bs/<START>_<END>/parts/ and a rerun skips codes already pulled. Polite to
production: it never runs 18:30-21:30 Beijing or while a hermes production task is running, and it
pauses until both hold. Checks per code: every row carries the requested code; dates are unique and
are exchange trading days inside the window. Writes the combined file bars.parquet at the end.
"""
from __future__ import annotations

import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from hermes.paths import DATA_DIR, REPO_ROOT

assert "hermes-research" in str(REPO_ROOT), REPO_ROOT
FWD = DATA_DIR / "forward"
BJ = timezone(timedelta(hours=8))
FIELDS = ("date,code,open,high,low,close,preclose,volume,amount,adjustflag,turn,tradestatus,pctChg,"
          "peTTM,pbMRQ,psTTM,pcfNcfTTM,isST")
PROD_TASKS = ("hermes-paper", "hermes-cb-paper")


def production_busy() -> bool:
    now = datetime.now(BJ)
    if 18 * 60 + 30 <= now.hour * 60 + now.minute < 21 * 60 + 30:
        return True
    ps = ("$n = (Get-ScheduledTask -TaskName " + ",".join(PROD_TASKS) +
          " | Where-Object { $_.State -eq 'Running' }).Count; exit $n")
    r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True)
    return r.returncode != 0


def rows(rs) -> pd.DataFrame:
    out = []
    while rs.error_code == "0" and rs.next():
        out.append(rs.get_row_data())
    if rs.error_code != "0":
        raise RuntimeError(f"{rs.error_code} {rs.error_msg}")
    return pd.DataFrame(out, columns=rs.fields)


def main(start: str, end: str, codes_file: str | None = None) -> int:
    import baostock as bs
    socket.setdefaulttimeout(60)
    if codes_file:
        codes = pd.read_parquet(codes_file)["code"].tolist()
    else:
        latest = sorted((FWD / "codes").glob("stock_basic_*.parquet"))[-1]
        b = pd.read_parquet(latest)
        codes = sorted(c for c in b["code"] if c.split(".")[1].startswith(
            ("600", "601", "603", "605", "688", "689", "000", "001", "002", "003", "300", "301")))
    out = FWD / "bs" / f"{start}_{end}"
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    missing = [c for c in codes if not (parts / f"{c.replace('.', '_')}.parquet").exists()]
    print(f"backfill {start}..{end}: {len(codes)} codes, {len(missing)} to pull", flush=True)
    err: list = []
    for _ in range(3):                   # codes that failed are retried in a fresh session
        todo = [c for c in codes if not (parts / f"{c.replace('.', '_')}.parquet").exists()]
        if not todo:
            break
        err, i = [], 0
        while i < len(todo):
            while production_busy():
                time.sleep(120)
            bs.login()
            try:
                cal = rows(bs.query_trade_dates(start_date=start, end_date=end))
                days = set(cal.loc[cal["is_trading_day"] == "1", "calendar_date"])
                while i < len(todo):
                    if i % 50 == 0 and production_busy():
                        break
                    c = todo[i]
                    try:
                        df = rows(bs.query_history_k_data_plus(c, FIELDS, start_date=start, end_date=end,
                                                               frequency="d", adjustflag="3"))
                        if not df.empty:
                            if (df["code"] != c).any():
                                raise RuntimeError("foreign rows")
                            if df["date"].duplicated().any() or not set(df["date"]) <= days:
                                raise RuntimeError("dates outside the trading calendar")
                        df.to_parquet(parts / f"{c.replace('.', '_')}.parquet", index=False)
                    except Exception as exc:  # noqa: BLE001
                        err.append((c, str(exc)[:80]))
                        i += 1
                        break                    # a failed call can desynchronise the session: log in again
                    i += 1
                    if i % 100 == 0:
                        print(f"  {i}/{len(todo)} errors {len(err)} {datetime.now(BJ):%H:%M}", flush=True)
            finally:
                bs.logout()
    frames = [pd.read_parquet(p) for p in sorted(parts.glob("*.parquet"))]
    allb = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    allb.to_parquet(out / "bars.parquet", index=False)
    print(f"done: {len(allb)} rows from {len(frames)} codes; errors {len(err)}: {err[:5]}", flush=True)
    return 0 if not err else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))

"""FWD-1 daily capture (research only): the day's all-market snapshot after the close.

Run by the scheduled task `hermes-research-fwd-capture` (weekdays, about 16:15 Beijing). Steps:
  1. Beijing date and time; refuse before 15:05 (the snapshot is the day's final bar only after
     the close).
  2. Exchange calendar for today (BaoStock query_trade_dates, one call): exit 0 on a non-trading day.
  3. Listed A-share codes (BaoStock query_stock_basic, one call), cached to data/forward/codes/.
  4. Tencent batch quotes for every code (required) -> data/forward/spot/tx_YYYYMMDD.parquet;
     checked: >= 98% of listed codes returned, and >= 90% of them stamped today.
  5. Eastmoney all-market list (best effort) -> em_YYYYMMDD.parquet; a failure is logged only.
Exit codes: 0 ok or non-trading day, 1 the required Tencent snapshot failed its checks, 2 too early.
Existing files are never overwritten (a rerun after success is a no-op).

    python scripts/research/fwd_capture.py
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from hermes.paths import DATA_DIR, REPO_ROOT
from hermes_fwd import spot

assert "hermes-research" in str(REPO_ROOT), REPO_ROOT
FWD = DATA_DIR / "forward"
BJ = timezone(timedelta(hours=8))
A_PREFIX = ("600", "601", "603", "605", "688", "689", "000", "001", "002", "003", "300", "301")


def _bs_rows(rs) -> pd.DataFrame:
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields)


def main() -> int:
    now = datetime.now(BJ)
    day = now.strftime("%Y%m%d")
    print(f"capture start {now.isoformat(timespec='seconds')}", flush=True)
    if now.hour * 60 + now.minute < 15 * 60 + 5:
        print("too early: the snapshot is final only after 15:00 Beijing")
        return 2
    import baostock as bs
    bs.login()
    try:
        iso = now.strftime("%Y-%m-%d")
        cal = _bs_rows(bs.query_trade_dates(start_date=iso, end_date=iso))
        if cal.empty:
            raise RuntimeError("calendar query returned nothing")
        if cal["is_trading_day"].iloc[0] != "1":
            print(f"{iso} is not a trading day")
            return 0
        basic = _bs_rows(bs.query_stock_basic())
    finally:
        bs.logout()
    listed = basic[(basic["type"] == "1") & (basic["status"] == "1")]
    codes = sorted(c for c in listed["code"] if c.split(".")[1].startswith(A_PREFIX))
    (FWD / "codes").mkdir(parents=True, exist_ok=True)
    listed.to_parquet(FWD / "codes" / f"stock_basic_{day}.parquet", index=False)
    print(f"listed A-shares {len(codes)}", flush=True)

    root = FWD / "spot"
    if (root / f"tx_{day}.parquet").exists():
        print("tencent snapshot already captured")
    else:
        tx = spot.tx_snapshot(codes)
        got = set(tx["code"])
        cover = len(got & set(codes)) / len(codes)
        today = (tx["stamp"].astype(str).str[:8] == day).mean()
        print(f"tencent rows {len(tx)} cover {cover:.4f} stamped today {today:.4f}", flush=True)
        if cover < 0.98 or today < 0.90:
            print("FAILED: tencent snapshot incomplete")
            return 1
        print(spot.save(tx, root, "tx", day), flush=True)
    if not (root / f"em_{day}.parquet").exists():
        try:
            em = spot.em_snapshot()
            print(f"eastmoney rows {len(em)}", flush=True)
            print(spot.save(em, root, "em", day), flush=True)
        except Exception as exc:  # noqa: BLE001 -- the second source is best effort
            print(f"eastmoney snapshot failed (best effort): {str(exc)[:160]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

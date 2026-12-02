"""FWD-1 nightly orchestration (research only), run by `hermes-research-fwd-nightly` after 21:30
Beijing. In order:
  1. on the last trading day of a month: HS300/CSI500 membership snapshot and the BaoStock
     month-end pull for every listed A-share (P/S, P/CF, ST flags; fwd_backfill.py);
  2. any trading day since 2026-11-30 with neither a Tencent snapshot nor BaoStock bars: backfill;
  3. fwd_run.py: signals (when ready), books, signal records, and the R14 equity + CB record.
Exit code: nonzero if any step failed (the task's last result shows it).

    python scripts/research/fwd_nightly.py
"""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from hermes.paths import DATA_DIR, REPO_ROOT

assert "hermes-research" in str(REPO_ROOT), REPO_ROOT
FWD = DATA_DIR / "forward"
BJ = timezone(timedelta(hours=8))
PY = sys.executable
SCRIPTS = REPO_ROOT / "scripts" / "research"


def trade_days(start: str, end: str) -> list[pd.Timestamp]:
    import baostock as bs
    bs.login()
    try:
        rs = bs.query_trade_dates(start_date=start, end_date=end)
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
    finally:
        bs.logout()
    cal = pd.DataFrame(rows, columns=rs.fields)
    return [pd.Timestamp(d) for d in cal.loc[cal["is_trading_day"] == "1", "calendar_date"]]


def run(args: list[str]) -> int:
    print(">>", " ".join(args), flush=True)
    return subprocess.run([PY, "-u"] + args).returncode


def covered_days() -> set[pd.Timestamp]:
    days = {pd.Timestamp(p.stem.split("_")[1]) for p in (FWD / "spot").glob("tx_*.parquet")}
    for p in (FWD / "bs").glob("*/bars.parquet"):
        days |= set(pd.to_datetime(pd.read_parquet(p, columns=["date"])["date"]).unique())
    return days


def main() -> int:
    now = datetime.now(BJ)
    today = pd.Timestamp(now.date())
    print(f"nightly start {now.isoformat(timespec='seconds')}", flush=True)
    rc = 0
    days = trade_days("2026-12-01", (today + pd.Timedelta(days=40)).strftime("%Y-%m-%d"))
    past = [d for d in days if d <= today]
    if today in days:
        nxt = [d for d in days if d > today]
        if nxt and nxt[0].month != today.month:                      # last session of the month
            if not (FWD / "membership" / f"hs300_{today:%Y%m%d}.parquet").exists():
                rc |= run([str(SCRIPTS / "fwd_run.py"), "membership"])
            iso = today.strftime("%Y-%m-%d")
            if not (FWD / "bs" / f"{iso}_{iso}" / "bars.parquet").exists():
                rc |= run([str(SCRIPTS / "fwd_backfill.py"), iso, iso])
    missing = sorted(set(past) - covered_days() - {today})          # today's snapshot may come late
    if missing:
        a, b = missing[0].strftime("%Y-%m-%d"), missing[-1].strftime("%Y-%m-%d")
        rc |= run([str(SCRIPTS / "fwd_backfill.py"), a, b])
    rc |= run([str(SCRIPTS / "fwd_run.py")])
    print(f"nightly end rc={rc}", flush=True)
    return 1 if rc else 0


if __name__ == "__main__":
    sys.exit(main())

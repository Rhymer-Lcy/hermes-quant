"""R27 data (docs/research/ai_discovery_ledger.md): corporate-event tables from Eastmoney's public
data centre, all A-shares, into data/events/ (raw columns kept). Paced at about one request a
second with the proxy bypassed; resumable per table (pages cached under data/events/pages/).

  earnings     RPT_LICO_FN_CPD, one report period at a time 2015Q1..2026Q3 (NOTICE_DATE = first
               announcement, EITIME = release timestamp; values are the latest reported)
  preannounce  RPT_PUBLIC_OP_NEWPREDICT
  unlocks      RPT_LIFT_STAGE (scheduled lock-up expiries; FREE_DATE)
  holders      RPT_SHARE_HOLDER_INCREASE (major-holder increases and decreases; NOTICE_DATE, EITIME)
  buybacks     RPTA_WEB_GETHGLIST_NEW (repurchase plans; DIM_DATE = first announcement)
  appoint      RPT_PUBLIC_BS_APPOIN, per report period (scheduled report dates; R28)

    python scripts/research/r27_events_pull.py [table ...]
"""
from __future__ import annotations

import json
import sys
import time

import pandas as pd
import requests

from hermes.paths import DATA_DIR, REPO_ROOT

assert "hermes-research" in str(REPO_ROOT)
EV = DATA_DIR / "events"
URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
TABLES = {
    "preannounce": ("RPT_PUBLIC_OP_NEWPREDICT", "NOTICE_DATE,SECURITY_CODE", None),
    "unlocks": ("RPT_LIFT_STAGE", "FREE_DATE,SECURITY_CODE", None),
    "holders": ("RPT_SHARE_HOLDER_INCREASE", "NOTICE_DATE,SECURITY_CODE", None),
    "buybacks": ("RPTA_WEB_GETHGLIST_NEW", "DIM_DATE,DIM_SCODE", None),
}


def periods():
    out = []
    for y in range(2015, 2027):
        for md in ("03-31", "06-30", "09-30", "12-31"):
            if f"{y}-{md}" <= "2026-09-30":
                out.append(f"{y}-{md}")
    return out


def get(params, tries=8):
    for k in range(tries):
        try:
            r = requests.get(URL, params=params, timeout=30, proxies={"http": None, "https": None},
                             headers={"User-Agent": "Mozilla/5.0"})
            j = r.json()
            if j.get("success") or j.get("code") == 0:
                return j.get("result") or {}
            if j.get("code") == 9201:            # no data for this filter
                return {}
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5 + 10 * k)
    raise RuntimeError(f"failed: {params.get('reportName')} page {params.get('pageNumber')}")


def pull(name: str, report: str, sort: str, filt: str | None):
    pages = EV / "pages" / name
    pages.mkdir(parents=True, exist_ok=True)
    base = {"sortColumns": sort, "sortTypes": "-1,-1", "pageSize": "500", "reportName": report, "columns": "ALL"}
    if filt:
        base["filter"] = filt
    first = get({**base, "pageNumber": "1"})
    n = int(first.get("pages") or 0)
    print(f"{name}: {first.get('count')} rows, {n} pages", flush=True)
    for pn in range(1, n + 1):
        p = pages / f"{pn:05d}.json"
        if p.exists():
            continue
        res = first if pn == 1 else get({**base, "pageNumber": str(pn)})
        p.write_text(json.dumps(res.get("data") or [], ensure_ascii=False), encoding="utf-8")
        time.sleep(1.0)
    rows = [r for p in sorted(pages.glob("*.json")) for r in json.loads(p.read_text(encoding="utf-8"))]
    df = pd.DataFrame(rows)
    df.to_parquet(EV / f"{name}.parquet", index=False)
    print(f"{name}: saved {len(df)} rows", flush=True)


def main(which):
    EV.mkdir(parents=True, exist_ok=True)
    if "earnings" in which:
        for pdt in periods():
            pull(f"earnings_{pdt[:4]}{pdt[5:7]}", "RPT_LICO_FN_CPD", "NOTICE_DATE,SECURITY_CODE",
                 f"(REPORTDATE='{pdt}')")
        parts = [pd.read_parquet(p) for p in sorted(EV.glob("earnings_*.parquet"))]
        pd.concat(parts, ignore_index=True).to_parquet(EV / "earnings.parquet", index=False)
    if "appoint" in which:                       # R28: scheduled report dates (RPT_PUBLIC_BS_APPOIN)
        for pdt in periods():
            pull(f"appoint_{pdt[:4]}{pdt[5:7]}", "RPT_PUBLIC_BS_APPOIN", "FIRST_APPOINT_DATE,SECURITY_CODE",
                 f"(REPORT_DATE='{pdt}')")
        parts = [pd.read_parquet(p) for p in sorted(EV.glob("appoint_*.parquet"))]
        pd.concat(parts, ignore_index=True).to_parquet(EV / "appoint.parquet", index=False)
    for name, (report, sort, filt) in TABLES.items():
        if name in which:
            pull(name, report, sort, filt)


if __name__ == "__main__":
    main(sys.argv[1:] or ["earnings", "unlocks", "holders", "buybacks", "preannounce"])

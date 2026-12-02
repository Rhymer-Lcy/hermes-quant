"""R28 (docs/research/ai_discovery_ledger.md): the announcement-month premium on W1000 + W2000.
ANN = 1 if a report's first scheduled date (published by t's close) falls in (t, next month-end].

    python scripts/research/r28_announcement_month.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from hermes.paths import REPO_ROOT, RESULTS_DIR
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r13_overnight_wide as r13  # noqa: E402
import r27_event_signals as r27  # noqa: E402
from r7_avoid_overlay import nw_t  # noqa: E402

OUT = RESULTS_DIR / "research" / "r28"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = r27.load_tables()
    months = sorted(d["date"].unique())
    a = pd.read_parquet(r27.EV / "appoint.parquet")
    a = a[a["SECURITY_TYPE"] == "A股"].copy()
    a["code"] = a["SECURITY_CODE"].map(r27.bs_code)
    a = a.dropna(subset=["code"])
    a["sched"] = pd.to_datetime(a["FIRST_APPOINT_DATE"], errors="coerce")
    a["avail"] = r27.avail_day(a["EITIME"], a["FIRST_APPOINT_DATE"])
    a = a.dropna(subset=["sched", "avail"])
    nxt = {t: (months[i + 1] if i + 1 < len(months) else t + pd.offsets.MonthEnd(1)) for i, t in enumerate(months)}
    rows = []
    for t in months:
        g = a[(a["avail"] <= t) & (a["sched"] > t) & (a["sched"] <= nxt[t])]
        rows.append(pd.DataFrame({"date": t, "code": g["code"].unique(), "ann": 1.0}))
    d = d.merge(pd.concat(rows, ignore_index=True), on=["date", "code"], how="left")
    d["ann"] = d["ann"].fillna(0.0)
    d["yw"] = d.groupby("date")["label"].transform(lambda s: s.clip(s.quantile(0.01), s.quantile(0.99)))
    ctrl = ["f_" + f for f in ep.FEATURES] + ["c_m4", "c_gp", "c_on"]
    d[ctrl] = d[ctrl].fillna(0.5) - 0.5
    share = d.groupby("date")["ann"].mean()
    informative = share[(share > 0.1) & (share < 0.9)].index
    co = r13.fm(d, ["ann"] + ctrl)
    raw = r13.fm(d, ["ann"])
    spread = d.groupby("date").apply(lambda g: g.loc[g["ann"] == 1, "label"].mean() - g.loc[g["ann"] == 0, "label"].mean())
    res = {"months": len(months), "flagged_share_mean": float(share.mean()),
           "flagged_share_by_calendar_month": share.groupby(share.index.month).mean().round(3).to_dict(),
           "informative_months": len(informative),
           "fm_ann": {"mean": float(co["ann"].mean()), "nw_t": nw_t(co["ann"]),
                      "nw_t_informative_months": nw_t(co["ann"].reindex(informative).dropna())},
           "fm_ann_no_controls": {"mean": float(raw["ann"].mean()), "nw_t": nw_t(raw["ann"])},
           "raw_spread_pct_month": float(spread.mean() * 100), "raw_spread_nw_t": nw_t(spread.dropna())}
    res["verdict"] = "PASS" if (res["fm_ann"]["mean"] > 0 and res["fm_ann"]["nw_t"] >= 2.0) else "FAIL"
    (OUT / "summary.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()

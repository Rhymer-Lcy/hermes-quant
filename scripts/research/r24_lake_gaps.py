"""R24 (docs/research/ai_discovery_ledger.md): the three truncated series in the HS300/CSI500 union
lake (sh.600141, sh.600392, sh.600151). Isolated: repaired series are written to data/repair/daily/
inside the research worktree; the lake (data/parquet/daily/) is only read.

    python scripts/research/r24_lake_gaps.py pull      # BaoStock, one session, guarded (bs_defect)
    python scripts/research/r24_lake_gaps.py verify    # repaired vs stored overlap, Tencent cross-check
    python scripts/research/r24_lake_gaps.py impact    # CSI500 member rows and equal-weight returns

`verify` compares only basis-free fields on the overlap (unadjusted volume, amount, turnover, PE,
and the daily return): forward-adjusted prices re-base on every dividend, so stored and re-pulled
price levels may differ by a constant factor without any defect.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from hermes.paths import DATA_DIR, PARQUET_DIR, REPO_ROOT, RESULTS_DIR

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r13_build_wide_lake as wl  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
CODES = ["sh.600141", "sh.600392", "sh.600151"]
REPAIR = DATA_DIR / "repair" / "daily"
OUT = RESULTS_DIR / "research" / "r24"


def stored(c: str) -> pd.DataFrame:
    d = pd.read_parquet(PARQUET_DIR / "daily" / f"{c.replace('.', '_')}.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return d


def pull():
    from hermes.data.ingest import _daily_bars_reloginning
    from hermes.data.sources import baostock_source as bss
    if wl._quiet_window():
        raise SystemExit("inside the 18:30-21:30 production BaoStock window")
    REPAIR.mkdir(parents=True, exist_ok=True)
    with bss.session():
        for c in CODES:
            # the lake starts 2015-01-05, earlier than the wide lake's 2016 start the guard passes
            df = wl._guarded_bars(c, lambda code, _a, b: _daily_bars_reloginning(code, "2015-01-01", b))
            df.to_parquet(REPAIR / f"{c.replace('.', '_')}.parquet", index=False)
            print(c, len(df), df["date"].min().date(), df["date"].max().date(), flush=True)


def verify():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for c in CODES:
        s, r = stored(c).set_index("date"), pd.read_parquet(REPAIR / f"{c.replace('.', '_')}.parquet")
        r["date"] = pd.to_datetime(r["date"])
        r = r.set_index("date")
        ov = s.index.intersection(r.index)
        row = {"stored_rows": len(s), "stored_last": str(s.index.max().date()), "repaired_rows": len(r),
               "repaired_first": str(r.index.min().date()), "repaired_last": str(r.index.max().date()),
               "overlap_rows": len(ov), "stored_dates_missing_in_repair": int(len(s.index.difference(r.index))),
               "foreign_code_rows": int((r["code"] != c).sum())}
        for f in ("volume", "amount", "turn", "peTTM", "pctChg"):
            a, b = s.loc[ov, f].astype(float), r.loc[ov, f].astype(float)
            row[f"overlap_max_abs_diff_{f}"] = float((a - b).abs().max())
        k = (s.loc[ov, "close"] / r.loc[ov, "close"])
        row["overlap_close_ratio_min_max"] = [float(k.min()), float(k.max())]
        new = r.loc[r.index > s.index.max()]
        row["new_rows"] = len(new)
        row["new_max_gap_calendar_days"] = int(new.index.to_series().diff().dt.days.max()) if len(new) > 1 else 0
        # independent vendor: Tencent forward-adjusted daily returns over the new rows
        try:
            tx = wl.tencent_qfq(c)
        except Exception as exc:  # noqa: BLE001 -- Tencent refuses (HTTP 501) for long spells
            row["tencent_error"] = str(exc)[:80]
            res[c] = row
            print(c, json.dumps(row), flush=True)
            continue
        tx["date"] = pd.to_datetime(tx["date"])
        tr = tx.set_index("date")["close"].pct_change()
        br = r["close"].pct_change()
        j = pd.concat([br, tr], axis=1, keys=["bs", "tx"]).loc[new.index].dropna()
        row["tencent_new_rows_compared"] = len(j)
        row["tencent_ret_corr"] = float(j["bs"].corr(j["tx"])) if len(j) > 2 else None
        row["tencent_share_absdiff_gt_1e3"] = float(((j["bs"] - j["tx"]).abs() > 1e-3).mean()) if len(j) else None
        row["tencent_dates_not_in_baostock"] = int(len(tx.set_index("date").loc[str(s.index.max().date()):].index
                                                      .difference(r.index)))
        res[c] = row
        print(c, json.dumps(row), flush=True)
    (OUT / "verify.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def impact():
    """What the three truncations removed: CSI500 member-months without a bar, and the CSI500
    equal-weight monthly return computed from the stored lake against the lake with the repaired
    series substituted (month-end to month-end, members as of the start month-end)."""
    from hermes.research.ml import eq_panel as ep
    OUT.mkdir(parents=True, exist_ok=True)
    hs, zz, union = ep.membership()
    close = {}
    for p in sorted((PARQUET_DIR / "daily").glob("*.parquet")):
        d = pd.read_parquet(p, columns=["date", "close"])
        close[p.stem.replace("_", ".")] = d.assign(date=pd.to_datetime(d["date"])).set_index("date")["close"]
    base = pd.DataFrame(close).sort_index()
    fixed = base.copy()
    for c in CODES:
        r = pd.read_parquet(REPAIR / f"{c.replace('.', '_')}.parquet")
        fixed[c] = r.assign(date=pd.to_datetime(r["date"])).set_index("date")["close"].reindex(fixed.index)
    ends = ep.month_ends(base.index, "2015-01-01")
    rows, lost = [], {c: 0 for c in CODES}
    for a, b in zip(ends[:-1], ends[1:]):
        mem = [c for c in zz(a) if c in base.columns]
        for c in CODES:
            if c in mem and np.isnan(base.at[a, c]) and not np.isnan(fixed.at[a, c]):
                lost[c] += 1
        rb = (base.loc[b, mem] / base.loc[a, mem] - 1).dropna()
        rf = (fixed.loc[b, mem] / fixed.loc[a, mem] - 1).dropna()
        rows.append({"month": b, "n_base": len(rb), "n_fixed": len(rf), "ew_base": rb.mean(), "ew_fixed": rf.mean()})
    t = pd.DataFrame(rows).set_index("month")
    d = t["ew_fixed"] - t["ew_base"]
    yrs = len(t) / 12
    res = {"member_months_without_bar": lost, "csi500_member_months_total": int(t["n_fixed"].sum()),
           "months": len(t), "max_abs_monthly_ew_diff": float(d.abs().max()),
           "month_of_max": str(d.abs().idxmax().date()),
           "cagr_base": float((1 + t["ew_base"]).prod() ** (1 / yrs) - 1),
           "cagr_fixed": float((1 + t["ew_fixed"]).prod() ** (1 / yrs) - 1),
           "hs300_member_months_of_the_three": int(sum(c in hs(a) for a in ends for c in CODES))}
    print(json.dumps(res, indent=1))
    (OUT / "impact.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    {"pull": pull, "verify": verify, "impact": impact}[sys.argv[1]]()

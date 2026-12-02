"""FWD-1 data check (research only): the Tencent snapshot against BaoStock for every day both
sources hold. Writes data/forward/fwd1/reconcile.json; exits 1 if any day's close, % change or
amount agreement drops below 99% of the common traded codes.

    python scripts/research/fwd_reconcile.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from hermes.paths import DATA_DIR, REPO_ROOT
from hermes_fwd import lake

assert "hermes-research" in str(REPO_ROOT), REPO_ROOT
FWD = DATA_DIR / "forward"
CHECKS = {"close": 1e-6, "open": 1e-6, "high": 1e-6, "low": 1e-6, "preclose": 1e-6, "pct": 0.011,
          "volume": 0.005, "amount": 0.005, "turn": 0.011, "peTTM": 0.01, "pbMRQ": 0.01}
REQUIRED = ("close", "pct", "amount")


def main() -> int:
    tx = {pd.Timestamp(p.stem.split("_")[1]): lake.tx_bars(p) for p in sorted((FWD / "spot").glob("tx_*.parquet"))}
    bsd = pd.concat([lake.bs_bars(p) for p in sorted((FWD / "bs").glob("*/bars.parquet"))], ignore_index=True)
    out, bad = {}, False
    for day, t in tx.items():
        b = bsd[bsd["date"] == day].drop_duplicates("code").set_index("code")
        if b.empty:
            continue
        t = t.set_index("code")
        common = t.index.intersection(b.index)
        row = {"tencent_traded": len(t), "baostock_traded": len(b), "common": len(common),
               "only_tencent": len(t.index.difference(b.index)), "only_baostock": len(b.index.difference(t.index))}
        for c, tol in CHECKS.items():
            x, y = t.loc[common, c].astype(float), b.loc[common, c].astype(float)
            ok = (x - y).abs() <= tol * np.maximum(1.0, y.abs()) if c in ("pct", "turn") else \
                (x - y).abs() <= tol * y.abs().clip(lower=1e-9)
            both = x.notna() & y.notna()
            row[f"{c}_agree"] = float(ok[both].mean()) if both.any() else None
            row[f"{c}_n"] = int(both.sum())
            if c in ("volume", "amount"):
                star = common.str.startswith("sh.688")
                row[f"{c}_ratio_median_star"] = float((x / y)[star & both].median()) if (star & both).any() else None
                row[f"{c}_ratio_median_other"] = float((x / y)[~star & both].median())
        out[str(day.date())] = row
        if any((row.get(f"{c}_agree") or 0) < 0.99 for c in REQUIRED):
            bad = True
    (FWD / "fwd1").mkdir(parents=True, exist_ok=True)
    (FWD / "fwd1" / "reconcile.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

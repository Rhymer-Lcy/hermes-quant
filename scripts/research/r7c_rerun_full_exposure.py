"""R7c (docs/research/ai_discovery_ledger.md, erratum): re-run R7 and R7b with fully invested
equal-weight baselines.

The engine scales each book's gross exposure by len(top)/n_hold. R7 ran its HS300 baseline with
n_hold=400 (about 300 members, so ~75% invested) and R7b its CSI500 baseline with n_hold=600
(~83% invested) against fully invested exclusion books, so their excess mixed in an exposure gap.
This script runs the registered R7/R7b code unchanged except that the baseline n_hold equals the
index size (300 / 500), and also reports the excess after regressing out the baseline return.

    python scripts/research/r7c_rerun_full_exposure.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from hermes.paths import REPO_ROOT, RESULTS_DIR

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r7_avoid_overlay as r7  # noqa: E402
import r7b_csi500_holdout as r7b  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r7c"
FIX_BY = {"R7": {400: 300}, "R7b": {600: 500}}
FIX: dict = {}
LOG = []


def patched(orig):
    def run(px, s, cap, n_hold, members_asof=None, **kw):
        n = FIX.get(n_hold, n_hold)
        res = orig(px, s, cap, n_hold=n, members_asof=members_asof, **kw)
        LOG.append({"n_hold_registered": n_hold, "n_hold_used": n, "avg_names": res.avg_names_held,
                    "monthly": res.equity.resample("ME").last().pct_change().dropna()})
        return res
    return run


def hedged(book: pd.Series, base: pd.Series) -> dict:
    j = pd.concat([book, base], axis=1, keys=["o", "b"]).dropna()
    beta = float(np.polyfit(j["b"], j["o"], 1)[0])
    resid = j["o"] - beta * j["b"]
    return {"beta": beta, "alpha_ann": float(resid.mean() * 12), "alpha_nw_t": r7.nw_t(resid)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, mod in (("R7", r7), ("R7b", r7b)):
        FIX.clear()
        FIX.update(FIX_BY[name])
        mod.OUT = OUT / name
        mod.OUT.mkdir(parents=True, exist_ok=True)
        mod.signal_portfolio_backtest = patched(mod.signal_portfolio_backtest)
        LOG.clear()
        mod.main()
        res = json.loads((mod.OUT / "summary.json").read_text(encoding="utf-8"))
        base = next(x for x in LOG if x["n_hold_registered"] in FIX)
        book = next(x for x in LOG if x["n_hold_registered"] in (240,) or
                    (name == "R7b" and x["n_hold_registered"] == 400))
        res["baseline_names"] = base["avg_names"]
        res["book_names"] = book["avg_names"]
        res["exposure_hedged"] = hedged(book["monthly"], base["monthly"])
        out[name] = res
    (OUT / "summary.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    for k, v in out.items():
        core = v.get("O4", v)
        print(k, "verdict", v.get("verdict"), "excess_ann", core.get("excess_ann"), "nw_t", core.get("nw_t"),
              "hedged", v["exposure_hedged"], "names", v["baseline_names"], v["book_names"])


if __name__ == "__main__":
    main()

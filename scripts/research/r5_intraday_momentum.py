"""R5 (docs/research/ai_discovery_ledger.md): first-half-hour -> last-half-hour momentum on
CFFEX index futures minute bars. Exploratory and power-limited by registration.

    python scripts/research/r5_intraday_momentum.py
"""
from __future__ import annotations

import json
from datetime import time

import numpy as np
import pandas as pd

from hermes.paths import PARQUET_DIR, REPO_ROOT, RESULTS_DIR

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r5"
CONTRACTS = ["IF0", "IH0", "IC0", "IM0"]
FEE = 0.23e-4 + 2.3e-4          # open + close-today, fraction of notional
TICK = 0.2


def nw_t(x, lags=3):
    x = np.asarray(pd.Series(x).dropna())
    n, e = len(x), x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n))


def daily(contract: str) -> pd.DataFrame:
    d = pd.read_parquet(PARQUET_DIR / "intraday" / f"{contract}_1m.parquet")
    d["datetime"] = pd.to_datetime(d["datetime"])
    d["day"] = d["datetime"].dt.date
    d["t"] = d["datetime"].dt.time
    rows = []
    for day, g in d.groupby("day"):
        g = g.set_index("t")
        need = [time(9, 31), time(10, 0), time(14, 30), time(15, 0)]
        if not all(k in g.index for k in need):
            continue                                            # partial session
        o = g.loc[time(9, 31), "open"]
        c10, c1430, c15 = (g.loc[k, "close"] for k in need[1:])
        rows.append((pd.Timestamp(day), c10 / o - 1, c15 / c1430 - 1, c1430))
    x = pd.DataFrame(rows, columns=["day", "r_first", "r_last", "entry"]).set_index("day")
    sign = np.sign(x["r_first"])
    cost = FEE + 2 * TICK / x["entry"]
    x["gross"] = sign * x["r_last"]
    x["net"] = x["gross"] - cost.where(sign != 0, 0.0)
    return x


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    per = {c: daily(c) for c in CONTRACTS}
    summary = {}
    for c, x in per.items():
        slope = np.polyfit(x["r_first"], x["r_last"], 1)[0]
        resid = x["r_last"] - np.polyval(np.polyfit(x["r_first"], x["r_last"], 1), x["r_first"])
        se = resid.std() / (x["r_first"].std() * np.sqrt(len(x)))
        summary[c] = {"days": len(x), "mean_net_bp": float(x["net"].mean() * 1e4),
                      "mean_gross_bp": float(x["gross"].mean() * 1e4), "nw_t_net": nw_t(x["net"]),
                      "hit": float((x["gross"] > 0).mean()), "slope": float(slope),
                      "slope_t": float(slope / se), "sd_last_bp": float(x["r_last"].std() * 1e4)}
    pooled = pd.concat({c: x["net"] for c, x in per.items()}, axis=1).mean(axis=1, skipna=True)
    pooled_g = pd.concat({c: x["gross"] for c, x in per.items()}, axis=1).mean(axis=1, skipna=True)
    sd = pooled.std()
    summary["pooled"] = {"days": int(pooled.notna().sum()), "mean_net_bp": float(pooled.mean() * 1e4),
                         "mean_gross_bp": float(pooled_g.mean() * 1e4), "nw_t_net": nw_t(pooled),
                         "sd_bp": float(sd * 1e4),
                         "mde_bp_for_t2": float(2 * sd / np.sqrt(pooled.notna().sum()) * 1e4)}
    summary["registered_pass"] = bool(summary["pooled"]["mean_net_bp"] > 0 and summary["pooled"]["nw_t_net"] >= 2)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

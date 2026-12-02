"""R27 (docs/research/ai_discovery_ledger.md): corporate-event signals on W1000 + W2000, registered
before any event signal was related to returns. Inputs: data/events/*.parquet (r27_events_pull.py),
R20's W1000 table and R21's W2000 table (labels, 21 feature ranks, M4 / R16 / ON20 ranks).

    python scripts/research/r27_event_signals.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from hermes.paths import DATA_DIR, REPO_ROOT, RESULTS_DIR
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r13_overnight_wide as r13  # noqa: E402
from r7_avoid_overlay import nw_t  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
EV = DATA_DIR / "events"
OUT = RESULTS_DIR / "research" / "r27"
SIGNS = {"sue": 1, "pre": 1, "unlock": -1, "hold": 1, "buyback": 1}


def bs_code(num) -> str | None:
    n = str(num).zfill(6)
    if n.startswith(("600", "601", "603", "605", "688", "689")):
        return "sh." + n
    if n.startswith(("000", "001", "002", "003", "300", "301")):
        return "sz." + n
    return None


def avail_day(eitime, notice) -> pd.Series:
    """The first session date whose close comes after the release: release before 15:00 counts on
    its own day, later releases from the next calendar day; without a timestamp, notice date + 1."""
    e = pd.to_datetime(eitime, errors="coerce")
    n = pd.to_datetime(notice, errors="coerce")
    day = e.dt.normalize().where(e.dt.hour < 15, e.dt.normalize() + pd.Timedelta(days=1))
    return day.fillna(n + pd.Timedelta(days=1))


def load_tables() -> pd.DataFrame:
    w1 = pd.read_parquet(RESULTS_DIR / "research" / "r20" / "w1000_signals.parquet")
    w2 = pd.read_parquet(RESULTS_DIR / "research" / "r21" / "w2000_table.parquet")
    a = pd.DataFrame({"date": w1["date"], "code": w1["code"], "label": w1["label"], "universe": "W1000",
                      "c_m4": w1["r_m4"], "c_gp": w1["r_gp"], "c_on": w1["r_on"]})
    for f in ep.FEATURES:
        a["f_" + f] = w1["r_f_" + f].to_numpy()
    b = pd.DataFrame({"date": w2["date"], "code": w2["code"], "label": w2["label"], "universe": "W2000",
                      "c_m4": w2["r_m4"], "c_gp": w2["r_gp1"], "c_on": w2["r_on20"]})
    for f in ep.FEATURES:
        b["f_" + f] = w2[f].to_numpy() + 0.5
    d = pd.concat([a, b], ignore_index=True)
    d = d[d["date"] <= pd.Timestamp("2026-09-30")].dropna(subset=["label"])
    return d


def sue_panel(months) -> pd.DataFrame:
    e = pd.read_parquet(EV / "earnings.parquet")
    e = e[e["SECURITY_TYPE"] == "A股"].copy()
    e["code"] = e["SECURITY_CODE"].map(bs_code)
    e = e.dropna(subset=["code"])
    e["rd"] = pd.to_datetime(e["REPORTDATE"])
    e["avail"] = avail_day(e["EITIME"], e["NOTICE_DATE"])
    e = e.sort_values(["code", "rd", "avail"]).drop_duplicates(["code", "rd"], keep="first")
    e["ytd"] = pd.to_numeric(e["PARENT_NETPROFIT"], errors="coerce")
    e["y"], e["q"] = e["rd"].dt.year, e["rd"].dt.quarter
    prev = e[["code", "y", "q", "ytd"]].assign(q=lambda x: x["q"] + 1).rename(columns={"ytd": "ytd_prev"})
    e = e.merge(prev, on=["code", "y", "q"], how="left")
    e["single"] = np.where(e["q"] == 1, e["ytd"], e["ytd"] - e["ytd_prev"])
    ly = e[["code", "y", "q", "single"]].assign(y=lambda x: x["y"] + 1).rename(columns={"single": "single_ly"})
    e = e.merge(ly, on=["code", "y", "q"], how="left").sort_values(["code", "rd"])
    e["d"] = e["single"] - e["single_ly"]
    sd = e.groupby("code")["d"].transform(lambda s: s.shift(1).rolling(8, min_periods=4).std())
    e["sue"] = e["d"] / sd.where(sd > 0)
    e = e.dropna(subset=["sue", "avail"])
    rows = []
    for t in months:
        g = e[(e["avail"] <= t) & (e["avail"] > t - pd.Timedelta(days=120))]
        g = g.sort_values("avail").drop_duplicates("code", keep="last")
        rows.append(pd.DataFrame({"date": t, "code": g["code"], "sue": g["sue"]}))
    return pd.concat(rows, ignore_index=True)


def pre_panel(months) -> pd.DataFrame:
    p = pd.read_parquet(EV / "preannounce.parquet")
    p["code"] = p["SECURITY_CODE"].map(bs_code)
    p = p.dropna(subset=["code"])
    p["avail"] = avail_day(p.get("EITIME", pd.Series(index=p.index, dtype=object)), p["NOTICE_DATE"])
    p["g"] = (pd.to_numeric(p["ADD_AMP_LOWER"], errors="coerce") +
              pd.to_numeric(p["ADD_AMP_UPPER"], errors="coerce")) / 2
    p = p[p["PREDICT_FINANCE_CODE"].astype(str) == "004"] if (p["PREDICT_FINANCE_CODE"].astype(str) == "004").any() \
        else p[p["PREDICT_FINANCE"].astype(str).str.contains("归属于上市公司股东的净利润|净利润")]
    p = p.dropna(subset=["g", "avail"])
    rows = []
    for t in months:
        g = p[(p["avail"] <= t) & (p["avail"] > t - pd.Timedelta(days=90))]
        g = g.sort_values("avail").drop_duplicates("code", keep="last")
        rows.append(pd.DataFrame({"date": t, "code": g["code"], "pre": g["g"]}))
    return pd.concat(rows, ignore_index=True)


def unlock_panel(months) -> pd.DataFrame:
    u = pd.read_parquet(EV / "unlocks.parquet")
    u["code"] = u["SECURITY_CODE"].map(bs_code)
    u = u.dropna(subset=["code"])
    u["fd"] = pd.to_datetime(u["FREE_DATE"])
    u["r"] = pd.to_numeric(u["FREE_RATIO"], errors="coerce")
    rows = []
    for t in months:
        g = u[(u["fd"] > t) & (u["fd"] <= t + pd.Timedelta(days=31))].groupby("code")["r"].sum()
        rows.append(pd.DataFrame({"date": t, "code": g.index, "unlock": g.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def hold_panel(months) -> pd.DataFrame:
    h = pd.read_parquet(EV / "holders.parquet")
    h["code"] = h["SECURITY_CODE"].map(bs_code)
    h = h.dropna(subset=["code"])
    h["avail"] = avail_day(h["EITIME"], h["NOTICE_DATE"])
    sgn = np.where(h["DIRECTION"].astype(str).str.contains("增"), 1.0, -1.0)
    h["v"] = pd.to_numeric(h["CHANGE_FREE_RATIO"], errors="coerce").abs() * sgn
    h = h.dropna(subset=["v", "avail"])
    rows = []
    for t in months:
        g = h[(h["avail"] <= t) & (h["avail"] > t - pd.Timedelta(days=90))].groupby("code")["v"].sum()
        rows.append(pd.DataFrame({"date": t, "code": g.index, "hold": g.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def buyback_panel(months) -> pd.DataFrame:
    b = pd.read_parquet(EV / "buybacks.parquet")
    b["code"] = b["DIM_SCODE"].map(bs_code)
    b = b.dropna(subset=["code"])
    b["avail"] = pd.to_datetime(b["DIM_DATE"], errors="coerce") + pd.Timedelta(days=1)
    b["v"] = pd.to_numeric(b["REPURAMOUNTLIMIT"], errors="coerce") / pd.to_numeric(b["ZSZ"], errors="coerce")
    b = b.dropna(subset=["v", "avail"])
    rows = []
    for t in months:
        g = b[(b["avail"] <= t) & (b["avail"] > t - pd.Timedelta(days=90))].groupby("code")["v"].sum()
        rows.append(pd.DataFrame({"date": t, "code": g.index, "buyback": g.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_tables()
    months = sorted(d["date"].unique())
    for fn in (sue_panel, pre_panel, unlock_panel, hold_panel, buyback_panel):
        d = d.merge(fn(months), on=["date", "code"], how="left")
    for s in ("unlock", "hold", "buyback"):
        d[s] = d[s].fillna(0.0)                       # no event = zero, a real value for these three
    res = {"months": len(months), "rows": len(d), "coverage": {}, "fm": {}, "avoid_on_top_of_m4": {}}
    d["yw"] = d.groupby("date")["label"].transform(lambda s: s.clip(s.quantile(0.01), s.quantile(0.99)))
    ctrl = ["f_" + f for f in ep.FEATURES] + ["c_m4", "c_gp", "c_on"]
    d[ctrl] = d[ctrl].fillna(0.5) - 0.5
    ps = {}
    for s, sign in SIGNS.items():
        res["coverage"][s] = float((d[s].notna() & (d[s] != 0)).mean())
        x = sign * d[s]
        d["r_" + s] = x.groupby(d["date"]).rank(pct=True).fillna(0.5) - 0.5     # oriented: high = good
        co = r13.fm(d, ["r_" + s] + ctrl)
        t = nw_t(co["r_" + s])
        res["fm"][s] = {"mean": float(co["r_" + s].mean()), "nw_t": t,
                        "nw_t_W1000": nw_t(r13.fm(d[d["universe"] == "W1000"], ["r_" + s] + ctrl)["r_" + s]),
                        "nw_t_W2000": nw_t(r13.fm(d[d["universe"] == "W2000"], ["r_" + s] + ctrl)["r_" + s]),
                        "nw_t_no_controls": nw_t(r13.fm(d, ["r_" + s])["r_" + s])}
        ps[s] = float(1 - norm.cdf(t))
    keys = sorted(ps, key=ps.get)
    run, holm = 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, ps[k] * (len(keys) - i)))
        holm[k] = run
    for s in SIGNS:
        res["fm"][s]["holm_p"] = holm[s]
        res["fm"][s]["pass"] = bool(res["fm"][s]["nw_t"] >= 2.0 and holm[s] <= 0.05)
        # secondary: drop the event signal's worst 10% (among names with a record) on top of the M4 avoid
        def ex(g, s=s):
            base = g[g["c_m4"] > -0.3]                                   # c_m4 rank > 0.2
            has = g[s].notna() & ((g[s] != 0) if s in ("unlock", "hold", "buyback") else True)
            bad = has & (g["r_" + s] <= g.loc[has, "r_" + s].quantile(0.10) if has.any() else False)
            both = base[~bad.reindex(base.index, fill_value=False)]
            return pd.Series({"m4": base["label"].mean() - g["label"].mean(),
                              "m4_plus": both["label"].mean() - g["label"].mean()})
        m = d.groupby(["date", "universe"]).apply(ex).groupby(level=0).mean()
        diff = m["m4_plus"] - m["m4"]
        res["avoid_on_top_of_m4"][s] = {"m4_avoid_ann_pct": float(m["m4"].mean() * 1200),
                                        "m4_plus_ann_pct": float(m["m4_plus"].mean() * 1200),
                                        "diff_ann_pct": float(diff.mean() * 1200), "diff_nw_t": nw_t(diff)}
    (OUT / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

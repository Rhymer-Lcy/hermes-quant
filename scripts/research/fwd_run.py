"""FWD-1 nightly run (research only): month-end signals, the forward paper books and the signal
records, from the forward lake. Rules frozen in docs/research/ai_discovery_ledger.md (FWD-1).

    python scripts/research/fwd_run.py            # nightly
    python scripts/research/fwd_run.py membership  # snapshot HS300/CSI500 membership for today

Signals are computed once per month-end t >= FIRST_SIGNAL and written to
data/forward/fwd1/signals/<t>.parquet; an existing file is never recomputed. A month-end is
signalled only when its data are complete: a bar on t for >= 95% of the previous month's
W1000/W2000 names, P/S coverage on t from the BaoStock month-end pull, and a membership snapshot
dated t. Books are recomputed from inception every night with the R12 simulator (deterministic),
and the R14 equity + CB record is regenerated too. A month-end at or before 2026-11-30 can be run as
a rehearsal (`rehearse`); it is flagged and never enters the record.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

from hermes.data.membership import membership_lookup
from hermes.paths import DATA_DIR, REPO_ROOT, RESULTS_DIR
from hermes.research.backtest.limits import limit_flags
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r12_avoid_implementation as r12  # noqa: E402
import r13_overnight_wide as r13  # noqa: E402
import r21_w2000_confirm as r21  # noqa: E402
import r22_capital_construction as r22  # noqa: E402
import r23_gp_residual as r23  # noqa: E402
from hermes_fwd import lake  # noqa: E402

assert "hermes-research" in str(REPO_ROOT), REPO_ROOT
FWD = DATA_DIR / "forward"
OUT = FWD / "fwd1"
BJ = timezone(timedelta(hours=8))
FIRST_SIGNAL = pd.Timestamp("2026-12-31")          # inception: first execution on the next session
BOOKS = {"CAND": (1_000_000, "sticky_av"), "PLAIN": (1_000_000, "sticky"), "EW": (100_000_000, "ew"),
         "AV": (100_000_000, "av")}
UNIVERSES = ("W1000", "W2000")


def memberships():
    hs = pd.read_parquet(DATA_DIR / "parquet" / "hs300_membership.parquet")
    zz = pd.read_parquet(DATA_DIR / "parquet" / "csi500_membership.parquet")
    for name, df in (("hs300", hs), ("csi500", zz)):
        extra = [pd.read_parquet(p) for p in sorted((FWD / "membership").glob(f"{name}_*.parquet"))]
        if extra:
            df = pd.concat([df] + extra, ignore_index=True).drop_duplicates()
        if name == "hs300":
            hs = df
        else:
            zz = df
    return membership_lookup(hs), membership_lookup(zz), hs, zz


def snapshot_membership():
    import baostock as bs
    day = datetime.now(BJ).strftime("%Y-%m-%d")
    (FWD / "membership").mkdir(parents=True, exist_ok=True)
    bs.login()
    try:
        for name, q in (("hs300", bs.query_hs300_stocks), ("csi500", bs.query_zz500_stocks)):
            rs = q(date=day)
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            df = pd.DataFrame(rows, columns=rs.fields)
            if len(df) not in (300, 500):
                raise RuntimeError(f"{name} snapshot has {len(df)} names")
            out = pd.DataFrame({"date": pd.Timestamp(day), "code": df["code"]})
            out.to_parquet(FWD / "membership" / f"{name}_{day.replace('-', '')}.parquet", index=False)
            print(name, len(out), flush=True)
    finally:
        bs.logout()


def compute_signals(t, f, allsig, lab, hs, zz, panels, base) -> pd.DataFrame:
    w1, w2, _ = r21.build_ranked(f, pd.DatetimeIndex([t]), hs, zz)
    d = ep.long_table({k: panels[k] for k in ep.FEATURES}, lab, allsig, hs, zz)
    months = list(allsig)
    i = months.index(t)
    tr = d[d["date"].isin(months[:max(0, i - 1)]) & d["y"].notna()]
    X, y = tr[ep.FEATURES].to_numpy(), tr["y"].to_numpy()
    ridge = Ridge(alpha=10.0).fit(X, y)
    lgb = LGBMRegressor(n_estimators=400, num_leaves=31, learning_rate=0.03, min_child_samples=200,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                        random_state=r13.SEED, n_jobs=8, verbosity=-1).fit(X, y)
    out = []
    for uname, u in (("W1000", w1[t]), ("W2000", w2[t])):
        x = pd.DataFrame({k: panels[k].loc[t].reindex(u) for k in ep.FEATURES + ["gp1", "on20"]})
        x = (x.rank(pct=True) - 0.5).fillna(0.0)
        Xt = x[ep.FEATURES].to_numpy()
        m4 = (pd.Series(ridge.predict(Xt)).rank(pct=True).to_numpy() +
              pd.Series(lgb.predict(Xt)).rank(pct=True).to_numpy()) / 2
        s = pd.DataFrame({"date": t, "universe": uname, "code": u, "cap_order": np.arange(len(u)),
                          "m4": m4, "gp1": x["gp1"].to_numpy(), "on20": x["on20"].to_numpy()})
        for c in ("m4", "gp1", "on20"):
            s["r_" + c] = s[c].rank(pct=True)
        s["ens"] = s[["r_m4", "r_gp1", "r_on20"]].mean(axis=1)
        s["r_ens"] = s["ens"].rank(pct=True)
        out.append(s)
    return pd.concat(out, ignore_index=True)


def ready(t, f, prev_sig: pd.DataFrame | None, hs_snap: pd.DataFrame) -> tuple[bool, str]:
    if t not in f["close"].index:
        return False, "no bars on t"
    if not (hs_snap["date"] == t).any():
        return False, "no membership snapshot dated t"
    ps = f["psTTM"].loc[t].notna().mean()
    if ps < 0.5:
        return False, f"P/S coverage on t {ps:.2f} (month-end BaoStock pull missing)"
    if prev_sig is not None:
        cov = f["close"].loc[t].reindex(prev_sig["code"]).notna().mean()
        if cov < 0.95:
            return False, f"bar coverage on t {cov:.2f} of last month's names"
    return True, "ok"


def books_from(sigs: dict) -> dict:
    """Weight maps per (universe, book) from the frozen signal files, sticky state carried forward."""
    w: dict = {}
    prev: dict = {}
    for t in sorted(sigs):
        s = sigs[t]
        for uname in UNIVERSES:
            g = s[s["universe"] == uname].sort_values("cap_order")
            u = g["code"].tolist()
            kept = g.loc[g["r_m4"] > 0.2, "code"].tolist()
            for bname, (_cap, kind) in BOOKS.items():
                key = (uname, bname)
                if kind == "ew":
                    names = u
                elif kind == "av":
                    names = kept
                else:
                    pool = kept if kind == "sticky_av" else u
                    ks = set(pool)
                    names = [c for c in prev.get(key, []) if c in ks]
                    for c in r22.rep(pool, 200):
                        if len(names) >= 200:
                            break
                        if c not in names:
                            names.append(c)
                    if len(names) < 200:
                        names += [c for c in pool if c not in names][:200 - len(names)]
                    prev[key] = names
                w.setdefault(key, {})[t] = {c: 1 / len(names) for c in names}
    return w


def main(rehearse: bool = False) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "signals").mkdir(exist_ok=True)
    hs, zz, hs_df, _zz_df = memberships()
    f = lake.extend(r13.load_all(), lake.forward_rows(FWD))
    close = f["close"]
    last_day = close.index[-1]
    print(f"lake through {last_day.date()}, {close.shape[1]} codes", flush=True)
    # a month's last bar is its month-end only once a bar of the next month exists; the current,
    # unfinished month is never signalled (a month-end signal is computed the night after it,
    # once the BaoStock month-end pull and the membership snapshot are in)
    allsig = ep.month_ends(close.index, "2016-01-01")
    final = [t for t in allsig if (close.index > t).any()] + (
        [allsig[-1]] if (FWD / "membership" / f"hs300_{allsig[-1]:%Y%m%d}.parquet").exists() else [])
    lab = ep.labels(close, pd.DatetimeIndex(final))
    panels = ep.feature_panels(f, ep.member_mask(close.index, close.columns, hs))
    base = r23.base_panels(f)
    panels["gp1"] = r23.r16_score(f, base)
    panels["on20"] = base["on"].rolling(20, min_periods=15).sum()
    targets = [t for t in final if (t >= FIRST_SIGNAL) or (rehearse and t == pd.Timestamp("2026-11-30"))]
    sigs = {}
    for t in targets:
        p = OUT / "signals" / f"{t:%Y%m%d}{'_rehearsal' if t < FIRST_SIGNAL else ''}.parquet"
        if p.exists():
            sigs[t] = pd.read_parquet(p)
            continue
        prev = sigs[max(sigs)] if sigs else None
        ok, why = ready(t, f, prev, hs_df) if t >= FIRST_SIGNAL else (True, "rehearsal")
        if not ok:
            print(f"{t.date()}: not ready ({why})", flush=True)
            break
        s = compute_signals(t, f, pd.DatetimeIndex(final), lab, hs, zz, panels, base)
        s.to_parquet(p, index=False)
        sigs[t] = s
        print(f"{t.date()}: signals frozen -> {p.name}", flush=True)
    record = {t: s for t, s in sigs.items() if t >= FIRST_SIGNAL}
    use = record if record else ({t: s for t, s in sigs.items()} if rehearse else {})
    rep = {"run_at": datetime.now(BJ).isoformat(timespec="seconds"), "lake_through": str(last_day.date()),
           "signals": [str(t.date()) for t in sorted(use)], "rehearsal": not record}
    if use:
        D = r12.Data.__new__(r12.Data)
        D.close, D.dates = close, close.index
        k = (f["amount"] / f["volume"].where(f["volume"] > 0)) / ((f["open"] + f["high"] + f["low"] + close) / 4)
        D.raw = close * k.rolling(10, min_periods=1).median()
        D.val = close.ffill()
        D.last_valid = {c: close[c].last_valid_index() for c in close.columns}
        lf = limit_flags(close, f["preclose"])
        D.block_buy, D.block_sell = lf.eq(1), lf.eq(-1)
        D.signals = [t for t in sorted(use) if close.index.get_loc(t) + 1 < len(close.index)]
        nav = {}
        if D.signals:
            for (uname, bname), wmap in books_from(use).items():
                nav[f"{uname}_{bname}"] = r12.simulate(D, BOOKS[bname][0], wmap) / BOOKS[bname][0]
            navdf = pd.DataFrame(nav)
            navdf.to_csv(OUT / ("nav_rehearsal.csv" if rep["rehearsal"] else "nav.csv"))
            rep["nav_last"] = {k: float(v.dropna().iloc[-1]) for k, v in nav.items()}
        # signal records: label-based monthly avoid excess (gross) once a month's label exists
        recs = []
        for t, s in sorted(use.items()):
            if t not in lab.index:
                continue
            for uname in UNIVERSES:
                g = s[s["universe"] == uname].assign(label=lambda x: lab.loc[t].reindex(x["code"]).to_numpy())
                row = {"date": str(t.date()), "universe": uname, "ew": float(g["label"].mean())}
                for c in ("m4", "gp1", "on20", "ens"):
                    row[f"avoid_{c}"] = float(g.loc[g["r_" + c] > 0.2, "label"].mean() - g["label"].mean())
                    row[f"ic_{c}"] = float(g[c].corr(g["label"], method="spearman"))
                recs.append(row)
        rep["signal_records"] = recs
    (OUT / ("report_rehearsal.json" if rep["rehearsal"] else "report.json")).write_text(
        json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=1)[:3000], flush=True)
    if not rehearse:
        import r14_forward_records as r14
        r14.main()
    return 0


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "membership":
        snapshot_membership()
    else:
        sys.exit(main(rehearse=(arg == "rehearse")))

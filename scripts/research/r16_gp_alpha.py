"""R16 (docs/research/ai_discovery_ledger.md): genetic-programming search for alpha formulas that
are orthogonal to the 21 R2 features.

search  : evolve formulas on HS300/CSI500 member cross-sections, signals 2016-01..2020-12. Fitness
          = |NW-free t| of the monthly correlation between the formula's rank, residualised on the
          21 R2 feature ranks, and the rank of the next-month label; minus a size penalty.
validate: the 20 most fit formulas with pairwise |corr| < 0.7 are scored on 2021-01..2026-10;
          the 5 with the largest validation t of the training sign form the combined score.
confirm : the combined score on W1000 (R13's universe), Fama-MacBeth with the 21 R2 features as
          controls, plus a long-only book. Runs only after `validate` has written formulas.json.

    python scripts/research/r16_gp_alpha.py search [workers]
    python scripts/research/r16_gp_alpha.py confirm
"""
from __future__ import annotations

import json
import multiprocessing as mp
import random
import sys

import numpy as np
import pandas as pd

from hermes.paths import REPO_ROOT, RESULTS_DIR
from hermes.research.factors import library as fl
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r16"
TRAIN = (pd.Timestamp("2016-01-01"), pd.Timestamp("2020-12-31"))
VALID = (pd.Timestamp("2021-01-01"), pd.Timestamp("2026-10-31"))
SEED = 20261201
POP, GENS, ELITE, TOUR = 800, 30, 30, 5
WINDOWS = [5, 10, 20, 60]
TERMS = ["ret1", "on", "id", "hl", "turn", "lamt", "ep", "bp", "lcap"]
TS1 = ["ts_mean", "ts_std", "delta", "ts_max", "ts_min", "ts_z"]
BIN = ["add", "sub", "mul", "div"]
UN = ["neg", "abs", "rank"]

G: dict = {}


# ---------------------------------------------------------------- formula trees
def rand_tree(rng: random.Random, depth: int):
    if depth <= 0 or rng.random() < 0.25:
        return ("var", rng.choice(TERMS))
    r = rng.random()
    if r < 0.45:
        return (rng.choice(TS1), rand_tree(rng, depth - 1), rng.choice(WINDOWS))
    if r < 0.55:
        return ("ts_corr", rand_tree(rng, depth - 1), rand_tree(rng, depth - 1), rng.choice([10, 20, 60]))
    if r < 0.85:
        return (rng.choice(BIN), rand_tree(rng, depth - 1), rand_tree(rng, depth - 1))
    return (rng.choice(UN), rand_tree(rng, depth - 1))


def nodes(t) -> list:
    out = [t]
    if t[0] == "var":
        return out
    for c in t[1:]:
        if isinstance(c, tuple):
            out += nodes(c)
    return out


def size(t) -> int:
    return len(nodes(t))


def depth(t) -> int:
    if t[0] == "var":
        return 0
    return 1 + max(depth(c) for c in t[1:] if isinstance(c, tuple))


def replace(t, target, new):
    if t is target:
        return new
    if t[0] == "var":
        return t
    return tuple(replace(c, target, new) if isinstance(c, tuple) else c for c in t)


def to_str(t) -> str:
    if t[0] == "var":
        return t[1]
    args = [to_str(c) if isinstance(c, tuple) else str(c) for c in t[1:]]
    return f"{t[0]}({', '.join(args)})"


def parse(s: str):
    s = s.strip()
    if "(" not in s:
        return ("var", s)
    name, rest = s.split("(", 1)
    rest = rest[:-1]
    parts, depth_, cur = [], 0, ""
    for ch in rest:
        if ch == "," and depth_ == 0:
            parts.append(cur)
            cur = ""
            continue
        depth_ += ch == "("
        depth_ -= ch == ")"
        cur += ch
    parts.append(cur)
    args = [int(p) if p.strip().isdigit() else parse(p) for p in parts]
    return (name, *args)


# ---------------------------------------------------------------- evaluation
def evaluate(t, base: dict, cache: dict) -> pd.DataFrame:
    key = to_str(t)
    if key in cache:
        return cache[key]
    op = t[0]
    if op == "var":
        v = base[t[1]]
    elif op in TS1:
        x, d = evaluate(t[1], base, cache), t[2]
        mp_ = max(2, int(d * 0.7))
        if op == "ts_mean":
            v = x.rolling(d, min_periods=mp_).mean()
        elif op == "ts_std":
            v = x.rolling(d, min_periods=mp_).std()
        elif op == "delta":
            v = x - x.shift(d)
        elif op == "ts_max":
            v = x.rolling(d, min_periods=mp_).max()
        elif op == "ts_min":
            v = x.rolling(d, min_periods=mp_).min()
        else:
            v = (x - x.rolling(d, min_periods=mp_).mean()) / x.rolling(d, min_periods=mp_).std()
    elif op == "ts_corr":
        a, b, d = evaluate(t[1], base, cache), evaluate(t[2], base, cache), t[3]
        v = a.rolling(d, min_periods=int(d * 0.7)).corr(b)
    elif op in BIN:
        a, b = evaluate(t[1], base, cache), evaluate(t[2], base, cache)
        if op == "add":
            v = a + b
        elif op == "sub":
            v = a - b
        elif op == "mul":
            v = a * b
        else:
            v = a / b.where(b.abs() > 1e-12)
    else:
        a = evaluate(t[1], base, cache)
        v = -a if op == "neg" else a.abs() if op == "abs" else a.rank(axis=1, pct=True)
    v = v.replace([np.inf, -np.inf], np.nan)
    if len(cache) < 400:
        cache[key] = v
    return v


def base_panels(f: dict) -> dict:
    close = f["close"]
    return {"ret1": close.pct_change(fill_method=None), "on": f["open"] / close.shift(1) - 1,
            "id": close / f["open"] - 1, "hl": f["high"] / f["low"] - 1, "turn": f["turn"],
            "lamt": np.log(f["amount"].where(f["amount"] > 0)),
            "ep": fl.earnings_yield(f["peTTM"]), "bp": fl.book_yield(f["pbMRQ"]),
            "lcap": np.log(fl.float_cap(f["amount"], f["turn"]))}


def month_blocks(d: pd.DataFrame, months) -> list:
    """Per month: codes, orthonormal basis of [1, 21 feature ranks], label ranks."""
    out = []
    for t in months:
        g = d[(d["date"] == t) & d["y"].notna()]
        if len(g) < 100:
            continue
        X = np.column_stack([np.ones(len(g)), g[ep.FEATURES].to_numpy()])
        q, _ = np.linalg.qr(X)
        y = g["y"].to_numpy()
        out.append((t, g["code"].to_numpy(), q, y - y.mean()))
    return out


def score_series(v: pd.DataFrame, blocks) -> np.ndarray:
    ics = []
    for t, codes, q, y in blocks:
        if t not in v.index:
            ics.append(np.nan)
            continue
        x = v.loc[t].reindex(codes)
        if x.notna().mean() < 0.8:
            return np.array([])
        x = (x.rank(pct=True) - 0.5).fillna(0.0).to_numpy()
        r = x - q @ (q.T @ x)
        den = np.sqrt((r @ r) * (y @ y))
        ics.append(float(r @ y / den) if den > 0 else np.nan)
    return np.array(ics)


def t_of(ics: np.ndarray) -> float:
    ics = ics[~np.isnan(ics)]
    if len(ics) < 12 or ics.std() == 0:
        return 0.0
    return float(ics.mean() / ics.std() * np.sqrt(len(ics)))


def init_worker():
    hs, zz, union = ep.membership()
    f = ep.load_fields(union)
    idx = f["close"].index
    for k in ("open", "high", "low"):
        f[k] = ep.load_close_panel(codes=union, field=k).reindex(idx)
    G["base"] = base_panels(f)
    panels = ep.feature_panels(f, ep.member_mask(idx, f["close"].columns, hs))
    sig = ep.month_ends(idx, "2016-01-01")
    sig = sig[sig.map(lambda s: idx.get_loc(s) + 1 < len(idx))]
    lab = ep.labels(f["close"], sig)
    d = ep.long_table(panels, lab, sig, hs, zz)
    G["train"] = month_blocks(d, [t for t in sig if TRAIN[0] <= t <= TRAIN[1]])
    G["valid"] = month_blocks(d, [t for t in sig if VALID[0] <= t <= VALID[1]])


def fitness(s: str):
    try:
        t = parse(s)
        v = evaluate(t, G["base"], {})
        ics = score_series(v, G["train"])
        if len(ics) == 0:
            return s, 0.0, 0.0
        tt = t_of(ics)
        return s, tt, abs(tt) - 0.05 * size(t)
    except Exception:  # noqa: BLE001
        return s, 0.0, -99.0


def month_end_values(s: str, blocks) -> np.ndarray:
    v = evaluate(parse(s), G["base"], {})
    out = []
    for t, codes, _q, _y in blocks:
        out.append((v.loc[t].reindex(codes).rank(pct=True) - 0.5).fillna(0.0).to_numpy())
    return np.concatenate(out)


def search(workers: int):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    pop = list({to_str(rand_tree(rng, rng.choice([2, 3]))) for _ in range(POP * 2)})[:POP]
    seen: dict[str, tuple] = {}
    with mp.Pool(workers, initializer=init_worker) as pool:
        for gen in range(GENS):
            todo = [s for s in pop if s not in seen]
            for s, tt, fit in pool.imap_unordered(fitness, todo, chunksize=2):
                seen[s] = (tt, fit)
            ranked = sorted(pop, key=lambda s: seen[s][1], reverse=True)
            best = ranked[0]
            print(f"gen {gen}: evaluated {len(seen)}, best fit {seen[best][1]:.2f} t {seen[best][0]:+.2f} {best}", flush=True)
            nxt = ranked[:ELITE]
            while len(nxt) < POP:
                pick = lambda: max(rng.sample(pop, TOUR), key=lambda s: seen[s][1])
                a = parse(pick())
                r = rng.random()
                if r < 0.6:
                    b = parse(pick())
                    child = replace(a, rng.choice(nodes(a)), rng.choice(nodes(b)))
                elif r < 0.9:
                    child = replace(a, rng.choice(nodes(a)), rand_tree(rng, 2))
                else:
                    child = rng.choice(nodes(a))
                if depth(child) <= 4 and size(child) <= 15:
                    nxt.append(to_str(child))
            pop = list(dict.fromkeys(nxt))
            while len(pop) < POP:
                pop.append(to_str(rand_tree(rng, 3)))
        hof = sorted(seen.items(), key=lambda kv: kv[1][1], reverse=True)
        pd.DataFrame([(s, tt, fit) for s, (tt, fit) in hof], columns=["formula", "train_t", "fit"]).to_csv(
            OUT / "hall_of_fame.csv", index=False)
        # diversity filter on training month-end values, then validation (in one worker process)
        res = pool.apply(select_and_validate, ([(s, v[0]) for s, v in hof[:300]],))
    (OUT / "formulas.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


def select_and_validate(cands):
    chosen, vals = [], []
    for s, tt in cands:
        x = month_end_values(s, G["train"])
        if any(abs(np.corrcoef(x, y)[0, 1]) >= 0.7 for y in vals):
            continue
        chosen.append((s, tt))
        vals.append(x)
        if len(chosen) == 20:
            break
    rows = []
    for s, tt in chosen:
        vt = t_of(score_series(evaluate(parse(s), G["base"], {}), G["valid"]))
        rows.append({"formula": s, "train_t": tt, "valid_t": vt,
                     "valid_same_sign": bool(np.sign(vt) == np.sign(tt))})
    same = sorted([r for r in rows if r["valid_same_sign"]], key=lambda r: abs(r["valid_t"]), reverse=True)
    final = same[:5]
    # combined score on validation months: mean of oriented ranks
    comb = None
    for r in final:
        v = evaluate(parse(r["formula"]), G["base"], {}).rank(axis=1, pct=True) * np.sign(r["train_t"])
        comb = v if comb is None else comb + v
    comb_t = t_of(score_series(comb, G["valid"])) if comb is not None else None
    return {"top20": rows, "final": final, "combined_valid_t_selection_biased": comb_t}


def confirm():
    """Registered confirmation on W1000 (R13's universe) with the frozen formulas."""
    import r12_avoid_implementation as r12
    import r13_overnight_wide as r13
    from hermes.research.backtest.limits import limit_flags
    from r7_avoid_overlay import nw_t
    frozen = json.loads((OUT / "formulas.json").read_text(encoding="utf-8"))["final"]
    if not frozen:
        raise SystemExit("no formula survived validation: R16 FAIL without confirmation")
    hs, zz, _ = ep.membership()
    f = r13.load_all()
    close = f["close"]
    allsig = ep.month_ends(close.index, "2016-01-01")
    allsig = allsig[allsig.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    allsig = allsig[allsig <= r13.OOS_END]
    lab = ep.labels(close, allsig)
    signals = allsig[allsig >= r13.W_START]
    w, _union, _st = r13.build_w1000(f, signals, hs, zz)
    panels = ep.feature_panels(f, ep.member_mask(close.index, close.columns, hs))
    base = base_panels(f)
    vals = [(evaluate(parse(r["formula"]), base, {}), np.sign(r["train_t"])) for r in frozen]
    blocks = []
    for t in signals:
        u = w[t]
        x = pd.DataFrame({k: panels[k].loc[t].reindex(u) for k in ep.FEATURES})
        x = x.rank(pct=True) - 0.5
        sc = sum(sg * v.loc[t].reindex(u).rank(pct=True).fillna(0.5) for v, sg in vals)
        x["score"] = sc.rank(pct=True) - 0.5
        x = x.fillna(0.0)
        y = lab.loc[t].reindex(u) if t in lab.index else pd.Series(np.nan, index=u)
        lo, hi = y.quantile([0.01, 0.99])
        x["yw"], x["date"], x["code"] = y.clip(lo, hi), t, u
        blocks.append(x)
    W = pd.concat(blocks, ignore_index=True)
    co = r13.fm(W, ["score"] + ep.FEATURES)
    out = {"formulas": [r["formula"] for r in frozen], "months": len(co),
           "fm_score_mean": float(co["score"].mean()), "fm_score_nw_t": nw_t(co["score"]),
           "fm_score_t_2021_on": nw_t(co["score"][co.index >= pd.Timestamp("2021-01-01")])}
    D = r12.Data.__new__(r12.Data)
    D.close, D.dates = close, close.index
    k = (f["amount"] / f["volume"].where(f["volume"] > 0)) / ((f["open"] + f["high"] + f["low"] + close) / 4)
    D.raw = close * k.rolling(10, min_periods=1).median()
    D.val = close.ffill()
    D.last_valid = {c: close[c].last_valid_index() for c in close.columns}
    lf = limit_flags(close, f["preclose"])
    D.block_buy, D.block_sell = lf.eq(1), lf.eq(-1)
    oos = [t for t in signals if r13.OOS_START <= t <= r13.OOS_END]
    D.signals = oos
    by = {t: g.set_index("code") for t, g in W.groupby("date")}
    ew = {t: {c: 1 / len(w[t]) for c in w[t]} for t in oos}
    top = {t: {c: 1 / 200 for c in by[t]["score"].sort_values(ascending=False).index[:200]} for t in oos}
    a, b = r12.simulate(D, 100_000_000, top), r12.simulate(D, 100_000_000, ew)
    out["top200_vs_ew"] = r12.paired(a, b)
    out["verdict"] = "PASS" if (out["fm_score_mean"] > 0 and out["fm_score_nw_t"] >= 2.0) else "FAIL"
    (OUT / "confirm.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "search":
        search(int(sys.argv[2]) if len(sys.argv) > 2 else 32)
    elif sys.argv[1] == "confirm":
        confirm()

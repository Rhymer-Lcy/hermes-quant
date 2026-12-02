"""R23 (docs/research/ai_discovery_ledger.md): second genetic-programming search, for alpha that is
residual to everything already found (the 21 R2 features, the R16 formula and ON20).

Discovery universe each month-end: HS300 and CSI500 members plus W1000 (R13's universe); W2000
(ranks 1001-2000, R21) is never in a discovery cross-section. Train 2016-01..2021-12 (W1000 joins
from 2018-09), validation 2022-01..2026-10. Fitness = |t| of the monthly correlation between the
formula's rank, residualised on [1, the 21 feature ranks, the R16 score rank, the ON20 rank], and
the next-month label rank, minus 0.05 x tree size. Terminals add upper and lower shadows to R16's.
Four independent populations (seeds) of 800 for 30 generations each; their halls of fame are
pooled; a diversity filter (|corr| < 0.7 among chosen and with the R16 score and ON20) keeps 20;
the final set is those with the training sign and |validation t| >= 2 (at most 5), combined as the
mean oriented rank. The combined score is confirmed on W2000 by R21, not here.

    python scripts/research/r23_gp_residual.py [workers]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import random
import sys

import numpy as np
import pandas as pd

from hermes.paths import REPO_ROOT, RESULTS_DIR
from hermes.research.ml import eq_panel as ep

sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
import r13_overnight_wide as r13  # noqa: E402
import r16_gp_alpha as r16  # noqa: E402

assert "hermes-research" in str(REPO_ROOT)
OUT = RESULTS_DIR / "research" / "r23"
TRAIN = (pd.Timestamp("2016-01-01"), pd.Timestamp("2021-12-31"))
VALID = (pd.Timestamp("2022-01-01"), pd.Timestamp("2026-10-31"))
SEEDS = [20261211, 20261212, 20261213, 20261214]
r16.TERMS = r16.TERMS + ["ush", "lsh"]          # rand_tree reads the module-level terminal list
G: dict = {}


def base_panels(f: dict) -> dict:
    b = r16.base_panels(f)
    o, c = f["open"], f["close"]
    b["ush"] = f["high"] / np.maximum(o, c) - 1
    b["lsh"] = np.minimum(o, c) / f["low"] - 1
    return b


def r16_score(f: dict, base: dict) -> pd.DataFrame:
    frozen = json.loads((r16.OUT / "formulas.json").read_text(encoding="utf-8"))["final"]
    v = None
    for r in frozen:
        x = r16.evaluate(r16.parse(r["formula"]), base, {}).rank(axis=1, pct=True) * np.sign(r["train_t"])
        v = x if v is None else v + x
    return v


def discovery_table():
    hs, zz, _ = ep.membership()
    f = r13.load_all()
    close = f["close"]
    allsig = ep.month_ends(close.index, "2016-01-01")
    allsig = allsig[allsig.map(lambda s: close.index.get_loc(s) + 1 < len(close.index))]
    allsig = allsig[allsig <= VALID[1]]
    lab = ep.labels(close, allsig)
    w1000, _u, _st = r13.build_w1000(f, allsig[allsig >= r13.W_START], hs, zz)
    panels = ep.feature_panels(f, ep.member_mask(close.index, close.columns, hs))
    base = base_panels(f)
    panels["gp1"] = r16_score(f, base)
    panels["on20"] = base["on"].rolling(20, min_periods=15).sum()
    blocks = []
    for t in allsig:
        if t not in lab.index:
            continue
        u = sorted((hs(t) | zz(t) | set(w1000.get(t, []))) & set(close.columns))
        x = pd.DataFrame({k: v.loc[t].reindex(u) for k, v in panels.items()})
        x = (x.rank(pct=True) - 0.5).fillna(0.0)
        x["y"] = lab.loc[t].reindex(u).rank(pct=True) - 0.5
        x["date"], x["code"] = t, u
        blocks.append(x)
    return base, pd.concat(blocks, ignore_index=True)


def month_blocks(d: pd.DataFrame, months) -> list:
    out = []
    ctrl = ep.FEATURES + ["gp1", "on20"]
    for t in months:
        g = d[(d["date"] == t) & d["y"].notna()]
        if len(g) < 100:
            continue
        q, _ = np.linalg.qr(np.column_stack([np.ones(len(g)), g[ctrl].to_numpy()]))
        y = g["y"].to_numpy()
        out.append((t, g["code"].to_numpy(), q, y - y.mean()))
    return out


def init_worker():
    base, d = discovery_table()
    G["base"] = base
    months = sorted(d["date"].unique())
    G["train"] = month_blocks(d, [t for t in months if TRAIN[0] <= t <= TRAIN[1]])
    G["valid"] = month_blocks(d, [t for t in months if VALID[0] <= t <= VALID[1]])
    G["ref"] = {"gp1": d.pivot(index="date", columns="code", values="gp1"),
                "on20": d.pivot(index="date", columns="code", values="on20")}
    r16.G.update(G)                       # r16.fitness / month_end_values read r16.G


def ref_values(name: str, blocks) -> np.ndarray:
    v = G["ref"][name]
    return np.concatenate([v.loc[t].reindex(codes).fillna(0.0).to_numpy() for t, codes, _q, _y in blocks])


def evolve(pool, seed: int) -> dict:
    rng = random.Random(seed)
    pop = list({r16.to_str(r16.rand_tree(rng, rng.choice([2, 3]))) for _ in range(r16.POP * 2)})[:r16.POP]
    seen: dict = {}
    for gen in range(r16.GENS):
        todo = [s for s in pop if s not in seen]
        for s, tt, fit in pool.imap_unordered(r16.fitness, todo, chunksize=2):
            seen[s] = (tt, fit)
        ranked = sorted(pop, key=lambda s: seen[s][1], reverse=True)
        print(f"seed {seed} gen {gen}: evaluated {len(seen)}, best fit {seen[ranked[0]][1]:.2f} "
              f"t {seen[ranked[0]][0]:+.2f} {ranked[0]}", flush=True)
        nxt = ranked[:r16.ELITE]
        while len(nxt) < r16.POP:
            pick = lambda: max(rng.sample(pop, r16.TOUR), key=lambda s: seen[s][1])
            a = r16.parse(pick())
            r = rng.random()
            if r < 0.6:
                child = r16.replace(a, rng.choice(r16.nodes(a)), rng.choice(r16.nodes(r16.parse(pick()))))
            elif r < 0.9:
                child = r16.replace(a, rng.choice(r16.nodes(a)), r16.rand_tree(rng, 2))
            else:
                child = rng.choice(r16.nodes(a))
            if r16.depth(child) <= 4 and r16.size(child) <= 15:
                nxt.append(r16.to_str(child))
        pop = list(dict.fromkeys(nxt))
        while len(pop) < r16.POP:
            pop.append(r16.to_str(r16.rand_tree(rng, 3)))
    return seen


def select_and_validate(cands):
    refs = [ref_values("gp1", G["train"]), ref_values("on20", G["train"])]
    chosen, vals = [], []
    for s, tt, seed in cands:
        x = r16.month_end_values(s, G["train"])
        if any(abs(np.corrcoef(x, y)[0, 1]) >= 0.7 for y in vals + refs):
            continue
        chosen.append((s, tt, seed))
        vals.append(x)
        if len(chosen) == 20:
            break
    rows = []
    for s, tt, seed in chosen:
        vt = r16.t_of(r16.score_series(r16.evaluate(r16.parse(s), G["base"], {}), G["valid"]))
        rows.append({"formula": s, "seed": seed, "train_t": tt, "valid_t": vt,
                     "valid_pass": bool(np.sign(vt) == np.sign(tt) and abs(vt) >= 2.0)})
    final = sorted([r for r in rows if r["valid_pass"]], key=lambda r: abs(r["valid_t"]), reverse=True)[:5]
    # cross-seed rediscovery: correlation of each seed's best formula with the other seeds' bests
    return {"top20": rows, "final": final}


def main(workers: int):
    OUT.mkdir(parents=True, exist_ok=True)
    allseen = []
    with mp.Pool(workers, initializer=init_worker) as pool:
        for seed in SEEDS:
            seen = evolve(pool, seed)
            allseen += [(s, tt, fit, seed) for s, (tt, fit) in seen.items()]
        hof = pd.DataFrame(allseen, columns=["formula", "train_t", "fit", "seed"])
        hof = hof.sort_values("fit", ascending=False).drop_duplicates("formula")
        hof.to_csv(OUT / "hall_of_fame.csv", index=False)
        bests = [hof[hof["seed"] == s].iloc[0]["formula"] for s in SEEDS]
        cands = [(r.formula, r.train_t, int(r.seed)) for r in hof.head(400).itertuples()]
        res = pool.apply(select_and_validate, (cands,))
        res["seed_bests"] = bests
        res["seed_best_corr"] = pool.apply(_best_corr, (bests,))
    res["evaluated_total"] = int(len(allseen))
    res["distinct_formulas"] = int(len(hof))
    (OUT / "formulas.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


def _best_corr(bests):
    v = [r16.month_end_values(s, G["train"]) for s in bests]
    return [[round(float(np.corrcoef(a, b)[0, 1]), 3) for b in v] for a in v]


def score_series_skip(v: pd.DataFrame, blocks) -> np.ndarray:
    """r16.score_series, except that a month below 80% coverage is skipped instead of voiding the
    whole series (R23b: two validation months at 78.8% voided five of the six candidates)."""
    ics = []
    for t, codes, q, y in blocks:
        x = v.loc[t].reindex(codes) if t in v.index else pd.Series(np.nan, index=codes)
        if x.notna().mean() < 0.8:
            ics.append(np.nan)
            continue
        x = (x.rank(pct=True) - 0.5).fillna(0.0).to_numpy()
        r = x - q @ (q.T @ x)
        den = np.sqrt((r @ r) * (y @ y))
        ics.append(float(r @ y / den) if den > 0 else np.nan)
    return np.array(ics)


def revalidate():
    """R23b: the six candidates R23's diversity filter kept, revalidated with month skipping;
    selection rule otherwise unchanged (training sign, |validation t| >= 2, at most 5). The W2000
    names pulled after R23 ran are dropped from the panels, so cross-sectional ranks inside the
    formulas see the same columns as in R23."""
    w2000 = set(pd.read_parquet(r13.WIDE / "candidates_w2000.parquet")["code"])
    load = r13.load_all
    r13.load_all = lambda: {k: v.drop(columns=[c for c in v.columns if c in w2000]) for k, v in load().items()}
    init_worker()
    res = json.loads((OUT / "formulas.json").read_text(encoding="utf-8"))
    rows = []
    for r in res["top20"]:
        v = r16.evaluate(r16.parse(r["formula"]), G["base"], {})
        tr = r16.t_of(score_series_skip(v, G["train"]))
        ics = score_series_skip(v, G["valid"])
        vt = r16.t_of(ics)
        rows.append({"formula": r["formula"], "seed": r["seed"], "train_t_registered": r["train_t"],
                     "train_t_skip": tr, "valid_t_skip": vt, "valid_months_used": int(np.isfinite(ics).sum()),
                     "valid_pass": bool(np.sign(vt) == np.sign(r["train_t"]) and abs(vt) >= 2.0)})
    final = sorted([r for r in rows if r["valid_pass"]], key=lambda r: abs(r["valid_t_skip"]), reverse=True)[:5]
    out = {"candidates": rows, "final": [{"formula": r["formula"], "train_t": r["train_t_registered"]} for r in final]}
    (OUT / "formulas_r23b.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "revalidate":
        revalidate()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 32)

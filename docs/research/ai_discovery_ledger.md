# AI strategy discovery: experiment ledger (research branch `research/ai-discovery`)

Isolated from production: worktree `F:/hermes-research`, lake snapshot copied from
`F:/hermes-quant/data/parquet` on 2026-12-01 (daily lake through 2026-11-30, CB lake, PIT
memberships, intraday 1m/5m). Nothing here touches `results/paper/`, the D5 shadow, the CB
paper record or the scheduled tasks. Dates are Beijing business dates.

Each study is registered below BEFORE its first result exists. A registration fixes the
universe, the out-of-sample window, the models, the single primary candidate and the pass
criteria. Results are appended under the registration, never edited into it.

## R1. CB cross-sectional ML against frozen double-low (registered 2026-12-01)

Question: does a learned ranking of convertible bonds beat the validated double-low rule
(docs/cb_lake.md) out of sample, net of costs, with the same engine and eligibility?

- Universe at each month-end signal: the frozen double-low eligibility (traded that day,
  >= 60 prior traded days, score inputs present, 20-day median turnover above the frozen
  floors SH 5,109,363 / SZ 4,867,041). Execution at the next trading day's close, equal
  weight, 0.05% per side, terminal-value exit -- the unchanged `cb/backtest.py` engine.
- Features (all observable at the signal close): EM close, conversion premium, double-low
  score, bond premium, price / bond floor, conversion value, conversion-value momentum
  5/20/60d (the underlying stock's move, revisions included), CB close momentum 5/20/60d,
  CB and conversion-value 20d volatility, log 20d median turnover, 5d/20d turnover ratio,
  20d change in conversion premium, log age since listing, log issue size. Credit rating is
  EXCLUDED (the lake's rating is the current one, not point in time).
- Label: next-period holding return (this execution close to the next execution close,
  last-close terminal value), rank-transformed within each month.
- Training: expanding window from 2018-01, retrained every month, minimum 24 training
  months; a month enters training only when its label has fully realized before the
  signal date (purge of one month). OOS signals 2020-01-31 .. 2026-10-30 (the last signal
  with a realized next period).
- Models: M0 double-low (baseline); M1 ridge on rank-transformed features; M2 LightGBM
  regression; M3 LightGBM LambdaRank (label quintiles); M4 ensemble = mean of the M1-M3
  within-month ranks. **Primary candidate: M4.** M1-M3 are reported with Holm correction.
- Portfolio: top-20 (primary) and top-10, plus the equal-weight eligible universe.
- Pass criteria for "deserves a forward shadow" (all required, primary only):
  (a) net total return above M0 top-20 over the OOS window;
  (b) monthly excess return over M0, one-sided Newey-West t >= 2.0 (lag 3);
  (c) positive excess in at least 4 of the 7 calendar years 2020-2026;
  (d) net return over 2022-08..2024-12 not below M0's;
  (e) max drawdown not more than 5 pp worse than M0's.

### R1 result (run 2026-12-01, `scripts/research/r1_cb_ml.py`, OOS signals 2020-02-28..2026-10-30): FAIL

| top-20 | net | CAGR | maxDD | stress 22-08..24-12 | turnover/mo | NW t vs M0 | years + |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 double-low | +55.3% | +6.7% | -26.1% | +16.7% | 42% | -- | -- |
| M1 ridge | +31.6% | +4.1% | -22.0% | +26.7% | 65% | -0.86 | 2/7 |
| M2 LGBM regression | +75.2% | +8.7% | -22.0% | +9.4% | 79% | 0.41 | 3/7 |
| M3 LGBM LambdaRank | +48.0% | +6.0% | -41.1% | -6.8% | 79% | 0.03 | 4/7 |
| **M4 ensemble (primary)** | **+86.6%** | +9.7% | **-18.0%** | +16.2% | 74% | **0.76** | 5/7 |
| EW eligible universe | +55.2% | +6.7% | -23.4% | -8.4% | 10% | -- | -- |

Mean monthly rank IC: M0 0.053, M1 0.098, M2 0.100, M3 -0.024, M4 0.080. Criteria: (a) PASS,
(b) FAIL (t 0.76; Holm-adjusted one-sided p 0.90), (c) PASS 5/7, (d) FAIL (+16.2% vs +16.7%),
(e) PASS. Verdict FAIL: the higher IC does not become a significant top-20 edge.
Diagnostic (not part of the verdict): mean monthly excess by prediction decile shows the ML
gain spread over the middle of the cross-section; the top decile (M4 +0.27%, M2 +0.34%) is no
better than double-low's (+0.22% / +0.43% in its two best deciles) and the worst decile is less
extreme (M4 -0.61% vs double-low -1.11%). Double-low already captures the usable structure.
Do not tune further; a learned exclusion filter would be a new, post-hoc hypothesis.

## R2. Equity cross-sectional ML on a wide PIT universe (registered 2026-12-01)

Question: does a learned ranking, trained on the HS300 + CSI500 point-in-time cross-section with a
wide causal feature set, beat the deployed value + reversal signal in the deployed HS300 top-10
book, out of sample and net of A-share frictions? The 2026-06 attempt (5 factors, HS300 only,
36-month window) failed; this test differs in training universe, feature breadth and model set.

- Training cross-section at each month-end t: names that are HS300 or CSI500 members as of t
  (CSI500 snapshots end 2025-12-31; 2026 months use that last snapshot -- a stated limitation).
  Evaluation universe: HS300 members as of t, the deployed universe.
- Features (daily lake, observable at the close of t): 1/PE TTM, 1/PB, 1/PS TTM, 1/PCF; returns
  5/20/60/120d; 12-1 momentum; volatility 20/60/120d; max daily return 20d; skew 60d; mean
  turnover 20d, turnover std 20d, turnover ratio 5d/60d; Amihud 20d; log float cap (amount/turn);
  close / 250d high; 60d beta to the equal-weight HS300 member return. Within-month ranks.
  Industry is EXCLUDED (the lake holds only a 2026 snapshot, not point in time).
- Label: return from the execution close after t (next trading day) to the execution close
  after the next month-end, forward-adjusted closes; rank within month.
- Training: expanding window, retrained monthly, one-month purge, minimum 36 training months;
  OOS signals from 2019-01 to 2026-10.
- Models: M0 deployed signal (value 5 : reversal 1); M1 ridge; M2 LightGBM regression;
  M4 = mean within-month rank of M1 and M2 (**primary**); M5 = equal rank blend of M0 and M4
  (secondary). Holm over M1, M2, M4, M5.
- Portfolio: the production engine `signal_portfolio_backtest`, HS300 members, top-10 equal
  weight, monthly, signal at the month-end close, execution next close, default A-share costs,
  1,000,000 CNY.
- Pass criteria (primary): (a) net total return above M0 over the OOS window; (b) monthly excess
  over M0 one-sided Newey-West t >= 2.0 (lag 3); (c) positive excess in at least 5 of the 8
  calendar years 2019-2026; (d) max drawdown not more than 5 pp worse than M0's.

### R2 result (run 2026-12-01, `scripts/research/r2_equity_ml.py`, OOS signals 2019-02-28..2026-10-30): FAIL

| HS300 top-10, 1M CNY | net | CAGR | maxDD | NW t vs M0 | years + | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| M0 deployed value + reversal | +73.6% | +7.4% | -31.2% | -- | -- | -- |
| M1 ridge | +45.2% | +4.9% | -26.4% | -0.43 | 2/8 | 0.92 |
| M2 LightGBM | +124.1% | +11.0% | -34.4% | 0.65 | 4/8 | 0.83 |
| **M4 ensemble (primary)** | +78.2% | +7.7% | -36.5% | **0.10** | 2/8 | 0.92 |
| M5 = M0 + M4 rank blend | +117.1% | +10.5% | -19.5% | 0.82 | 4/8 | 0.83 |

Mean monthly rank IC inside HS300: M0 0.047, M1 0.079, M2 0.069, M4 0.079, M5 0.073. Criteria:
(a) PASS, (b) FAIL, (c) FAIL 2/8, (d) FAIL (-36.5% vs -31.2%). Verdict FAIL.

Where the IC lives (diagnostic): mean monthly excess of M4 by HS300 decile, worst to best,
-0.84 / -0.53 / +0.15 / +0.21 / +0.24 / +0.13 / +0.21 / -0.14 / +0.13 / +0.45 %. The learned
signal is mostly an AVOID signal: its strength is in the two worst deciles, the short side
that a long-only top-10 book cannot harvest -- the same shape as [the 2026-07 finding that
A-share edges sit on the short side]. Power: the monthly excess over M0 has a standard deviation
of 2.5% (M5) to 5.7% (M2); a one-sided t of 2 over these 93 months needs a mean excess of
0.52-1.18 %/month, against observed 0.04-0.35 %/month, i.e. 430 to 35,000 months of history
at the observed effect. An improvement of this size cannot be validated on the available
history, nor by a forward shadow on any practical horizon. M5's shallower drawdown is a single
path statistic (monthly correlation with M0 0.87, equal volatility) and is not evidence.

## R3. Deep sequence model on the R2 cross-section (registered 2026-12-01)

Question: does a recurrent model reading each stock's last 60 daily bars add to the tabular
features, judged exactly as R2 (same universe, label, OOS window, engine, costs, criteria)?

- Input per (month-end t, stock): a 60-day sequence of 5 daily features (return, log turnover,
  high-low range / close, close / 20d mean - 1, log traded value), each z-scored across the
  training cross-section of t day by day; plus the 21 ranked R2 features.
- Model: 2-layer GRU (hidden 64) whose last state is concatenated with the static features
  into a 2-layer MLP; MSE on the within-month rank label; Adam 1e-3, batch 1024, up to 30
  epochs with early stopping on the last 12 purged training months. Five seeds, predictions
  averaged. Refit once per calendar year on all months whose label realized before that
  year's first signal (one-month purge); OOS 2019-01..2026-10 as R2.
- Models: M6 GRU ensemble (**primary**); M7 = mean within-month rank of M6 and R2's M2
  (secondary). Same criteria (a)-(d) as R2 against M0; Holm over M6, M7.

### R3 result (run 2026-12-01 on 199, 8 V100 one OOS year each; `scripts/research/r3_gru.py`, `eval_equity.py`): FAIL

| HS300, OOS 2019-02..2026-10 (93 months) | rank IC (t) | top-10 net | maxDD | NW t vs M0 | years + |
|---|---:|---:|---:|---:|---:|
| M0 deployed | 0.047 (1.79) | +73.6% | -31.2% | -- | -- |
| M2 LightGBM (R2) | 0.069 (3.16) | +124.1% | -34.4% | 0.65 | 4/8 |
| **M6 GRU, 5 seeds (primary)** | **0.079 (3.15)** | **+35.9%** | -36.0% | -0.68 | 2/8 |
| M7 = M6 + M2 rank mean | 0.080 (3.34) | +64.1% | -35.5% | 0.00 | 2/8 |

Validation MSE per refit year sat at 0.081-0.085 against 0.0833 for a constant prediction:
the sequence model extracts little beyond the tabular ranks. Criteria (a) FAIL, (b) FAIL,
(c) FAIL, (d) PASS. Verdict FAIL. The deep model reproduces R2's shape: a statistically
significant IC (stronger than the deployed signal's) that does not survive into a 10-name
long-only book.

## R4. Kronos foundation model, zero-shot (registered 2026-12-01; EXPLORATORY by construction)

Kronos (arXiv 2508.02739; weights NeoQuasar/Kronos-small 901c26c, Kronos-base 2b55474,
Kronos-Tokenizer-base 0e01173; code shiyu-coder/Kronos 67b630e) is pretrained on K-lines
from 45 exchanges; a secondary summary of the paper places the pretraining data up to June 2024
and the exchange list includes Shanghai and Shenzhen (not verified verbatim). To keep the test
outside any plausible pretraining contamination, only signals from 2024-09-30 on are used.

- Universe: HS300 members at each month-end signal 2024-09-30 .. 2026-10-30 (26 signals).
- Input: each member's last 400 forward-adjusted daily OHLCV + amount bars to the signal close.
  Output: 22-day-ahead path, 5 samples, T 1.0, top_p 0.9, averaged. Score = predicted close at
  day 22 / predicted close at day 1 - 1 (the execution-to-execution horizon of the label).
- Candidates: K1 Kronos-small (**primary**), K2 Kronos-base. Comparators on the same months:
  M0 deployed, M2 (R2 LightGBM).
- With 26 months no deployment verdict is possible. Registered question: is K1's mean monthly
  HS300 rank IC positive with t >= 2 AND above M0's on the same months? Top-10 curves are
  reported descriptively only.

## R5. Intraday momentum on CFFEX index futures (registered 2026-12-01; EXPLORATORY, power-limited)

Hypothesis from the intraday-momentum literature (first half-hour return predicts the last
half-hour return; documented on China's index futures): on IF0, IH0, IC0, IM0 1-minute bars.

- Data: the accumulated main-continuous minute lake (IF0 from 2026-06-12, others from
  2026-07-06, through 2026-11-30; about 100-115 sessions). Only intraday returns are used, so the
  continuous contract's roll gaps (overnight) never enter a return.
- Signal: r_first = close of the 10:00 bar / open of the 09:31 bar - 1. Trade: at the close of the
  14:30 bar take a one-contract position in the direction of r_first; exit at the 15:00 close.
- Costs per round trip: open 0.23 bp + close-today 2.3 bp of notional, plus one 0.2-point tick of
  slippage on each side.
- Primary statistic: the equal-weight average over the four contracts of the daily net return;
  mean, Newey-West t (lag 3), hit rate; per-contract results and the r_last-on-r_first slope are
  secondary. Registered question: pooled mean net > 0 with t >= 2. Whatever the outcome, ~100
  sessions cannot validate a trading rule; a pass would only justify a forward registration.

### R5 result (run 2026-12-01, `scripts/research/r5_intraday_momentum.py`): FAIL, no sign of the effect

| contract | sessions | gross bp/trade | net bp/trade | NW t (net) | hit | slope r_last on r_first (t) |
|---|---:|---:|---:|---:|---:|---:|
| IF0 | 111 | -1.7 | -5.2 | -1.47 | 45% | +0.059 (0.94) |
| IH0 | 96 | -1.1 | -5.0 | -1.63 | 44% | -0.016 (-0.25) |
| IC0 | 96 | -1.3 | -4.4 | -0.90 | 42% | -0.010 (-0.15) |
| IM0 | 95 | -7.4 | -10.5 | -2.50 | 47% | -0.032 (-0.56) |
| pooled (EW of available) | 111 | -1.5 | -4.9 | -1.74 | -- | -- |

The last half-hour's standard deviation is 31-52 bp; the round-trip cost of 3.4-3.8 bp (driven
by the close-today fee) exceeds any effect the slopes could carry, and the gross edge is itself
negative in all four contracts. No forward registration is justified. The pooled minimum
detectable effect at t = 2 over these sessions is 6.0 bp per trade.

Diagnostic after R2/R3: the deployed top-10 sits at the 70th percentile of the R2 ensemble on
average, and only 0.54 of its 10 names per month (0.31 in the bottom decile) fall in the ML
bottom quintile. The learned avoid-signal and the deployed value book agree at the top, which is
why the ML gain cannot reach the 10-name book; an ML exclusion filter would bind on about half a
name a month.

## R6. Two validated books combined: HS300 value + reversal and CB double-low (registered 2026-12-01)

Question: does holding the two existing, independently validated strategies side by side cut
the equity book's systemic drawdown without giving up return? No new signal and no fitted
weight: the split is fixed a priori.

- Sleeves: (E) the deployed equity strategy, full-history backtest mode (production engine,
  HS300 PIT, top-10, monthly, default costs, 1,000,000 CNY); (C) the frozen CB double-low top-20
  (cb/backtest.py, frozen floors, 0.05% per side). Common window: monthly returns 2018-02 ..
  2026-11.
- Portfolio: 50/50, rebalanced to 50/50 at every month end (sleeve transfer cost ignored; both
  sleeves already rebalance monthly). Secondary: 70/30 and 30/70 reported, not judged.
- Registered pass: the 50/50 portfolio's Calmar (CAGR / |maxDD|) exceeds BOTH sleeves' Calmars,
  AND its max drawdown is at least 10 pp shallower than the equity sleeve's. Reported with the
  sleeves' monthly correlation and a 12-month block bootstrap (2,000 draws) of the Calmar gap
  versus the equity sleeve.

### R6 result (run 2026-12-01, `scripts/research/r6_combined_books.py`, 106 months 2018-02..2026-11): FAIL on the registered rule, informative

| month-end values (registered) | CAGR | maxDD | Calmar | vol |
|---|---:|---:|---:|---:|
| E deployed equity book | +6.8% | -26.3% | 0.26 | 19.1% |
| C CB double-low top-20 | +10.5% | -14.7% | 0.71 | 14.1% |
| **50/50** | +9.0% | -15.0% | 0.60 | 14.0% |
| 70/30 (E/C) | +8.2% | -16.1% | 0.51 | 15.6% |
| 30/70 (E/C) | +9.7% | -13.9% | 0.70 | 13.3% |

Monthly correlation E/C 0.41. Criteria: Calmar above both sleeves FAIL (0.60 vs C's 0.71);
drawdown at least 10 pp shallower than E PASS (-15.0% vs -26.3%). Block bootstrap of the Calmar
gap 50/50 minus E: median +0.54, 5% quantile +0.02, P(gap <= 0) = 4.2%.
Supplement on daily values (not the registered measure): maxDD E -31.2%, C -26.1%, 50/50
-21.6%; Calmar 0.22 / 0.40 / 0.42 -- the combination beats both on Calmar daily, and its
drawdown is 9.6 pp shallower than E's, just short of 10.
Reading: no new alpha, but the strongest result of the cycle. Over 2018-2026 the CB double-low
book alone dominated the deployed equity book (higher CAGR, shallower drawdown), and any mix
with it roughly halves the equity book's drawdown. Yearly, the two books offset in 2020-2023
and 2026 (E -11.8/-8.3/+12.0/+5.5/+9.2%, C +20.9/+26.8/-8.0/-4.1/-12.5%). Caveats: one window of
9 years; the CB backtest's known optimistic biases (forced-call notice periods, limit-locked
closes treated as fillable, no coupons) and its regime concentration (docs/cb_lake.md); the CB
forward record is -8.6% since 2026-07-10. This is an allocation question for the owner, not a
validated improvement to either book.

### R4 result (run 2026-12-01 on 199; 26 signals 2024-09-30..2026-10-30, ~298 names each): FAIL

| HS300, same 26 months | rank IC (t) | top-10 net | maxDD |
|---|---:|---:|---:|
| **K1 Kronos-small (primary)** | **+0.009 (0.20)** | -19.4% | -41.2% |
| K2 Kronos-base | +0.016 (0.34) | -20.8% | -39.7% |
| M2 LightGBM (R2) | +0.059 (1.08) | +22.3% | -31.9% |
| M0 deployed | +0.077 (1.30) | +14.1% | -16.7% |

Registered question (K1 IC > 0 with t >= 2 and above M0): FAIL on both parts. Zero-shot
month-ahead paths from the K-line foundation model carry no cross-sectional information here,
at either size. Compute: Kronos-small ~30 s per month per V100 for 300 names x 5 samples;
Kronos-base needs batches of <= 60 series (x5 samples) to fit 32 GB, ~10 min per month.

## Cycle summary (2026-12-01)

Ranking of directions by evidence, best first:
1. Allocation across the two validated books (R6): the only result with a structural reason
   and a bootstrap that clears zero (Calmar gap vs equity alone, P <= 0 = 4%); it is an owner's
   allocation decision about existing books, not a new alpha, and the CB side carries known
   optimistic backtest biases.
2. Learned cross-sectional rankers (R1 CB, R2 tabular, R3 GRU): real and significant IC gains
   (equity 0.047 -> 0.079; CB 0.053 -> 0.08-0.10), but the gain sits in the avoid deciles and
   the long-only top-N books cannot harvest it; the effect sizes are far below what the
   history can validate. Not deployable; do not tune further.
3. Foundation-model zero-shot (R4) and intraday momentum (R5): no signal.
Not pursued, with reasons: RL / contextual allocation (2 sleeves x 106 months is too little to
fit a policy without overfitting); symbolic-regression or GP alpha mining (it would mine the same
short-side structure R2 found, now with a large multiple-testing burden); Qlib / RD-Agent (they
automate the R2 pipeline on the same data and would face the same long-only ceiling).

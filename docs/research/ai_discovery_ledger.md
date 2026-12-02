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

# Cycle 2 (2026-12-01 onward)

## R7. Where an avoid-signal pays: exclusion overlay on a broad book (registered 2026-12-01)

Mechanism question from R2: the learned signal's information sits in the worst deciles, which a
10-name long-only book never holds. A broad book that simply drops the predicted-worst names is
where such a signal should earn, and its excess over the broad baseline has a far smaller
tracking error, so it is far better powered.

- Universe and dates: HS300 members as of each month end, OOS signals 2019-02-28..2026-10-30
  (R2's out-of-sample predictions, unchanged). Production engine, monthly, default costs,
  100,000,000 CNY so integer lots do not distort a ~240-name book (a research measure of signal
  value, not a retail book).
- Baseline B: equal weight across all members. Overlay O4: equal weight across members excluding
  the worst 20% by R2's M4 (top 240 of ~300). Secondary O8: the same exclusion by a new downside
  classifier M8 (LightGBM, binary target = next-period return in the month's worst quintile of the
  HS300 + CSI500 training cross-section; R2's features, walk-forward and purge).
- **Primary: O4 vs B.** Pass: monthly excess one-sided Newey-West t >= 2.0 (lag 3), net excess
  total > 0, positive excess in >= 5 of 8 calendar years. Holm over O4, O8.
- Descriptive only (no verdict): top-N curves for M0 and M4 at N = 10, 30, 50, 100 (the breadth
  explanation for R2), and how often a veto of M8's worst quintile would bind on the deployed
  top-10.

## R9. Shenwan level-1 industry rotation (registered 2026-12-01)

New information for Hermes: allocation across industries instead of stocks. Long-only and
implementable with industry ETFs, so it does not need the short side R2 found.

- Data: the 31 Shenwan level-1 PRICE indices (AKShare `index_hist_sw`, refreshed into the research
  worktree 2026-12-01; 23 indices from 2000, 5 added 2014, 3 added 2021, each enters the universe
  when its series starts) and the HS300 close. Price indices omit dividends (a bias against
  high-yield industries, ~0.2-0.4%/month at most).
- Signals at each month-end close; execution and label from the next trading day's close to the
  next execution close; cost 0.10% per side on traded weight (ETF commission + spread proxy).
- Features (per industry, ranked within month): returns 1/3/6 months, 12-1 momentum, 20d and 60d
  volatility, 3-month return relative to HS300, 6-month max drawdown, close / 250d high, 60d
  skew.
- Models, walk-forward expanding from 2001, retrained monthly, one-month purge, OOS signals
  2008-01..2026-10: I1 ridge, I2 LightGBM (small: 100 trees, 7 leaves), **I3 = mean rank of I1, I2
  (primary)**. Simple comparators judged with the same machinery: S1 12-1 momentum, S2 1-month
  reversal. Benchmark: equal weight across all available industries.
- Portfolio: top-5 industries equal weight, monthly.
- Pass (primary I3): net excess over the EW benchmark with one-sided Newey-West t >= 2.0 (lag 3);
  net total above both S1 and S2; positive excess in >= 60% of calendar years 2008-2026. Holm over
  I1, I2, I3, S1, S2.

### R7 result (run 2026-12-01 on 199, `scripts/research/r7_avoid_overlay.py`): PASS on its registered rule -- read the caveat

> **Withdrawn 2026-12-01 by the R7c erratum below: the baseline was ~75% invested; corrected, this study FAILS (t 1.72).**

| HS300 broad book, 100M CNY, OOS 2019-02..2026-10 | net | CAGR | maxDD | excess/yr | TE/yr | NW t | years + | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B equal weight, all members (~300) | +28.0% | +3.2% | -25.9% | -- | -- | -- | -- | -- |
| **O4 drop M4's worst 20% (primary)** | **+58.0%** | +6.1% | -25.4% | **+3.21%** | 4.64% | **2.41** | **7/8** | **0.016** |
| O8 drop M8's worst 20% (downside classifier) | +37.6% | +4.2% | -27.2% | +1.48% | 5.39% | 1.03 | 5/8 | 0.151 |

O4 yearly excess 2019..2026: +3.4, +10.5, +4.3, -0.9, +0.6, +5.3, +0.6, +1.0 %.
CAVEAT: R7 was registered after R2's decile diagnostic, which used the SAME HS300 out-of-sample
months and showed the worst deciles losing. O4's pass is therefore the economic translation (PIT,
engine, costs) of an already-seen pattern, NOT independent confirmation. The asymmetric downside
target (M8) did worse than the plain ranking (M4).
Breadth curve (descriptive, 10M CNY): M4 minus M0 at top-10 / 30 / 50 / 100 has NW t 0.19 /
0.77 / 0.61 / 0.43 (net M4 vs M0: +84.7 vs +74.4, +93.3 vs +52.4, +75.2 vs +45.5, +54.9 vs
+40.9 %), so concentrating the book does not unlock the signal; dropping the worst names from a
broad book does. A veto of M8's worst quintile would bind on 0.58 of the deployed 10 names a month.

## R7b. Held-out confirmation on CSI500 (registered 2026-12-01, before any CSI500 result)

The R2 model scored CSI500 members every month, but no diagnostic or test has looked at them.
Same rule as R7 applied to the CSI500 cross-section: baseline equal weight across CSI500 members
as of each month end (CSI500 snapshots end 2025-12-31; 2026 months use that snapshot), overlay
drops M4's worst 20% of those members; production engine with the price-limit no-fill panel ON
(mid caps hit limits), default costs, 100M CNY, OOS 2019-02..2026-10. Pass: one-sided NW t >= 2.0,
excess total > 0, positive in >= 5 of 8 years. Not independent in time (same months as R7), so a
pass confirms the cross-sectional mechanism, not its persistence.

### R9 result (run 2026-12-01, `scripts/research/r9_industry_rotation.py`, 223 months 2008-01..2026-09): FAIL

| top-5 industries, 0.10%/side | CAGR | maxDD | excess/yr vs EW | NW t | mean IC | years + |
|---|---:|---:|---:|---:|---:|---:|
| EW all industries (benchmark) | +1.9% | -68.5% | -- | -- | -- | -- |
| I1 ridge | +2.3% | -67.3% | +0.56% | 0.25 | 0.032 | 8/19 |
| I2 LightGBM | +2.0% | -67.4% | +0.12% | 0.07 | 0.051 | 11/19 |
| **I3 ensemble (primary)** | +2.9% | -66.7% | **+1.01%** | **0.54** | 0.047 | 11/19 |
| S1 12-1 momentum | +2.0% | -68.7% | +0.27% | 0.11 | 0.043 | 8/19 |
| S2 1-month reversal | -1.3% | -70.5% | -2.99% | -1.38 | -0.005 | 7/19 |

All Holm p = 1.0. Criteria: t FAIL, net above S1/S2 PASS, years 11/19 = 58% FAIL. Industry
rotation on price indices carries no exploitable monthly edge here (the price-index CAGRs
understate total return by the omitted dividends, uniformly enough not to change the ranking).

## R8. Equity + CB allocation: robustness as a separate objective (registered 2026-12-01)

R6's verdict (FAIL) stands. R8 asks a different, pre-declared question: is the drawdown benefit of
holding the CB book beside the equity book robust to the CB backtest's known optimism, realistic
transfer costs, rebalancing rules and regime? Daily values throughout.

- Inputs: the R6 daily curves (E deployed equity full-history engine at 1M CNY; C frozen double-low
  top-20), 2018-02-01..2026-11-30.
- Variants: weights 30/70, 50/50, 70/30 (E/C); rebalancing monthly or only when a sleeve drifts
  more than 10 pp from target; transfer cost on the moved amount 0.15% (equity sale with stamp
  tax plus CB purchase); CB haircuts of 0, 1, 2, 3 %/yr (forced-call notice losses, limit-locked
  fills, crude credit stress), plus C with doubled costs.
- Pre-declared robustness rule for 50/50: under the 2%/yr haircut with doubled CB costs and
  transfer costs, daily max drawdown at least 5 pp shallower than E AND daily Calmar not below E's.
  Also reported: drawdown episodes, by-year returns, and the 36-month rolling correlation.
- Forward observation (no verdict): a read-only ledger combining the official D1 1M-tier curve and
  the official CB paper curve 50/50 from the CB inception (2026-07-10), written only under the
  research worktree.

### R7b result (run 2026-12-01 on 199, `scripts/research/r7b_csi500_holdout.py`): PASS

> **Withdrawn 2026-12-01 by the R7c erratum below: the baseline was ~83% invested; corrected, this study FAILS (t 1.43).**

| CSI500 broad book, limit no-fill ON, 100M CNY | net | maxDD | names | excess/yr | TE/yr | NW t | years + |
|---|---:|---:|---:|---:|---:|---:|---:|
| B equal weight, all members | +54.9% | -27.3% | 464 | -- | -- | -- | -- |
| **O4 drop M4's worst 20%** | +77.5% | -29.0% | 377 | **+2.16%** | 3.14% | **2.15** | **6/8** |

Yearly excess 2019..2026: +2.5, +5.1, +5.6, +0.2, -0.0, +3.7, +1.6, -1.9 %. The avoid-signal's
economic value replicates on a cross-section no diagnostic had touched, with price limits
modelled. Same months as R7, so this confirms the cross-sectional mechanism, not persistence.
Combined reading of R2 + R7 + R7b: the learned model is a validated NEGATIVE-alpha (avoid)
signal worth roughly +2 to +3 %/yr of excess on an equal-weight broad book, and worth nothing
measurable in a 10-name book. Practical limit: it needs a book of hundreds of names (an
enhanced-index structure); at the Hermes tiers (<= 5M CNY) integer lots make a 240-400 name
book infeasible. Forward detection: at TE 3-5% and +2-3%/yr, a forward t of 2 needs roughly
6-10 years.

### R8 result (run 2026-12-01, `scripts/research/r8_allocation_robustness.py`): ROBUST under the pre-declared rule

| daily values, 2018-02..2026-11 | CAGR | maxDD | Calmar |
|---|---:|---:|---:|
| E equity alone | +6.8% | -31.2% | 0.22 |
| C CB alone | +10.5% | -26.1% | 0.40 |
| 50/50 monthly, no haircut | +9.0% | -21.6% | 0.42 |
| 50/50 band rebalance, no haircut | +9.4% | -21.5% | 0.44 |
| **50/50 monthly, CB -2%/yr, CB costs x2, transfer 0.15% (rule case)** | +7.7% | -22.2% | 0.34 |
| 50/50 monthly, CB -3%/yr, CB costs x2 | +7.1% | -22.5% | 0.32 |
| 30/70 monthly, no haircut | +9.7% | -20.6% | 0.47 |
| 70/30 monthly, no haircut | +8.2% | -24.1% | 0.34 |

Rule: drawdown >= 5 pp shallower than E (9.0 pp) PASS; Calmar not below E PASS. 36-month
rolling monthly correlation 0.24..0.59 (last 0.27). Band rebalancing (only on a 10 pp drift)
matches monthly at lower turnover. Capital: the equity book is faithful from about 50k and the
CB book needs about 30k, so a 50/50 book needs about 100k CNY or more.
Forward observation (read-only from the official 1M-tier and CB paper curves, 2026-07-10..11-30,
96 days; `results/research/r8/forward_observation.csv`): E +10.3%, C -10.2%, 50/50 -0.3%;
max drawdown E -8.1%, C -12.1%, 50/50 -8.5%. Four months say nothing either way, but the
forward period so far runs against the CB sleeve.

## R10. Offline RL for cost-aware exposure, pooled across 32 index series (registered 2026-12-01)

Question: can a learned sequential policy, trained offline on many assets' histories, size a
long-only exposure better than the classical rules? Position carries over (switching costs), so
the problem is sequential rather than one-step prediction.

- Data: daily closes of the 31 Shenwan level-1 indices and HS300 (price indices), 2000..2026-11;
  training pools all series (about 200,000 asset-days).
- MDP: action = exposure in {0, 0.5, 1} held over the next day; reward = a_t * r_{t+1}
  - 0.0005 * |a_t - a_{t-1}| (ETF commission + spread proxy). State = causal features (returns
  1/5/20/60d, volatility 20/60d, close / 50d and / 200d moving average, drawdown from the 250d
  high) plus the previous exposure.
- Agent P1 (**primary**): fitted Q iteration with LightGBM, gamma 0.9, 8 iterations; greedy
  policy. Comparators: P2 myopic (one-step Q, gamma 0); buy-and-hold; R1 200-day moving-average
  trend (exposure 1 above, 0 below); R2 volatility targeting (exposure = min(1, 15% / realized
  60d annualized vol), rounded to {0, 0.5, 1}).
- Walk-forward: refit at each year start 2010..2026 on all data before that year; evaluate the
  year on every series.
- Primary statistic: on HS300 out of sample 2010-01..2026-11, daily Sharpe of P1 minus the best
  of R1/R2 (chosen by full-period Sharpe, i.e. the comparator gets the benefit of hindsight);
  pass if the 21-day block-bootstrap (2,000 draws) one-sided p < 0.05 AND P1's max drawdown is
  shallower than buy-and-hold's. Secondary: the same Sharpe gap averaged over the 31 industry
  series (descriptive; series share common shocks, so not an independent count).

## R11. Overnight vs intraday return decomposition (registered 2026-12-01)

New information: R1-R10 never split the daily return. Literature (overnight/intraday "tug of
war"): stocks whose gains come overnight tend to underperform. Opens are in the lake.

- Cross-section: HS300 + CSI500 members at each month end, 2016-01..2026-10 (as R2).
- Factors at month-end t (forward-adjusted open/close; overnight = open_d / close_{d-1} - 1,
  intraday = close_d / open_d - 1): ON20 = sum of overnight returns over 20 days, ID20 = sum of
  intraday returns over 20 days, TOW = rank(ID20) - rank(ON20).
- Label: R2's next-period return (execution close to execution close).
- **Primary: monthly rank IC of ON20, expected NEGATIVE; pass if mean IC < 0 with Newey-West
  t <= -2.0 (lag 3).** Secondary: ID20, TOW, and ON20's IC after controlling for R2's 20-day return
  (cross-sectional residual), with decile spreads to locate the effect (long or short side).
- Portfolio translation (descriptive): the R7b-style overlay on CSI500 (drop the worst 20% by
  -ON20) and an HS300 top-10 by TOW, both through the production engine.

### R11 result (run 2026-12-01, `scripts/research/r11_overnight_intraday.py`, 129 months 2016-01..2026-09): FAIL on the registered sign -- a reversed, post-hoc lead

| factor (HS300 + CSI500 members) | mean rank IC | NW t |
|---|---:|---:|
| **ON20 (primary, expected < 0)** | **+0.021** | **+2.65** |
| ID20 | -0.040 | -2.75 |
| TOW = rank(ID20) - rank(ON20) | -0.037 | -3.44 |
| ON20 residual on 20d return | +0.031 | +3.83 |
| R20 (20d return, reference) | -0.028 | -1.92 |

The registered direction is wrong: in this market the decomposition runs OPPOSITE to the US
"tug of war" -- overnight gains predict HIGHER returns and intraday gains LOWER ones, and the
overnight component carries information beyond plain 20-day reversal (residual t +3.83). A
plausible mechanism is T+1 settlement (overnight moves are informed repricing; intraday moves
include same-day speculative flow that reverses), but that is a hypothesis. Decile pattern of
-ON20 (excess %/month): +0.11 ... +0.03, -0.24, -0.56 -- again concentrated in the avoid tail
(names with the most negative overnight drift). The registered-sign portfolio translations
are, as expected, useless (CSI500 overlay t 0.28; HS300 top-10 by TOW -62.6%).
Status: EXPLORATORY LEAD ONLY. It was seen, not predicted; confirming it needs data this cycle
has not touched (a forward period, or a universe outside HS300/CSI500, e.g. CSI1000 names
pulled into a new lake). Re-registered in that form, the natural test is the R7b overlay with
ON20 and ID20 added to the R2 feature set.

### R10 result (run 2026-12-01 on 199, `scripts/research/r10_offline_rl.py`, HS300 2010-01..2026-11 OOS): FAIL

| HS300 price index, daily, 0.05% per unit switch | Sharpe | CAGR | maxDD |
|---|---:|---:|---:|
| BH buy and hold | 0.15 | +0.9% | -46.7% |
| R1 200-day trend (best rule, hindsight) | 0.17 | +1.5% | -33.4% |
| R2 vol targeting 15% | 0.15 | +1.1% | -46.0% |
| **P1 fitted Q iteration, gamma 0.9 (primary)** | **0.21** | +1.9% | -29.6% |
| P2 myopic one-step Q | 0.25 | +2.4% | -30.6% |

Sharpe gap P1 - R1 = +0.03, block-bootstrap P(gap <= 0) = 0.46: FAIL (the drawdown clause
passes, but the trend rule gets the same cut). Across the 31 industry series (descriptive;
common shocks) P1 beats the better rule on 68% with a mean Sharpe gap of +0.14, and beats
buy-and-hold by +0.20. The sequential part adds nothing: the myopic agent (gamma 0) is at least
as good, so this is a cost-aware one-step timing classifier, not a demonstration of RL value.
Pooling 32 series gave the agent ~200,000 transitions, which removes the "too little data" excuse
and leaves the plain answer: daily price features carry little timing information beyond trend.

## Cycle 2 summary (2026-12-01)

1. **R7 + R7b: the learned model is a validated avoid-signal.** Dropping its predicted-worst 20%
   from an equal-weight broad book earned +3.2%/yr on HS300 (t 2.41, Holm p 0.016) and, held out,
   +2.2%/yr on CSI500 with price limits modelled (t 2.15). This explains R2: the information is
   real but lives where a 10-name book never goes. Only an enhanced-index structure with
   hundreds of names can use it, which the Hermes capital tiers cannot hold faithfully.
   Candidate for an independent forward shadow (read-only, research tree), with the stated
   limitation that forward detection needs years.
2. **R8: the equity + CB allocation is robust to the CB backtest's optimism** (CB -2%/yr, double
   costs, transfer costs: drawdown -22% vs -31%, Calmar 0.34 vs 0.22). An owner allocation
   decision; forward observation so far (4 months) runs against the CB sleeve.
3. **R11: reversed overnight/intraday effect** (overnight gains predict higher, intraday gains
   lower returns; residual t 3.8) -- seen, not predicted; needs new data to confirm.
4. **R9 industry rotation, R10 offline RL: no edge.**

## Cycle 3 (registered from 2026-12-01)

### R12 registration (2026-12-01, before any run): implementable avoid enhancement on HS300

Question: can the R7 avoid signal (R2 model M4, HS300 worst 20% by prediction) be held in a book
that a real account can buy, and what does it keep at each capital? Same OOS months as R7
(signals 2019-02..2026-10), so this is an implementation study of an already-tested signal, not
independent confirmation; R7b and a forward shadow are the independent evidence.

Simulator (`scripts/research/r12_avoid_implementation.py`): signal at month-end, fill at the next
close; lots of 100 shares sized on an estimated RAW price (forward-adjusted close times the
10-day median of VWAP/typical-price, since VWAP from amount/volume is unadjusted); commission
2.5 bp with a 5 CNY minimum per order; transfer 0.1 bp; stamp tax 10 bp before 2023-08-28 and
5 bp after; slippage 5 bp; limit-up blocks buys and limit-down blocks sells; an order on a
continuing holding is skipped when it changes less than 20% of the target; ended series are
force-sold at the last price. Valued on forward-adjusted closes (dividends reinvested).

Constructions, each with and without the M4 exclusion: EW (equal weight of all members), CW
(free-float cap weight, 20-day mean of amount/turn), S20/S30/S50/S100 (sector-stratified sparse:
CSRC sectors, manufacturing split by two-digit code; slots by largest remainder of N times the
sector's cap weight; the largest non-excluded names in each sector, cap-weighted inside the
sector, sector weights as in the index). Capitals 10k, 30k, 50k, 100k, 500k, 1M, 5M, 20M, 100M.
Sector codes are the 2026-07 CSRC snapshot (not point in time; stated limitation).

- Primary: S50 at 1M, paired monthly excess (avoid minus plain): mean > 0 and Newey-West t >= 2.
- Secondary (Holm over four): S20 at 100k, S30 at 500k, S100 at 5M, CW at 100M.
- Incremental value: EW at 100M; regress the M4 book's monthly excess over EW on the excess of a
  composite simple-rule exclusion (mean rank of high vol20, high turn20, high maxret20, high r20,
  low EP; worst 20% dropped). PASS if the intercept has NW t >= 2.
- Descriptive: each simple rule alone; the avoid set's month-to-month overlap; the plain books'
  weight inside the avoid set (how much the exclusion can bind); all books against CW at 100M as
  the replica benchmark; the capital frontier table.

### R7c erratum (2026-12-01): the R7 and R7b PASS verdicts are withdrawn

Found while R12 re-simulated the same books with an independent simulator (+2.06%/yr where R7
printed +3.21%). The engine sizes a book's gross exposure as len(top)/n_hold. R7 ran its HS300
equal-weight baseline with n_hold=400 against about 300 members, so the baseline was ~75%
invested; R7b ran its CSI500 baseline with n_hold=600 against about 500 members (~83%). The
exclusion books (n_hold 240 / 400) were fully invested, so part of each "excess" was simply more
equity exposure in a rising sample. The R11 CSI500 overlay (descriptive only) had the same flaw.

`scripts/research/r7c_rerun_full_exposure.py` re-ran both registered scripts unchanged except for
baseline n_hold = 300 / 500 (baselines then held 299.7 / 464.5 names on average, books 239.7 /
377.3):

| study | registered excess, t | corrected excess/yr | TE | NW t | years > 0 | registered verdict |
|---|---|---:|---:|---:|---:|---|
| R7 HS300 O4 | +3.21%, 2.41 | +2.02% | 3.72% | 1.72 | 7/8 | **FAIL** (t < 2) |
| R7 HS300 O8 | | +0.30% | | 0.24 | | FAIL |
| R7b CSI500, limit no-fill | +2.16%, 2.15 | +0.93% | 2.14% | 1.43 | 6/8 | **FAIL** |

After regressing out the baseline return (beta 0.92 on HS300, 0.96 on CSI500; NOT registered,
descriptive) the alphas are +2.43%/yr (t 2.34) and +1.24%/yr (t 1.98). So the exclusion books
carry slightly less market exposure and a positive but not significant return edge. The cycle 2
summary's item 1 ("a validated avoid-signal") no longer holds: the M4 bottom-quintile information
is real as a ranking statistic (R2 deciles) but has not been shown to pay in an investable book.
R12 below, which was built fully invested from the start, agrees (+2.06%/yr, t 1.77, at 100M).

### R12 result (run 2026-12-01 locally, `scripts/research/r12_avoid_implementation.py`): FAIL

Primary, S50 at 1M: paired excess -0.20%/yr, t -0.27. Incremental value of M4 over the
simple-rule composite: alpha +1.75%/yr, t 1.96 (beta 0.55, correlation 0.74): FAIL by a hair.
Secondary Holm p: CW at 100M 0.97, all sparse books 1.00.

Paired excess of the avoid book over the same construction without exclusion, %/yr (NW t):

| book | 10k | 50k | 100k | 500k | 1M | 5M | 100M |
|---|---:|---:|---:|---:|---:|---:|---:|
| EW (~300 / 240 names) | 0.00 | -0.05 (-1.1) | +0.35 (2.0) | +1.33 (2.6) | +1.74 (2.7) | +2.08 (2.6) | +2.06 (1.8) |
| CW (cap weight) | 0.00 | +0.42 (2.4) | +0.23 (1.6) | +0.45 (1.4) | +0.38 (1.1) | +0.53 (0.8) | +0.76 (0.7) |
| S20 sector-stratified | +0.01 | -0.59 | -1.15 | -0.98 | -1.68 (-1.3) | -1.06 | -1.04 |
| S50 | +0.02 | -0.09 | -0.31 | -0.36 | -0.20 (-0.3) | -0.22 | -0.12 |
| S100 | -0.03 | -0.10 | -0.36 (-1.8) | -0.23 | +0.26 (0.5) | +0.20 | -0.03 |

Why it fails where it is implementable: the exclusion barely binds in any cap-weighted book. The
plain books hold only 3.1% (S20), 3.7% (S30), 4.7% (S50), 6.6% (S100) and 9.9% (CW) of their
weight in the avoid set; the model's worst quintile is mostly the small end of HS300, and among
the large names it does pick, it shows no underperformance. Only equal weight puts 20% of the
book in the avoid set, and equal weight over 240-300 names is faithful only from about 5M (plain
EW CAGR 0.2% at 100k, 2.2% at 500k, 3.2% at 1M, 3.9% at 5M, 3.7% at 100M: below ~5M most lots
are unaffordable and the book sits in cash). Between 500k and 1M the EW paired t-values (2.6-2.7)
again mix in an investment-fraction difference (the 240-name book fills more slots than the
300-name one), so they are not evidence either. The avoid set turns over fast (56% of names kept
month to month).

Simple rules alone (EW at 100M, worst 20% removed): high turn20 +0.67%/yr (t 0.46), high maxret20
+0.69% (0.55), high r20 +0.66% (0.52), high vol20 +0.02%, low EP -0.36%, composite +0.55% (0.37);
M4 +2.06% (1.77). M4 is the best exclusion but nothing here is significant.

Capital-feasibility frontier: no construction tested converts the signal into significant net
value at any capital from 10k to 100M. Against the cap-weighted replica at 100M, the sparse books
track at 2.9-5.6% TE (S100 2.9%, S50 4.0%, S20 5.6%), the cost of sparsity with or without the
signal.

### R15 registration (2026-12-01, before any run): the stock leads its convertible bond

Mechanism: stocks trade T+1 and are watched more; CBs trade T+0 and are thinner, so news reaching
the stock (parity) may reach the CB late. No earlier study here looked at daily CB/parity
dynamics. Data: the CB lake (daily OHLC, conversion value), 2018-01..2026-11.
At the close of t: lag = beta x parity return - CB return, beta = 60-day rolling slope of CB on
parity returns through t-1, clipped to [0, 1.5]; parity moves beyond 20.5% (conversion-price
resets) dropped. Eligible: close 80-200, traded on t and t+1, conversion premium known, at least
20 days listed, at least 60 eligible names that day. Book: the 20 largest lags, bought at the
open of t+1, sold at the close of t+1. Costs 10 bp per day (5 bp per side, the CB paper line's
figure). Benchmark: equal weight of all eligible CBs, same window.
- Primary: mean daily (book - benchmark - 10 bp) > 0 with Newey-West t (5 lags) >= 2, and
  positive in both halves (2018-2021, 2022-2026-11).
- Descriptive: absolute net intraday return, lag deciles, yearly means.
`scripts/research/r15_cb_parity_leadlag.py`.

### R15 result (run 2026-12-01 locally): FAIL

2,047 days, median 323 eligible CBs. Book minus equal weight, open to close of t+1: gross -2.6 bp
per day, net of 10 bp -12.6 bp (NW t -7.3); 2018-2021 -14.4 bp, 2022-2026 -11.2 bp; every year
negative. Absolute net -13.2 bp per day (-29% a year). Lag deciles (excess, bp, lowest lag first):
-12.1, -0.1, +2.0, +2.4, +2.0, +1.7, +1.9, +2.4, +0.7, -0.7. The largest-lag CBs do not catch up
inside the next session; any catch-up must happen in the opening gap, which a buyer at the open
cannot collect. The other tail is the one with a pattern: CBs that ran ahead of their parity
lose 12 bp over the next session (descriptive, not registered; too small to trade at 10 bp per
day, at most an entry-timing hint for the CB line). Closed. (A pandas call was fixed before the
first complete run; no result had been produced.)

### R14 (2026-12-01): 50/50 forward-observation record, inception, and CB execution robustness

Owner-authorised, research tree only, read-only on both official ledgers
(`F:/hermes-quant/results/paper/curve_1000000.parquet`, `cb_curve.parquet`).
`scripts/research/r14_forward_records.py` regenerates `results/research/forward/combined_5050.csv`
from the two official curves on every run (no scheduled task): 50/50, reset on each month's first
trading day, 0.15% on the moved amount. **Inception 2026-12-01**: rows dated on or before it are
historical reconstruction (2026-07-10..2026-11-30 at inception: E +10.3%, C -10.2%, 50/50 -0.3%);
rows after it are prospective. The rule is frozen by this commit; changing it ends the record.
This record cannot confirm or reject R6/R8 (both verdicts stand); at its current length it says
nothing about a drawdown benefit, which shows up only in equity bear markets.

The R7 forward shadow, also authorised, is not started: after the R7c erratum the signal has not
been shown to pay in an investable book, and its expected edge (~2%/yr at ~3.7% TE) would need well
over a decade of forward months to detect.

CB execution robustness inside the R8 allocation (descriptive, 2018-02..2026-11, daily values;
equity sleeve CAGR +6.8%, maxDD -31.2%, Calmar 0.22):

| CB sleeve fill | CB CAGR | CB maxDD | 50/50 CAGR | 50/50 maxDD | 50/50 Calmar | with CB -2%/yr |
|---|---:|---:|---:|---:|---:|---:|
| T+1 close, 5 bp | +10.5% | -26.1% | +9.0% | -21.6% | 0.42 | 0.36 |
| T+2 close, 5 bp | +9.0% | -27.2% | +8.3% | -21.4% | 0.39 | 0.33 |
| T+1 close, 15 bp | +9.4% | -26.4% | +8.5% | -21.8% | 0.39 | 0.33 |
| T+2 close, 15 bp | +7.9% | -27.5% | +7.7% | -21.6% | 0.36 | 0.30 |

One day of execution delay costs the CB sleeve ~1.5%/yr, as much as tripling its costs; the
drawdown benefit of the 50/50 book survives every variant. Capital (lot arithmetic, not
simulated): a CB lot is 10 bonds (~1,100-1,300 CNY), so a 20-name CB sleeve needs ~26k just to
hold one lot per name and ~250k to keep lot rounding within ~10% per name; the equity sleeve's
own knee is 30-50k. A 50/50 book is therefore workable from ~100k and faithful from ~500k.

### R13 registration (2026-12-01, before the new universe is opened): W1000 confirmation of R11's reversed direction and of the R2 model

R11's FAIL verdict stands. The direction it found after the fact (overnight gains predict higher,
intraday gains lower next-month returns) is registered here as a new hypothesis, H13, on data no
study has used. Literature read: Bai, Wu and Ke (2020, 财经研究 46(4)), A-shares 2000-2016: same-period
overnight and intraday momentum, strong cross-period reversal attributed to the T+1 rule (the
close embeds a sell-next-open option, so high-risk names close high and gap down); past overnight
winners are larger, less volatile and less traded. Hence controls for size, volatility and
turnover are mandatory. (The JFM and SSRN papers named in the brief could not be fetched.)

Universe W1000 (`scripts/research/r13_overnight_wide.py`): a point-in-time CSI1000-like set built
from every SH/SZ A-share, delisted names included. At each month-end from 2018-09 to 2026-10:
a bar that day, not ST (BaoStock flag for union names; for the rest an ST proxy: main board,
every daily move within 5.2% over 60 sessions with at least two touches of ~5%), listed at least
365 days, NOT an HS300 or CSI500 member that day; the 1000 largest by 250-day mean free-float cap.
Data for non-union names: a new lake `data/wide/` from Tencent klines and Eastmoney valuation
history (`scripts/research/r13_build_wide_lake.py`; vendor check on ten union names: turnover,
PE and float-cap ratios to BaoStock 1.000 at the median, daily-return correlation 0.992-1.000,
differences concentrated on ex-dates). Never seen: by construction no W1000 stock-month was in any
earlier cross-section (R1-R12 used HS300/CSI500 members only); some W1000 names were union members
in other months, reported as a share, with the never-union subset tested separately.

Features at month-end t: ON20 = 20-day sum of open/previous-close - 1, ID20 = 20-day sum of
close/open - 1, the 21 R2 features; all ranked within W1000 at t. Label: execution close to
execution close, as R2. Fama-MacBeth: monthly OLS of the 1%/99%-winsorised label on ranks.

- **H13 primary**: FM coefficient on ON20 with controls r20 (so ON20 is the overnight share of the
  month's move), log cap, vol20, turn20, EP, BP, amihud20, maxret20, mom12_1: mean > 0 and NW t >= 2.
- H13 secondary (Holm over three): rank IC of ON20 > 0 with t >= 2; the primary regression on the
  never-union names only; a long-only book of the 200 highest ON20-on-r20 residuals against W1000
  equal weight (R12 simulator: 100M, raw-price lots, costs, limit no-fill, both books fully
  invested), NW t >= 2.
- **R13b** (third-universe test of the R2 model): the R2 recipe (Ridge + LightGBM rank average,
  trained each month only on HS300/CSI500 member rows, one-month purge) predicts W1000 names;
  book = W1000 equal weight minus its predicted-worst 20%, against W1000 equal weight, both fully
  invested, R12 simulator at 100M, 2019-01..2026-10. PASS: excess > 0 and NW t >= 2.
- **R13c**: the same model with ON20 and ID20 added; its avoid book against R13b's. PASS: excess > 0
  and NW t >= 2.
- Descriptive: ON20 deciles, 2018-2020 vs 2021-2026, high vs low market-volatility months, all
  control t-values, the ID20 coefficient with both decompositions in the regression, IC of the
  model scores.

### R16 registration (2026-12-01, before any run): genetic-programming search for orthogonal alpha

Search (exploratory, `scripts/research/r16_gp_alpha.py search`, 199): formulas over nine daily
terminals (return, overnight, intraday, high/low range, turnover, log amount, EP, BP, log free-float
cap) with time-series operators (mean, std, delta, max, min, z-score over 5/10/20/60 days;
rolling correlation over 10/20/60), arithmetic, negation, absolute value and cross-sectional rank;
depth <= 4, at most 15 nodes; population 800, 30 generations, tournament 5, elitism 30, seed
20261201. Fitness on HS300/CSI500 member cross-sections, signals 2016-01..2020-12: t of the
monthly correlation between the formula's rank, residualised on the 21 R2 feature ranks, and the
label rank; minus 0.05 per node. Everything the search evaluates is recorded (hall of fame).
Validation (selection, still exploratory): from the 300 fittest, the 20 most fit with pairwise
|corr| < 0.7 on training values; scored on 2021-01..2026-10 members; the 5 with the largest
validation t of their training sign are frozen in `results/research/r16/formulas.json`, and the
combined score is the mean of their sign-oriented ranks.

Confirmation (registered now; run only after R13's universe exists and the formulas are frozen):
on W1000 (R13), signals 2018-09..2026-10, Fama-MacBeth of the winsorised label on the combined
score's rank plus the 21 R2 feature ranks. **Primary**: coefficient mean > 0, NW t >= 2.
Secondary: a long-only book of the 200 highest combined scores against W1000 equal weight (R12
simulator, 100M, both fully invested), NW t >= 2. If no formula survives validation's sign rule,
R16 is FAIL without a confirmation run.

### R17 registration (2026-12-01, before any run): multi-asset extension of R8, and ETF rotation

Data: Tencent forward-adjusted daily closes of six ETFs (510300 HS300, 510500 CSI500, 159915
ChiNext, 518880 gold, 511010 5-year treasury, 513100 Nasdaq), stored under `data/etf/`; E and C
sleeves exactly as R8. Monthly decisions at the last close, applied from the next day; 0.15% on
moved value (0.10% inside R17b). `scripts/research/r17_multi_asset.py`.
- **R17a primary**: four sleeves (E, C, gold, treasury) by 60-day inverse volatility against the
  R8 50/50 E+C book, 2018-02..2026-11, under the R8 stress (CB -2%/yr, doubled CB costs) and with
  gold's daily returns demeaned over the sample (gold's 2018-2026 rally is not a forecast).
  PASS: maxDD at least 5 pp shallower AND Calmar higher. Descriptive: unstressed runs and a fixed
  35/35/15/15 book.
- **R17b**: each month hold the two ETFs with the highest 60-day return (an ETF with a non-positive
  return is replaced by the treasury ETF) against the six in equal weight. PASS: block-bootstrap
  (21-day blocks, 2,000 draws) P(Sharpe gap <= 0) < 0.05.

### R17 result (run 2026-12-01 locally): R17a PASS as registered (read the caveat), R17b FAIL

| 2018-02..2026-11, daily | CAGR | maxDD | Calmar | vol |
|---|---:|---:|---:|---:|
| E alone | +6.8% | -31.2% | 0.22 | 18.2% |
| P0 50/50 E+C, stress | +7.7% | -22.2% | 0.34 | 13.9% |
| **P1 inverse-vol 4 sleeves, stress, gold demeaned (primary)** | +4.4% | -4.3% | 1.04 | 3.3% |
| P2 35/35/15/15, stress, gold demeaned | +6.0% | -16.5% | 0.36 | 10.2% |
| P1, stress, gold as realised | +5.8% | -4.2% | 1.39 | 3.3% |
| P2, stress, gold as realised | +8.0% | -15.4% | 0.52 | 10.2% |
| P0 / P1 / P2 unstressed | +9.0% / +6.1% / +8.9% | -21.6% / -4.2% / -14.9% | 0.42 / 1.46 / 0.60 | |

Caveat on the PASS: inverse volatility puts roughly 70% of P1 in the treasury ETF (its daily
volatility is a tenth of the equity sleeve's), so P1 is a low-risk bond-led book, not a better
version of P0: it gives up 3.3 points of CAGR for a drawdown 18 points shallower. Its return also
rides China's 2018-2026 fall in yields, which was not demeaned. What the run does support is the
narrower statement that a 15% gold and 15% treasury slice lowers the E+C drawdown even when
gold's rally is removed (P2 -16.5% vs P0 -22.2%), at about 1.7 points of CAGR.

R17b ETF rotation, 2013-10..2026-11: top-2 by 60-day return CAGR +7.2%, maxDD -57.2%, Sharpe 0.43;
equal weight of the six +9.8%, -30.4%, 0.69. P(Sharpe gap <= 0) = 0.89: FAIL. The rotation's
drawdown is the 2015 crash plus whipsaw; momentum among these six assets did not pay.

### R18 registration (2026-12-01): redemption-aware double-low

Descriptive check that motivated it (no outcome looked at): the frozen double-low top 20 held on
average 2.1 names per month whose parity was >= 130 on >= 10 of the last 30 sessions (any such
name in 72 of 107 months; 8-11 names in early 2026). Deep in-the-money, near-zero-premium bonds
score low on price + premium. Mechanism: inside that zone an issuer can announce a forced
redemption, after which holders must convert or sell and the stock often faces conversion
selling. Rule: such names are made ineligible at each month-end; everything else frozen (20
names, 5 bp per side, CB lake 2018-01..2026-11). `scripts/research/r18_cb_redemption_aware.py`.
PASS: paired monthly excess over the frozen book > 0 with NW t >= 2.

### R18 result (run 2026-12-01 locally): FAIL

Redemption-aware book CAGR +10.3%, maxDD -25.6%; frozen book +10.5%, -26.1%. Paired excess
-0.18%/yr, TE 3.3%, NW t -0.16; yearly excess between -4.8% (2020) and +3.1% (2022), five of nine
years positive. The trigger-zone names the double-low score picks carry near-zero premium, so a
redemption announcement costs them little; excluding them only swaps in other names. The frozen
CB line needs no redemption filter.

### R16 search and validation (run 2026-12-01 on 199; exploratory stage)

17,421 distinct formulas evaluated over 30 generations (the first launch, a 48-process pool without
BLAS thread limits, oversubscribed the shared server and was killed after generation 0; the
relaunch with one thread per process and 32 workers is the run reported). The best training
fitness rose from t -5.05 in generation 0 to t -8.67, and the population converged on one family:
volatility of liquidity (rolling dispersion of log amount, of the high/low range and of turnover),
entering negatively. Consequence for the registered selection: among the 300 fittest formulas only
TWO had pairwise |corr| < 0.7, so the "top 20" list has two members, and only one kept its sign in
validation, so the frozen combined score is a single formula (the registration asked for five):

| formula | train t (2016-2020) | validation t (2021-2026) |
|---|---:|---:|
| mul(ts_mean(turn,60), sub(ts_std(delta(lamt,10),60), bp)) | -8.67 | +1.27 (sign flipped) |
| **mul(add(ts_std(hl,5), ts_std(hl,60)), ts_max(ts_std(lamt,60),10))** | -6.70 | -3.60 |

The strongest training formula reversing out of sample is the expected face of a 17,000-formula
search; the survivor's validation t is selection-biased (it was chosen on validation among two).
Reading: names whose daily range is volatile AND whose trading volume is unstable earn less next
month, beyond the 21 R2 features (which already include vol20/60/120, turnover dispersion and
Amihud illiquidity). The W1000 confirmation is the only unbiased test.

R13 implementation notes (2026-12-01, before the run): (1) "listed at least 365 days" is applied as
"at least 240 sessions on record" because the Tencent/Eastmoney lake has no listing table; names
listed before 2016 pass by 2017, and W1000 starts 2018-09. (2) Coverage of the wide lake: 3,915
non-union names; Eastmoney has valuation history for all but ~100 living names; the 169 delisted
non-union names came from BaoStock (4 ChiNext names failed when BaoStock refused logins and are
missing); prices were pulled for the 2,383 names that were ever among the 1,600 largest non-index
names by 250-day mean float cap at a month-end 2018-09..2026-10 (a superset of W1000, which keeps
1,000 after its filters). Delisted names without float cap cannot enter W1000.

R13 lake audit (2026-12-02, before the run): every one of the 2,640 wide files is readable and
date-monotonic, and all 2,383 candidates are present (4 Tencent failures re-pulled from BaoStock).
BaoStock defects found and repaired: 23 of 1,081 BaoStock series had lost their later 500-row
pages (row counts 500..2500, ending years early while Eastmoney valuation ran to 2026-11), and one
(sz.300910) held 500 rows of its neighbour sz.300911. All 24 were quarantined (data/wide/quarantine)
and re-pulled through a guard that rejects foreign-code rows and round-count early endings
(commit 2b4938f; tested on 6 known cases); every re-pulled series contains the old rows unchanged.
Tencent series miss only suspension days (median 0.08% of sessions). The same round-count check
on the union lake (a copy of production's) flags 5 files, identical in production: sh.600141
(CSI500 member to 2025-12, prices end 2021-03-03), sh.600392 (member to 2025-12, prices end
2017-01-18) and sh.600151 (member to 2019-11, prices end 2019-02-12) are truncated; sh.600687 and
sz.000748 end where their membership does. The union lake is left as it is (frozen studies read
it); those three names are absent from every month after their truncation date in R13 as in R1-R12.

### R13 result (run 2026-12-02 on 199, W1000 2018-09..2026-10): R13a PASS, R13b PASS, R13c FAIL

Universe: 98 month-ends x 1,000 names (2,812 distinct; about 34 names a month removed by the ST
proxy); 60.4% of W1000 rows belong to names never in the HS300/CSI500 union lake.

**R13a (H13 primary) PASS.** Fama-MacBeth coefficient on ON20 with the nine controls +0.0089, NW t
4.37. Secondaries (Holm over three): rank IC +0.030, t 4.17 (p 0.00005, pass); never-union names
only t 3.18 (p 0.0015, pass); the long-only book of the 200 highest ON20-on-r20 residuals against
W1000 equal weight +0.27%/yr, TE 6.2%, t 0.15 (p 0.44, fail). Descriptive: with ON20 and ID20 both
in the regression, ON20 t 2.67 and ID20 t -0.68, so the effect sits in the overnight term; t 3.66
for 2018-09..2020 and 3.07 for 2021-2026 (the summary key says "2016_2020"; W1000 starts
2018-09); mean coefficient 0.0104 in high and 0.0074 in low market-volatility months. Control t:
log cap -3.18, turn20 -3.13, amihud20 -1.87, mom12_1 1.99, the rest |t| < 1. Deciles of ON20
(excess over W1000 equal weight, %/month): -0.87, -0.38, -0.18, 0.04, 0.05, 0.26, 0.31, 0.54,
0.13, 0.09: monotone up to decile 8, flat at the top. That shape is why the regression and IC pass
and the top-200 book does not: the signal separates the low end, and the highest-overnight names
earn no more than average. Implementation reading: ON20 is usable as an avoid filter (the lowest
deciles), not as a buy list. That is a new hypothesis, not a result here.

**R13b PASS.** The R2 model, trained only on HS300/CSI500 member rows, applied to W1000: rank IC
0.101 (t 6.65). Equal weight minus the predicted-worst 20% against W1000 equal weight, 100M,
2019-01..2026-10: CAGR 11.0% vs 7.4%, maxDD -32.2% vs -37.6%; paired excess +3.25%/yr, TE 3.1%,
NW t 3.48, positive in 8 of 8 years. This is the first out-of-universe confirmation of the R2
avoid signal; within HS300/CSI500 the corrected R7/R7b were FAILs (R7c). The difference is
consistent with the avoid signal paying where dispersion and lottery-like names are larger.

**R13c FAIL.** Adding ON20 and ID20 to the model: IC 0.101 (unchanged); avoid book over R13b's
+0.26%/yr, TE 0.45%, t 1.79, 6 of 8 years positive.

Not yet examined (descriptive follow-ups, no verdicts): capital needed for an 800-name W1000 book,
sparse versions, beta and size exposure of the R13b excess.

### R16 confirmation (run 2026-12-02 on 199, W1000 2018-09..2026-09 signals): PASS

The single frozen formula `mul(add(ts_std(hl,5), ts_std(hl,60)), ts_max(ts_std(lamt,60),10))`,
sign-oriented (low values score high), on 97 W1000 month-ends with the 21 R2 feature ranks as
controls: Fama-MacBeth coefficient +0.0130, **NW t 3.90** (2021 onward t 2.53). Secondary: the 200
highest-scoring names against W1000 equal weight (100M, R12 simulator) +6.1%/yr, TE 12.8%, NW t
2.03, 7 of 8 years positive (just above the bar). Reading: on a universe the search never saw,
names whose daily range is volatile and whose trading volume is unstable earn less the next month,
beyond vol20/60/120, turnover dispersion and Amihud illiquidity. Caveats: one formula, chosen from
17,421 evaluated and 2 validation candidates, so the search's own selection is controlled only by
this out-of-universe test; the book's 12.8% tracking error says it is a strong low-risk tilt, so
its excess needs a beta and size decomposition before any implementation reading; and the score's
overlap with R13b's avoid set has not been measured.

### R13d (registered 2026-12-02 before the run; DESCRIPTIVE, no verdict): capital frontier of the R13b book

`scripts/research/r13d_capital_frontier.py`: R13's W1000 and stored M4 predictions, 2019-01..
2026-10, capitals 1M / 5M / 20M / 100M, R12 simulator. Books: EW (1,000), AV (the 800 kept, =
R13b), S100 / S200 (largest by 250-day mean float cap) and S100_AV / S200_AV (largest among the
kept). The 100M AV and EW curves must reproduce R13's stored curves exactly or the run stops.
Reported: CAGR, maxDD, paired AV-EW and S{k}_AV-S{k} excess at each capital.

### R13d result (run 2026-12-02 on 199, 94 month-ends 2019-01..2026-10): descriptive

Reproduction: the 100M AV and EW curves equal R13's stored curves (maximum relative gap 0.0).

Paired excess of the avoid version over the same construction without exclusion, %/yr (NW t,
years positive of 8):

| pair | 1M | 5M | 20M | 100M |
|---|---:|---:|---:|---:|
| AV - EW (800 vs 1,000 names) | +1.57 (1.89, 5) | +3.36 (4.54, 8) | +3.29 (3.77, 8) | +3.25 (3.48, 8) |
| S100_AV - S100 | +1.51 (1.47, 6) | +2.07 (1.72, 7) | +1.91 (1.47, 6) | +2.06 (1.53, 7) |
| S200_AV - S200 | +2.40 (2.95, 8) | +2.59 (2.48, 8) | +2.71 (2.41, 8) | +2.77 (2.39, 8) |

CAGR / maxDD, %:

| book | 1M | 5M | 20M | 100M |
|---|---:|---:|---:|---:|
| EW | 5.0 / -14.1 | 6.9 / -29.9 | 7.3 / -35.9 | 7.4 / -37.6 |
| AV | 6.5 / -18.1 | 10.3 / -29.1 | 10.9 / -31.5 | 11.0 / -32.2 |
| S100 | 5.0 / -37.0 | 4.5 / -45.6 | 4.2 / -47.2 | 4.1 / -47.7 |
| S100_AV | 6.6 / -37.4 | 6.7 / -42.8 | 6.4 / -44.2 | 6.5 / -44.4 |
| S200 | 4.5 / -31.3 | 4.8 / -42.6 | 4.5 / -45.1 | 4.4 / -45.9 |
| S200_AV | 6.9 / -30.3 | 7.6 / -38.7 | 7.5 / -40.8 | 7.6 / -41.4 |

Reading:
- The full 800-name book holds its excess from 5M up (t 3.5-4.5, 8 of 8 years). At 1M it is not a
  faithful book: the simulator floors each order to 100-share lots, and a 1,000-CNY (EW) or
  1,250-CNY (AV) target buys a lot only when the price is at most about 10-12.5 CNY, so both books
  hold cash (EW maxDD -14% at 1M against -38% at 100M). The invested share was not measured. At 5M
  the two books still differ in how many lots they can fill (5,000 against 6,250 CNY a name), the
  same confound R12 described, so the 5M t of 4.54 should not be read as stronger than 100M's.
- The 200-name version is the implementable one at small capital: S200_AV beats S200 at every
  capital, 8 of 8 years, t 2.4-3.0, including 1M, where both books face the same lot constraint
  (5,000 CNY a name). In absolute terms it mainly repairs the large end of W1000, which lagged W1000
  equal weight in this period (S200 4.4-4.8% at every capital, EW 6.9-7.4% from 5M), and it keeps that end's
  deeper drawdowns (-30% to -41%).
- S100: about +2%/yr but t 1.5-1.7. The avoid rule swaps on average 18.3 of the 100 largest names
  each month.
- No verdict: 3 pairs x 4 capitals were looked at, no capital or book was preferred in advance, and
  the S200 and S100 constructions were not registered as tests. The S200_AV reading is a hypothesis
  for a registered test on unseen data or a forward record.

### R16 follow-up not run

The beta and size decomposition of the R16 top-200 book and its overlap with the R13b avoid set
were not run in cycle 3. Until they are, the R16 book's +6.1%/yr is not evidence of usable alpha.

### Withdrawn stray run

On 2026-12-02 another session ran an R19 (CB reset anticipation) against this branch by mistake;
it returned a FAIL (+5.0%/yr, NW t 1.31). At the owner's request its commits, results and the 199
copy were removed. It is listed here so the search count stays complete.

## Cycle 3 summary (2026-12-02)

1. **R7c erratum: the R7 and R7b PASS verdicts are withdrawn** (unequal gross exposure in the
   baselines). Corrected, the avoid signal does not pay inside HS300 (+2.0%/yr, t 1.72) or CSI500
   (+0.9%/yr, t 1.43), and R12 found that in cap-weighted or sparse HS300 books the exclusion barely
   binds (FAIL).
2. **R13b: the avoid signal is confirmed out of universe.** On W1000 (PIT CSI1000-like, 60% of
   rows from names never in the training lake), the R2 model's avoid book earns +3.25%/yr over
   equal weight, TE 3.1%, t 3.48, 8 of 8 years; beta 0.94, hedged alpha 3.7% (t 4.3); most of the
   excess comes in down months. R13d (descriptive): the full book is faithful from 5M; a 200-name
   large-end version adds +2.4-2.8%/yr over its plain counterpart at every capital from 1M (t
   2.4-3.0), unregistered.
3. **R13a: R11's reversed overnight direction holds on W1000** (ON20 FM t 4.37; never-union names t
   3.18) as a new registration. R11's own FAIL stands. The effect separates the low deciles only, so
   it is an avoid filter, not a buy list, and it adds nothing to the R2 model (R13c FAIL, t 1.79).
4. **R16: one genetic-programming formula confirmed on W1000** (FM t 3.90 over the 21 R2
   features). Its top-200 book is a strong low-risk tilt (TE 12.8%, t 2.03); decomposition pending.
5. **Allocation: R14 50/50 E+C forward record from 2026-12-01** (no scheduled task). One day of CB
   execution delay costs ~1.5%/yr, and the 50/50 drawdown benefit survives it. R17a PASS as
   registered but is a bond-led low-risk book; a 15% gold + 15% treasury slice lowers the E+C
   drawdown (-16.5% vs -22.2%) at ~1.7 points of CAGR.
6. **FAIL: R12, R15 (CB parity lead-lag), R17b (ETF rotation), R18 (redemption-aware
   double-low), R13c**; R19 withdrawn (above).
7. **Data:** a 2,640-series W1000 lake (`data/wide/`, BaoStock + Tencent); BaoStock loses 500-row
   pages and once returned another code's rows (guarded and repaired; 24 series); the production
   union lake has three series truncated years before their CSI500 membership ends (sh.600141,
   sh.600392, sh.600151), left for the owner.

## Cycle 4 (from 2026-12-02)

Holdout rule, set before any W2000 data was examined: W2000 = ranks 1001-2000 of the same
ordering that defines W1000 (non-HS300/CSI500 names, ST and ST proxy excluded, at least 240 bars,
250-day mean free-float cap), 2018-09..2026-10. Its prices are pulled into `data/wide/daily/`
(723 names beyond the W1000 lake, from Tencent and BaoStock). Until R21 is registered, the only
operations on W2000 data are the pull and its integrity checks; no label, signal or book is
computed on it. W2000 shares W1000's calendar, so a W2000 confirmation is a new-securities test,
not a new-regime test; R21 reports how correlated the two universes' excess series are.

Cycle 4 runs R20 (W1000 anatomy), R22 (W1000 constructions), R23 (residual GP on the discovery
universe) and R25 (learning objectives on the discovery universe) as exploration; R21 registers
what they select and confirms it once on W2000. Designs are in each script's docstring,
committed before its first result was read.

### R24 result (2026-12-02): the three truncated union series are BaoStock page loss

`scripts/research/r24_lake_gaps.py`; repaired series in the worktree's `data/repair/daily/` only.
sh.600141 (1,500 rows, ends 2021-03-03), sh.600392 (500 rows, ends 2017-01-18) and sh.600151
(1,000 rows, ends 2019-02-12) all stop on a 500-row page boundary. A single guarded BaoStock
session on 2026-12-02 returned 2,893 rows for each (2015-01-05..2026-11-30, every session of the
calendar, longest gap 11 calendar days). On the stored overlap the re-pull is identical in every
unadjusted field (volume, amount, turnover, PE-TTM, daily % change: maximum difference 0), with
no stored date missing and no foreign rows; the forward-adjusted closes differ by a constant
factor (1.0093, 1.0164, 1.0000), i.e. the series re-based on dividends since the original pull.
Cause: lost later pages, not a suspension, delisting, code change or corporate action.

Downstream impact: none of the three was ever an HS300 member, so the deployed strategy, its
paper ledgers and the D5 shadow (HS300 universe) are unaffected. They removed 196 CSI500
member-months (68, 118, 10) of 67,879 (0.29%); CSI500 equal-weight CAGR 2015-2026 4.13% stored
vs 4.17% repaired, largest monthly difference 0.46 points (2026-06). R2/M4 training rows lost the
same 0.29%. Proposed production repair (owner's decision, not done): replace the three files
whole (a basis change rules out appending) and add the `bs_defect` length/foreign-row guard to
the union ingest; the guard flags no other union series. A Tencent cross-check of the 2017-2026
rows is pending (Tencent refused requests during the run).

### R20 result (2026-12-02, W1000, EXPLORATORY): how the three signals relate

`scripts/research/r20_signal_anatomy.py`, 93 month-ends 2019-01..2026-09, gross label returns.

- Overlap: monthly Spearman m4-gp 0.53, m4-on 0.12, gp-on 0.12; bottom-quintile Jaccard 0.33,
  0.21, 0.21. Fama-MacBeth with the 21 R2 features: m4 t 1.49 (it is a function of them), gp
  3.57, on 3.78; all three plus the 21 features: gp 3.38, on 3.42. The R16 formula and ON20 carry
  separate information beyond the features and each other.
- Avoid (equal weight minus bottom 20%), %/yr (NW t): m4 +3.25 (3.42), gp +2.52 (3.68), on +1.79
  (4.05), mean rank of the three +2.94 (3.69), drop if in two of three bottoms +2.84 (4.40), drop
  if in either m4 or gp bottom +4.13 (3.34). Wider exclusions earn more with lower t (m4 bottom
  10/30/40%: +2.30/+3.94/+4.31). The ensemble trades mean for lower tracking error; it does not
  beat m4 alone on mean.
- Decomposition: the avoid excess has no market beta (-0.05). On ten W1000 characteristic
  long-short returns (R^2 0.86) m4's alpha falls from 3.9% to 1.2%/yr (t 2.76), loading on
  12-1 momentum (+), 20-day reversal (short recent winners), low turnover and beta; the ensemble
  keeps 1.5% (t 3.49). The R16 top-200 book is a low-beta book (beta -0.28 to W1000 EW) and a
  low-volatility tilt (vol20 loading -0.46); alpha after both 4.6% (t 3.6). None of the ten
  characteristic returns is itself significant inside W1000 (|t| < 1.8).
- Industry: industry-neutral m4 avoid +2.83%/yr (t 3.94); the avoid set over-weights IT services
  (+5.5 points) and electronics (+5.1) and under-weights transport, utilities, chemicals and
  wholesale/retail (-2.0 to -1.0).
- State: m4 avoid +6.4%/yr in down months (t 3.87) and +0.7% in up months (t 0.46); +4.2% in
  2019-2021 and +2.6% (t 1.98) in 2022-2026; GP and ON are steadier across periods. Inside W1000
  the avoid works in every size tercile and best in the largest (t 3.87), so "small caps" is a
  between-universe statement (HS300/CSI500 fail, W1000 passes), not a within-universe one.
- Mechanism: the avoided names have high turnover (rank 0.79 vs 0.43), turnover instability,
  volatility and MAX, recent gains (r20 0.64) and low earnings yield (0.35); they are more liquid,
  not less (Amihud 0.33). Next month they have 2.3x the limit-down days (0.27 vs 0.12), 2.5x the
  share of -20% months (8.1% vs 3.3%), a fatter right tail too (p90 +20.4% vs +17.1%), a median
  of -2.6% vs -0.3%; ST within 12 months 5.4% vs 4.3%, disappearance no different. This reads as
  speculative, attention-driven overpricing that unwinds in sell-offs (lottery demand), not
  distress.
- Decay: month t's avoid set still earns +2.0%/yr in month t+1 (t 2.37), +1.4% (1.82) at t+2;
  51% of the set persists month to month, so slower rebalancing is affordable.

### R22 result (2026-12-02, W1000, EXPLORATORY): capital-constrained constructions

`scripts/research/r22_capital_construction.py`, 94 month-ends 2019-01..2026-10, R12 simulator,
equal weight inside each book; the 100M AV book reproduces R13b exactly. The first run compared a
sticky (low-turnover) avoid book with a non-sticky plain book; plain sticky comparators were
added and everything rerun (first run kept as `results/research/r22_first/`). From the rerun,
CAGR % / maxDD % / mean cash share % at 300k, 1M, 3M and 100M:

| book | 300k | 1M | 3M | 100M | turnover/yr at 1M |
|---|---|---|---|---|---:|
| EW (1,000) | 0.5 / -2 / 96 | 5.0 / -14 / 60 | 6.6 / -26 / 29 | 7.4 / -38 / 4 | 0.5 |
| AV (800) | 1.2 / -4 / 91 | 6.5 / -18 / 47 | 9.5 / -26 / 21 | 11.0 / -32 / 4 | 1.1 |
| R100_sticky | 6.0 / -26 / 27 | 7.6 / -35 / 11 | 7.7 / -38 / 6 | 7.9 / -39 / 3 | 0.6 |
| R100_AV_sticky | 8.5 / -22 / 27 | 10.0 / -27 / 11 | 10.6 / -28 / 6 | 10.9 / -29 / 3 | 1.3 |
| R200_sticky | 5.9 / -20 / 43 | 6.5 / -31 / 19 | 6.9 / -36 / 9 | 7.3 / -39 / 4 | 0.5 |
| R200_AV_sticky | 6.3 / -18 / 45 | 8.7 / -25 / 19 | 9.6 / -29 / 9 | 10.0 / -31 / 4 | 1.2 |
| R200_AV (monthly re-sample) | 4.2 / -21 / 42 | 7.9 / -33 / 14 | 9.5 / -36 / 6 | 9.7 / -37 / 2 | 7.9 |
| L200_AV (largest 200 kept) | 4.2 / -15 / 56 | 6.9 / -30 / 24 | 7.5 / -37 / 11 | 7.6 / -41 / 3 | 1.7 |

- Representative sampling (every n/k-th name of the cap-sorted list) beats largest-k: the large
  end of W1000 lagged (L200 4.4% at 100M vs R200 5.6%).
- Re-sampling every month costs 8-10x turnover a year; keeping last month's names while they
  stay eligible cuts that to ~1.3x and raises CAGR (R200_AV 7.9% -> sticky 8.7% at 1M).
- Avoid vs the matching plain book: non-sticky R200 +3.3%/yr at 1M (t 2.76); sticky R200 +2.1%
  (t 1.69, 6 of 8 years); sticky R100 +2.1% (t 1.07). The rule's value survives sparsity, but its
  measured t falls once both books are sticky, because the two portfolios drift apart.
- Absolute terms at 1M: R100_AV_sticky 10.0% CAGR, -27% maxDD, Sharpe 0.50; the funded 1,000-name
  EW at 100M 7.4%, -38%, 0.33. Some of the drawdown gap is cash (11-19% at 1M).
- Below ~3M the 800-name book is mostly cash and is not a usable construction.

### R25 result (2026-12-02, W1000 months, EXPLORATORY): learning objectives

`scripts/research/r25_ml_objectives.py`; trained yearly on HS300/CSI500 members plus W1000 with 24
features; W1000 2019-01..2026-10 is out of time but inside the training universe.

| model | rank IC (t) | avoid %/yr (t) | 2022-2026 avoid (t) | minus M4 avoid (t) |
|---|---|---|---|---|
| M4 (R13, union only, 21 features) | 0.101 (6.65) | +3.25 (3.42) | +2.63 (1.98) | |
| reg (LGBM, rank regression) | 0.107 (7.82) | +3.59 (3.82) | +3.46 (2.60) | +0.34 (1.19) |
| cls (bottom-quintile classifier) | 0.107 (7.08) | +2.90 (2.64) | +2.59 (1.75) | -0.35 (-0.68) |
| rank (lambdarank on quintiles) | -0.012 (-0.88) | +0.83 (1.52) | +0.77 (1.07) | -2.42 (-2.06) |
| mlp (2x64, 5 seeds, GPU) | 0.108 (7.57) | +3.85 (3.78) | +3.46 (2.44) | +0.60 (1.75) |

Adding small caps, ON20, ID20 and the R16 score to training helps a little and not
significantly; the bottom-quintile classifier is no better than regression, and lambdarank,
which optimises the top of the ranking, is useless for an exclusion that lives at the bottom.
`reg` is carried into R21 (the simpler of the two best; reg and mlp differ by 0.26%/yr).

### R26 result (2026-12-02, DESCRIPTIVE): the Hermes tiers against funded benchmarks

`scripts/research/r26_tier_benchmarks.py`; monthly, 2019-02-28..2026-06-22 (where the archived
deployed full-history curves end). Index lines are total-return indices less 0.5%/yr (an ETF
fee-and-tracking proxy). A first run started at 2019-01-31 and so credited the indices, but not the
W1000 books, with February 2019 (+20% for small caps); it was corrected before any reading.

| line | CAGR | maxDD (month-end) | Sharpe | beta to CSI300 |
|---|---:|---:|---:|---:|
| CSI300 TR proxy | 6.5% | -36.8% | 0.44 | 1.00 |
| CSI1000 TR proxy | 7.9% | -41.3% | 0.44 | 0.95 |
| deployed, 10k | 4.5% | -23.1% | 0.41 | 0.34 |
| deployed, 30k | 6.3% | -25.2% | 0.47 | 0.45 |
| deployed, 500k-5M | 6.9% | -26.3% | 0.49 | 0.49 |
| CB double-low top 20 (frozen) | 13.5% | -14.7% | 0.96 | 0.39 |
| W1000 AV, 100M | 11.6% | -24.9% | 0.64 | 0.86 |
| W1000 R100_AV_sticky, 300k | 8.0% | -16.2% | 0.61 | 0.61 |
| W1000 R100_AV_sticky, 1M | 9.8% | -19.9% | 0.61 | 0.79 |
| 50/50 deployed 1M + CB | 10.5% | -10.2% | 0.87 | 0.44 |
| 50/50 W1000 R200_AV_sticky 1M + CB | 11.1% | -15.6% | 0.83 | 0.56 |
| thirds: deployed + W1000 sticky + CB | 10.0% | -8.4% | 0.82 | 0.54 |

- The deployed tiers are faithful from 30k (4.5% at 10k, as the tier note predicts) and beat the
  CSI300 proxy with half its beta; alpha against CSI300 4.1%/yr, t 0.85 (not significant).
- To 2026-11-30 (W1000 books and indices only): CSI1000 proxy 2.7%, W1000 EW 5.0%, AV 8.7% (alpha
  against CSI1000 5.9%/yr, t 3.28), R100_AV_sticky at 1M 7.6% (alpha 5.3%, t 2.14). From
  2026-06-22 to 11-30 the CSI1000 proxy fell about 21% at its trough; the sticky books' trough was
  9-12%.
- The deployed book and a W1000 book correlate 0.46 monthly; the CB sleeve remains the strongest
  diversifier, and the existing equity + CB allocation is still the best risk-adjusted line.
  Mixes are rebalanced monthly without transfer costs (about 0.1%/yr at R14's 0.15%).

### R21 registration (2026-12-02, before any W2000 label, signal or book is computed)

`scripts/research/r21_w2000_confirm.py`. W2000 and the months are defined in the cycle 4 holdout
rule; tests use month-ends 2019-01..2026-10 and the R12 simulator. Before testing, the script
stops unless (1) W1000 rebuilt from the expanded lake equals R13's W1000 in every month and is
disjoint from W2000, and (2) M4 rebuilt with R13's recipe reproduces R13's stored W1000
predictions (Spearman >= 0.9999 every month). A `selftest` mode runs the identical pipeline on
W1000 and must reproduce R13b's curves; it is run first.

Hypotheses (pass: NW t >= 2 with the stated sign; Holm-adjusted one-sided p over all seven is
reported alongside, and a claim of confirmation at family level needs Holm p <= 0.05):
- H21a: M4 avoid book (W2000 equal weight minus M4's predicted-worst 20%) over W2000 equal weight
  at 100M (R13b's construction).
- H21b: the R16 formula, Fama-MacBeth coefficient > 0, controls the 21 R2 features.
- H21c: ON20, Fama-MacBeth coefficient > 0, controls R13a's nine.
- H21d: the R23 combined score, as frozen in `results/research/r23/formulas.json` by R23's own
  procedure, Fama-MacBeth coefficient > 0, controls the 21 features, the R16 score and ON20. If
  R23 freezes no formula, H21d is recorded as not testable.
- H21e: the ensemble (mean within-month rank of M4, the R16 score and ON20; drop its bottom 20%)
  over W2000 equal weight at 100M.
- H21f: R25's `reg` model (2019-2026 yearly models, applied to W2000 with features ranked within
  W2000) avoid book over W2000 equal weight at 100M.
- H21g: R200_AV_sticky over R200_sticky at 1M (R22's sticky representative 200, M4 avoid).
Descriptive, no verdict: R25 minus M4; the sticky pair at 300k and 3M; each book against funded
W2000 EW at 100M; CSI2000 and CSI1000 index CAGR over the same span; correlation between the W2000
and W1000 monthly M4 avoid excess (shared-calendar dependence); down- vs up-month split.
Reading rule: W2000 is new securities on the W1000 calendar. A pass is evidence that the effects
are not specific to W1000's names; it is not evidence that they persist in a new period, and the
W1000-W2000 excess correlation is reported to show how much of the two tests is one draw.

R21 selftest (W1000 in place of W2000, before W2000 was synchronised to 199): M4 rebuilt with
minimum monthly Spearman 1.000000 against R13's stored predictions; the M4 avoid and EW curves
equal R13's (maximum relative gap 0.0); the sticky pair at 1M equals R22's (+2.09%/yr, t 1.69).

### R23 result (2026-12-02, discovery universe): FAIL, no formula survives validation

`scripts/research/r23_gp_residual.py` on 199: four independent populations, 69,439 evaluations
(66,259 distinct formulas). Search history across R16 and R23: 17,421 + 69,439 evaluations. Each
seed's best had a training t of 8.3-8.9 against the residual of the 21 features, the R16 score
and ON20; three of the four bests are combinations of earnings yield, size and turnover (two of
them correlate 0.96), the fourth a size x turnover / turnover-return-correlation term. The
diversity filter (|corr| < 0.7 with each other, the R16 score and ON20) kept only 6 of the top
400 candidates.

As registered, the final set is empty: five of the six received a validation t of exactly 0.
Cause, measured: the scoring rule inherited from R16 voids a formula's whole series when any
month has under 80% coverage; earnings yield is undefined for loss-makers, whose share in the
discovery universe rose (earnings-yield coverage median 0.91 in training, 0.85 in validation),
and two validation months sat at 78.8%.

R23b (added after the cause was found, before any W2000 computation; the W2000 columns pulled
in the meantime are dropped so the panels match R23's, which the identical training t values
confirm): the same six candidates, skipping a month below 80% coverage instead of voiding the
series, selection rule otherwise unchanged. Validation t (training sign in brackets): -1.59 (-),
-1.08 (-), +0.89 (+), -1.96 (-), +1.41 (+), +1.33 (+). None reaches |t| >= 2, so the final set is
still empty and H21d is not testable. A training t of 8-9 collapsing to under 2 out of sample is
the expected signature of a search that fits the 2016-2021 small-cap value-and-turnover
interaction; GP here found nothing beyond R16's formula. Lesson for any later search: a coverage
rule that voids whole series makes the fitness depend on data availability, and residualising
on a characteristic's rank leaves its nonlinear interactions free for the search to exploit.

### R21 result (2026-12-02, W2000, run once): five of six testable hypotheses confirmed; H21g FAIL

Pre-test checks passed: W1000 rebuilt from the expanded lake equals R13's in every month and is
disjoint from W2000; M4 rebuilt reproduces R13's stored predictions (minimum monthly Spearman
0.9999998). W2000: 1,000 names every month, 3,290 distinct, 11.7% of rows from names that were
in the HS300/CSI500 union lake at some time. Books 2019-02-01..2026-11-30, 100M unless stated.

| hypothesis | estimate | NW t | Holm p (one-sided) | verdict |
|---|---|---:|---:|---|
| H21a M4 avoid over W2000 EW | +4.66%/yr, TE 2.75%, 8 of 8 years | 6.34 | < 0.0001 | PASS |
| H21b R16 formula, FM with 21 features | coefficient +0.0122 | 3.46 | 0.0005 | PASS |
| H21c ON20, FM with nine controls | coefficient +0.0111 | 5.27 | < 0.0001 | PASS |
| H21d R23 combined score | no formula frozen | - | - | not testable |
| H21e ensemble avoid over W2000 EW | +4.19%/yr, TE 2.33% | 6.69 | < 0.0001 | PASS |
| H21f R25 reg avoid over W2000 EW | +4.74%/yr, TE 2.70% | 6.81 | < 0.0001 | PASS |
| H21g R200_AV_sticky over R200_sticky, 1M | +2.61%/yr, TE 4.60%, 6 of 8 years | 1.92 | 0.027 | FAIL (t < 2) |

Descriptive:
- W2000 equal weight 10.6% CAGR (maxDD -34.9%), M4 avoid 15.8% (-32.2%), ensemble 15.3%, R25
  16.0%; CSI2000 price index 7.5% and CSI1000 total return 5.5% over the same span. Rank IC of M4
  on W2000 0.115. Yearly M4 avoid excess: +4.1, +6.5, +4.7, +5.5, +3.6, +4.3, +3.0, +5.0%.
- R25 minus M4: +0.09%/yr (t 0.26). Training on small caps and three more features adds nothing
  out of universe; the ensemble lowers tracking error (2.33% vs 2.75%) at a lower mean.
- Down months +6.5%/yr (t 5.18), up months +3.1% (t 3.32): on W2000 the avoid also pays when the
  market rises.
- Sticky pair, CAGR / maxDD: 300k 12.3% / -24.7% vs 9.8% / -24.5%; 1M 15.4% / -29.1% vs 12.3% /
  -30.2%; 3M 16.3% / -29.8% vs 12.6% / -31.7% (a CAGR gap of 3.6 points at 3M; against funded
  W2000 EW the sticky avoid book is +4.0%/yr at 1M, t 2.44, and +4.8% at 3M, t 3.21).
- Shared-calendar dependence: the monthly W2000 and W1000 M4 avoid excess correlate 0.88. The two
  confirmations are largely one draw of 2019-2026 market states applied to two sets of names; they
  show the effect is not specific to W1000's names, not that it persists into a new period.

Reading: the avoid signal (R2's model, its R25 variant and the ensemble), the R16 formula and the
overnight direction all hold on a second, smaller universe the analyses never touched, with
larger effects than on W1000. The registered capital-feasible test (H21g) just misses: at 1M the
avoid rule adds about 2.6%/yr inside a sticky 200-name book, but the drift between two sticky
books leaves TE of 4.6% and t 1.92. It stays a candidate, to be judged on forward data.

### Vendor check (2026-12-02, after R21; descriptive)

The R24 Tencent cross-check, run once Tencent answered again, found that Tencent's
forward-adjusted closes are not exchange-consistent for two of the three names: against
BaoStock's exchange daily % change, BaoStock's own adjusted returns differ by 0 on every day, while
Tencent's differ by a median 0.25% (sh.600141; 69% of days above 0.1%, maximum 7.9%) and 0.08%
(sh.600392); sh.600151 agrees. Tencent supplies about half of the wide-lake rows (W2000: 49.8%),
so the R21 effects were split by vendor, label-based and gross: M4 avoid +5.1%/yr (t 6.63) on the
BaoStock-sourced half and +4.7% (t 6.19) on the Tencent half; rank IC of ON20 t 4.27 vs 4.45, of
the R16 formula t 12.5 vs 10.6. The confirmations do not depend on the Tencent adjustment; the
Tencent half is noisier, not different. The vendors are not split at random (BaoStock holds the
delisted names and one end of the code-ordered pull list).

## Cycle 4 summary (2026-12-02)

1. **Out-of-universe confirmation, second time (R21, W2000, registered and run once).** The R2
   model's avoid book (+4.7%/yr over W2000 equal weight, t 6.34, 8 of 8 years), the R16 formula
   (FM t 3.46), ON20 (FM t 5.27), the ensemble (t 6.69) and the R25 small-cap-trained model
   (t 6.81) all pass; Holm-adjusted p < 0.001. The effects hold on both data vendors. Caveat that
   bounds all of it: W2000's and W1000's monthly avoid excess correlate 0.88, so this is the same
   2019-2026 calendar on new names, not a new period.
2. **What the signals are (R20).** M4 and the R16 formula overlap (rank corr 0.53); ON20 is nearly
   independent. All three avoid speculative, high-turnover recent winners; next month those names
   have 2.3x the limit-down days. On W1000 the excess comes in down months (+6.4%/yr vs +0.7% in
   up months), is industry-neutral and has no market beta; about two-thirds of M4's avoid excess
   is spanned by within-universe reversal, momentum and turnover returns (alpha 1.2%/yr left,
   t 2.76). The effect is absent inside HS300/CSI500 (R7c) and present below them.
3. **More model capacity does not help.** Training on small caps with three more features (R25)
   adds +0.3%/yr on W1000 and +0.1%/yr on W2000 (t 0.26); classification and lambdarank are
   worse. The second GP search (R23, 69,439 evaluations) found formulas with training t 8-9 that
   all failed validation, once through an inherited coverage rule and again (R23b) on the merits.
4. **Capital (R22, R26).** The 800-name book needs about 3M. Sticky representative sampling
   (keep names while they stay eligible) is the usable small-capital form: turnover about 1.3x a
   year. At 1M on W1000 the sticky 100-name avoid book earned 10.0%/yr (-27% maxDD); on W2000 the
   sticky 200-name avoid book 15.4%. Its registered edge over the plain sticky book at 1M failed
   narrowly on W2000 (+2.6%/yr, t 1.92). The deployed HS300 tiers are faithful from 30k and earned
   6.9%/yr 2019-02..2026-06 with half the CSI300's beta; the frozen CB line and the 50/50
   equity + CB mix (Sharpe 0.87, maxDD -10%) remain the best risk-adjusted lines measured.
5. **Data (R24).** The three truncated union series are BaoStock page loss; repaired copies
   verified in isolation; no effect on the deployed strategy or its ledgers (never HS300 members);
   0.29% of CSI500 member-months. Production repair left to the owner. Tencent's forward
   adjustment is not exchange-consistent for some names (vendor check), a noise source in the wide
   lake that does not drive the results.
6. **Search history to date:** R1-R26 plus R23b; GP evaluations 86,860 (R16 17,421, R23 69,439);
   one stray R19 withdrawn; the R7/R7b PASS verdicts remain withdrawn.

Recommendations: (a) if the owner wants an implementable small-cap line, start a forward
paper shadow of a sticky representative avoid book (100-200 names, 1M) on W1000 or W2000; it
needs a daily small-cap price feed the production pipeline does not have, and only forward data
can test it in a new period; (b) keep the deployed equity + CB allocation as the reference;
(c) repair the three union series and add the length/foreign-row guard to the union ingest;
(d) treat further GP or model-capacity work on these features as low-yield.

## Cycle 5 (from 2026-12-02)

### Production data repair (owner-authorised, 2026-12-02 about 15:25 Beijing)

The three union series confirmed in R24 (sh.600141, sh.600392, sh.600151) were replaced whole in
`F:/hermes-quant/data/parquet/daily/` with R24's isolated re-pulls (2,893 rows each,
2015-01-05..2026-11-30), between scheduled jobs, with no hermes job running. Originals, hashes, a
restore recipe and ledger hashes are in `F:/hermes-quant-backups/lake-repair-20261202/`. All 48
files under `results/paper` and `results/paper_shadow` are byte-identical before and after.

Ingestion safeguard, production commit `f3b1ac8` (branch `fix/ingest-integrity`, main
fast-forwarded locally, not pushed):
- Calendar check: every BaoStock series is checked against the exchange calendar before any write
  (`ingest.check_series`). BaoStock serves suspended days as zero-volume rows: 0 of 1,567 union
  series has a trading day missing between its first and last bar. So a hole inside a series is
  refused.
- Tail probe: a series that stops before the last trading day up to `end` triggers a request for
  the days after it. If that request returns any bar, the first response was truncated. This
  replaces any reliance on 500-row multiples.
- Identity: rows of another code are refused. A full rewrite whose traded amounts differ from the
  stored bars is refused, because amounts are unadjusted and identify the security.
- Retry: a failed check retries once, then the code is recorded as an error and not written.
- Basis: adjusted returns that disagree with the exchange % change are counted (`basis_breaks`)
  and printed, not blocked. Blocking would stop the HS300 paper run on any day when many ex-date
  factors arrive late; the existing 60-bar re-base window still re-pulls those series.
- Tests: 11 new; production suite 525 passed, 4 skipped. A mutation that disabled the tail probe
  and the code check failed 3 of the new tests.
- Live run: a read-only run against BaoStock passed the three repaired names, sh.600000 and a
  delisted code, and flagged the known vendor-side breaks.
- Found, not repaired (outside the authorisation): 11 union series carry days whose adjusted
  return disagrees with the exchange % change. A re-pull returns the same values. They are
  sz.302132 (9 days), sz.001914 (5), sz.001872 (3), sh.600483 / sh.601258 / sz.000981 /
  sz.002466 (2 each) and sh.688223 / sh.688582 / sh.688709 / sh.689009 (1 each).
- Also found: the research snapshot's CSI500 membership ends 2025-12-31, so the W1000/W2000
  exclusion of CSI500 names in 2026 months (R13, R21) used the December 2025 list. This is a minor
  universe error affecting about 50 names a month from June 2026; FWD-1 snapshots fresh
  memberships.

### FWD-1 (frozen 2026-12-02): independent forward paper record

Evidence collection, not deployment. H21g's FAIL stands; nothing here revisits a verdict.

Data channel (`src/hermes_fwd/`, `scripts/research/fwd_*.py`; data under `data/forward/`):
- Daily snapshot after the close: task `hermes-research-fwd-capture`, weekdays about 16:15
  Beijing. It takes Tencent batch quotes for every listed A-share (required; 5,561 rows in 39 s on
  2026-12-02) and the Eastmoney all-market list (best effort; it was refusing connections on
  2026-12-02).
- Backfill: BaoStock unadjusted bars with the exchange % change and P/S, P/CF, ST flag
  (`fwd_backfill.py`), for any day without a snapshot and for every month-end. It never runs
  18:30-21:30 Beijing or while a production task runs.
- Adjustment: forward days are chained onto the history's adjusted closes with the exchange %
  change, so post-2026-11-30 dividends never appear as price moves (`hermes_fwd/lake.py`).
- Membership: HS300 and CSI500 snapshots are taken on each month-end.

Rules:
- Signals: at each month-end t from 2026-12-31, frozen once computed
  (`data/forward/fwd1/signals/`).
- Universes: W1000 and W2000, defined exactly as R21's `build_ranked`.
- Signals recorded per universe: M4 (R13's recipe, retrained monthly on HS300/CSI500 rows), the
  R16 formula, ON20 and the rank-mean ensemble.
- Readiness: a month-end is signalled only when bars exist for >= 95% of last month's names, P/S
  is present on t and a membership snapshot is dated t.
- Books per universe, R12 simulator, execution at the next session's close:
  - CAND = R200_AV_sticky at 1M (the H21g candidate);
  - PLAIN = R200_sticky at 1M (execution-consistent control);
  - EW = all 1,000 at 100M (funded control);
  - AV = M4 avoid at 100M (R13b/H21a book).
- Signal records: monthly, gross label-based avoid excess and rank IC for each signal and universe.

Inception: signals of 2026-12-31, first execution on the first 2027 session; every row is
prospective. December 2026 runs as a rehearsal on the 2026-11-30 signals, flagged and excluded.
Reading rule, set now: at the +2.6%/yr and 4.6% TE measured for CAND - PLAIN on W2000, a t of 2
needs about (2 x 4.6 / 2.6)^2 = 12 years of forward data, so this record cannot confirm the
candidate on any useful horizon. What it can do: (1) measure implementation (cash drag, fills at
limit prices, turnover, data gaps) on unseen days; (2) detect a collapse (the signal record's
monthly avoid excess, IC about 0.11 historically, is far better powered than the book
difference); (3) accumulate genuinely new-period evidence for the signal family. It is read
yearly as an estimate with its interval.

R14 (the 50/50 equity + CB forward record, inception 2026-12-01) is regenerated by the same
nightly job from the official curves, read-only, with its inception and rule unchanged.

### R27 registration (2026-12-02, before any event signal is related to returns): corporate events

New information: Eastmoney's data-centre tables (`scripts/research/r27_events_pull.py`, all
A-shares): earnings with first-announcement dates and release timestamps, preannouncements,
scheduled lock-up expiries, major-holder trades and buyback plans. At each month-end t
2019-01..2026-09, on W1000 and W2000 pooled (R20 and R21 tables, labels as before), using only
records stamped before t's close:
- SUE: the latest single-quarter net-profit change against the same quarter a year earlier,
  divided by the standard deviation of the previous 8 such changes (at least 4), announced
  within 120 days. Expected sign +.
- PRE: the latest preannouncement's expected profit growth (mean of the range) within 90 days.
  Expected sign +. Earlier work used it only on HS300/CSI500 events.
- UNLOCK: shares scheduled to unlock in (t, t+31 days] as a fraction of tradable shares. Expected
  sign -.
- HOLD: net major-holder trades announced in (t-90 days, t] as a percentage of tradable shares,
  buys positive. Expected sign +.
- BUYBACK: repurchase plans first announced in (t-90 days, t], plan cap divided by market value.
  Expected sign +.
Primary test, one per signal: the Fama-MacBeth coefficient of its within-month rank (no record =
neutral) with the 21 R2 features and the M4, R16 and ON20 ranks as controls. Pass: NW t >= 2 in
the expected direction; Holm over the five. Secondary, for each passing signal: the gross avoid
excess of dropping its worst 10% on top of the M4 avoid, against the M4 avoid alone.
Limitations stated in advance:
- Earnings values are the latest reported, so a restated figure carries its first date.
- The unlock table is the vendor's current view of schedules (IPO and placement lock-ups are
  fixed at issue).
- W1000/W2000 share the 2019-2026 calendar already used by every cycle 4 test.

### R28 registration (2026-12-02, before the data are pulled): the announcement-month premium

Stocks earn more in months in which they are scheduled to report (Frazzini and Lamont 2007;
Barber, De George, Lehavy and Trueman 2013, across 32 countries). The proposed mechanisms are
attention-driven buying around a scheduled event and compensation for announcement risk.

Data: Eastmoney's scheduled report dates (`RPT_PUBLIC_BS_APPOIN`), with FIRST_APPOINT_DATE and
the timestamp at which the schedule was published.

Signal: at each month-end t, ANN = 1 if a report's first scheduled date falls in (t, next
month-end] and the schedule was published by t's close; otherwise 0. Same months, universe,
labels and controls as R27, with ANN entered as 0/1.

Primary: Fama-MacBeth coefficient > 0, NW t >= 2. It is a separate family from R27, so it gets
no Holm adjustment with it.

Caveat: A-share reporting deadlines cluster in April, August and October, so ANN varies mostly
by timing inside those windows; months with almost everyone or almost no one flagged carry little
information.

### R27 result (2026-12-02): FAIL, no event signal passes Holm

`scripts/research/r27_event_signals.py`; 93 month-ends 2019-01..2026-09, 185,479 W1000+W2000 rows.
Event tables: earnings 357,171 rows (224,320 A-share), preannouncements 191,489, unlocks 31,947,
major-holder trades 147,679, buyback plans 5,987.

| signal | rows with a record | FM t (controls) | W1000 / W2000 t | no controls | Holm p |
|---|---:|---:|---|---:|---:|
| SUE | 81% | +2.11 | +2.23 / +1.70 | +1.67 | 0.088 |
| PRE (preannounced growth) | 31% | +0.89 | +1.21 / +0.87 | +0.78 | 0.375 |
| UNLOCK (oriented: less unlock = better) | 3% | +1.93 | +0.62 / +2.63 | +1.60 | 0.108 |
| HOLD (net holder buying) | 20% | -0.35 | -1.21 / +0.58 | +0.97 | 0.635 |
| BUYBACK | 3% | +1.78 | +1.93 / +0.95 | +2.07 | 0.114 |

No signal clears the registered bar (t >= 2 and Holm p <= 0.05). SUE comes closest: earnings
surprise points the right way, with the M4/R16/ON20 controls in place, but it is not significant
after the five-way adjustment. Preannounced growth carries nothing beyond the controls in small
caps. The unlock and buyback signals touch only 3% of rows, so their tests have little power.
Secondary, gross: dropping each signal's worst 10% on top of the M4 avoid changes it by -0.08 to
+0.09%/yr. The +0.09 for unlocks has t 3.42 but is economically negligible.

Reading: the public corporate-event calendar adds little to what the price, volume and valuation
signals already capture in these universes. PEAD-style drift (SUE) is the only candidate. The
power analysis behind the registered bar would need it either confirmed in a new period or used
inside a combined model, not as a stand-alone sleeve.

### R28 result (2026-12-02): FAIL

`scripts/research/r28_announcement_month.py`. Scheduled report dates covered 40 report periods
(Eastmoney, 2016-03..2026-09). Over 93 months, 20.5% of W1000+W2000 rows were flagged on
average, concentrated by calendar month: March signals 71%, July 91%, September 40%, and under
7% in eight other months. Only 30 months had between 10% and 90% of rows flagged.

| test | estimate | NW t |
|---|---|---:|
| FM coefficient on ANN with controls (registered) | +0.0036/month | 1.79 |
| same, controls, informative months only | about 0 | -0.00 |
| FM coefficient without controls | +0.0023/month | 1.10 |
| raw spread, flagged minus not flagged | +0.27%/month | 0.84 |

The announcement-month premium documented abroad does not show here. In the months that
separate scheduled from unscheduled names, the coefficient is zero, so the 1.79 comes from
calendar months, not from the event.

### R29 registration (2026-12-02, DESCRIPTIVE, no verdict): capacity of the sticky avoid books

`scripts/research/r29_capacity.py`. The R12 simulator charges a flat 5 bp slippage whatever the
order size. For R200_AV_sticky and R200_sticky on W1000 and W2000 (2019-01..2026-10) at 1M, 3M,
10M, 30M and 100M, every order is logged with its share of the name's traded amount that day.
Market impact is then priced with the square-root law, Y x daily sigma x sqrt(participation),
with Y = 0.5 / 0.7 / 1.0, and reported as an annual drag on equity alongside the participation
distribution. Purpose: the capital at which impact would consume the measured avoid edge (about
2.6%/yr at 1M on W2000).

### FWD-1 data check (2026-12-02): Tencent snapshot against BaoStock

`scripts/research/fwd_reconcile.py`, first common day 2026-12-02. 5,216 traded codes in both
after BaoStock was re-pulled for 9 codes. The first pass had rejected them: after a network error
on sz.300147, BaoStock returned another code's rows for the next four requests, and the identity
check caught them. The backfill now opens a new session after any failed call and retries failed
codes up to twice.

| field | agreement (tolerance) |
|---|---|
| close, open, high, low, preclose | 100% (1e-6 relative) |
| % change | 100% (0.011 points) |
| amount | 100% (0.5%) |
| volume | 88.2% before the fix, 100% after |
| turnover | 99.8% |
| P/E TTM | 99.9% (1%) |
| P/B | 94.0% (1%) |

Volume: Tencent reports STAR-market names (sh.688/sh.689, 616 codes) in shares and every other
board in lots of 100. The snapshot reader multiplied all of them by 100, so STAR volume was 100x
too large. It is fixed (`lake.tx_bars`). Only the December rehearsal had read it. Volume enters
the books through the raw-price factor (amount / volume), so a STAR lot size would have been
wrong.

P/B: 314 codes differ by more than 1% (median 2%), consistent with a different book-equity
period. The book-to-price feature is read on month-ends only. Month-ends come from the BaoStock
backfill of every listed code, which the lake prefers to the snapshot. The Tencent P/B therefore
reaches a signal only for a code whose BaoStock month-end row is missing. Readiness requires P/S
on t for at least half the names, which bounds this but does not exclude it.

### Production guard, first live run (2026-12-02 evening)

hermes-paper (19:00) and hermes-cb-paper (19:40) both returned 0. The incremental refresh
appended one bar to each of 667 codes, all accepted by the calendar and tail checks. The
production working tree was clean afterwards. The basis check flagged one code, sz.002653: its
12-02 bar carries preclose 59.73 against a stored 12-01 close of 60.26. This is an ex-dividend
bar that BaoStock published before applying the factor to the earlier history, which is the
2026-10-24 late-factor case. The existing 60-bar re-check will re-pull the series once the factor
lands, so the warning is a true detection of a pending re-base, not a false alarm. The name is not
held by the paper books.

### R29 result (2026-12-02, DESCRIPTIVE, no verdict): capacity

`results/research/r29/summary.json` (199). The first run printed an infinite drag: 7-14 orders
per book fell on days whose recorded amount was 0. Those orders are now counted
(`orders_without_amount`) and left unpriced. Everything else was unchanged before the rerun.

Square-root impact at Y = 1.0 (the upper bracket), as a drag in %/yr of equity, with the
simulator's CAGR gap (avoid book minus plain sticky book, flat 5 bp slippage):

| universe | capital | CAGR gap | drag, avoid / plain | extra drag of the avoid book | p95 participation (avoid) |
|---|---:|---:|---|---:|---:|
| W1000 | 1M | +2.23 | 0.04 / 0.01 | 0.02 | 0.02% |
| W1000 | 10M | +2.80 | 0.15 / 0.05 | 0.10 | 0.19% |
| W1000 | 100M | +2.69 | 0.49 / 0.16 | 0.33 | 1.9% |
| W2000 | 1M | +3.10 | 0.09 / 0.04 | 0.05 | 0.05% |
| W2000 | 10M | +3.66 | 0.34 / 0.14 | 0.20 | 0.53% |
| W2000 | 100M | +3.72 | 1.08 / 0.45 | 0.63 | 5.3% |

Reading:
- Market impact does not bind below about 100M. At 100M on W2000 the avoid book's extra impact
  is about a sixth of its CAGR gap, and 5.5% of its orders exceed 5% of the day's amount.
- The binding cost at 1M is fixed: the gap is 0.5-0.6 points smaller at 1M than at 10M in both
  universes. The minimum commission and lot rounding weigh on the avoid book's higher turnover
  (about 1.5x the plain book's orders). This is post hoc and does not reopen H21g. It says the
  1M constraint costs the candidate roughly a fifth of its edge.
- Limitations:
  - Participation is measured against the whole day's amount, while the simulator fills at the
    close. A fill restricted to the closing auction would face a far smaller pool, so the 100M
    rows are optimistic.
  - Y is taken from studies of larger and more liquid markets.
  - The 7-14 unpriced orders per book are ignored.

## Cycle 5 summary (2026-12-02)

Delivered:
- **Production repair** (owner-authorised):
  - sh.600141, sh.600392 and sh.600151 were replaced from validated pulls; originals and ledger
    hashes are kept in `F:/hermes-quant-backups/lake-repair-20261202/`.
  - Production main is at f3b1ac8, not pushed.
  - The ingest now checks code identity, unique and increasing dates, every calendar day between
    the first and last bar, a tail probe for truncation, a traded-amount comparison before a full
    rewrite, and a per-code basis-break count.
  - First live run: 667 codes accepted, one true pending re-base flagged.
- **Forward record FWD-1**:
  - Rules are frozen; inception is the 2026-12-31 signals.
  - Two scheduled tasks: `hermes-research-fwd-capture` at about 16:15 and
    `hermes-research-fwd-nightly` at 22:40 Beijing.
  - Tencent is the daily primary source, checked field by field against BaoStock. One unit
    defect (STAR volume) was found and fixed before inception.
  - BaoStock fills month-ends and gaps, outside the production window.
  - The first nightly run (2026-12-02 22:41) completed and regenerated R14 (one prospective day).
- **R14** continues with its 2026-12-01 inception unchanged.
- **Discovery on new information**, all on the shared 2019-2026 calendar:
  - R27 corporate events: FAIL. SUE t 2.11 is the only candidate, Holm p 0.088.
  - R28 announcement month: FAIL.
  - R29 capacity: impact does not bind below about 100M; fixed costs at 1M take about a fifth of
    the edge.

Data channels:
- Eastmoney push2 (spot lists) refuses connections from this machine.
- Eastmoney datacenter-web (event tables) works when called directly.
- BaoStock's per-code latency varies 0.27-3+ s and its session can return another code's rows
  after a network error, so every pull checks identity.

Recommendations:
1. Keep FWD-1 and R14 running untouched. Read FWD-1 once a year as an estimate with its interval.
   Its realistic uses are implementation measurement and collapse detection. It cannot confirm
   the candidate: the reading rule needs about 12 years.
2. If the candidate is ever reconsidered, do it at 3-10M: R29 shows that is where the edge is
   not eaten by the minimum commission. That needs a new registration, and a forward period, not
   a re-read of the 2019-2026 calendar.
3. SUE is the only event signal worth carrying. Add it to the forward signal records as an
   observational column; do not add it to any book.
4. Push production main (f3b1ac8) when the owner agrees. Until then the guard lives only in the
   local checkout.

## Program closeout (2026-12-03)

The owner accepted the cycle 5 results and closed the intensive research program. From here the
work is evidence collection and maintenance; no cycle 6 is open.

Final conclusions (verdicts above are unchanged; nothing is re-read):
- The M4 avoid signal, the R16 formula and ON20 are real on W1000 and W2000 over 2019-2026. Both
  universes share one calendar, so this is cross-sectional replication, not temporal
  confirmation.
- The capital-feasible candidate (sticky 200-name avoid book at 1M, H21g) FAILED, t 1.92.
- New information sources added nothing that passes: corporate events (R27), the announcement
  month (R28) and GP search (R23).
- The deployed Hermes tiers and the CB line are unchanged. The 50/50 equity + CB mix remains the
  best risk-adjusted line measured.

Deployment status:
- Production main f3b1ac8 (ingest integrity guard + 3-series repair) is pushed to origin/main.
- Production strategies, ledgers, D1/D5, tiers and CB results are untouched by this program.
- Research code lives only on `origin/research/ai-discovery`, which is never merged into main.

Running, under frozen rules:
- FWD-1: inception = the 2026-12-31 signals. December 2026 is a rehearsal and stays excluded.
- R14: inception 2026-12-01.
- Tasks: `hermes-research-fwd-capture` (16:15 Beijing) and `hermes-research-fwd-nightly`
  (22:40). Production's `hermes-paper`, `hermes-cb-paper` and `hermes-if-accum` (minute bars)
  continue unchanged.
- Operational health is judged on its own terms, not on strategy returns:
  - the capture log's coverage line (>= 98% of listed codes, >= 90% stamped that day);
  - the nightly log's `rc=0`;
  - backfill errors 0;
  - `fwd_reconcile.py` agreement >= 99% on close, % change and amount whenever a BaoStock day
    exists.
- SUE is not wired into FWD-1. The event tables are pulled by hand, and adding an automated pull
  for an observational column was judged unnecessary infrastructure. If it is ever recorded, it
  stays observational and outside every book.

Remaining limitations:
- Every in-sample result shares the 2019-2026 calendar; the effective sample is about 93 months.
- FWD-1 cannot confirm the candidate on any useful horizon (about 12 years for t 2).
- The forward data channel depends on free endpoints:
  - Tencent quotes;
  - BaoStock, whose sessions misbehave after network errors and whose dividend factors can land
    late;
  - Eastmoney push2, which refuses this machine.
- R29's impact estimates use whole-day amounts against close fills, and borrowed Y values.

Conditions that would justify reopening research (each needs a new registration):
1. About 3 years of FWD-1 signal records whose avoid excess and IC stay near the historical
   levels (IC about 0.11). This would be the first temporal evidence.
2. A collapse in the forward signal records, for example IC at or below 0 over 12 or more months.
   This is a reason to investigate, not to retune.
3. A capital decision at 3-10M, where R29 shows that fixed costs stop eating the edge.
4. A genuinely new, point-in-time data source that is not a re-cut of prices, volumes or the
   Eastmoney event tables. Examples: paid fundamentals with as-reported vintages, or order-book
   data (purchases need the owner's approval).
5. A defect found in a frozen pipeline, handled as a repair with the verdict history kept.

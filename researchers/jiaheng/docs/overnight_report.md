# Overnight report: alpha research and deep models (Dec 19 to 20)

All numbers are on the development period 2006-01 to 2015-12 (decisions end 2015-12-21). The holdout 2016-2020 was
not touched. The IC is the mean daily rank IC of the score at the close of t with the FF5 residual return from the
close of t+1 to the close of t+6 (one-day execution lag, 5-day horizon), over 2,510 days and inside the
point-in-time top-100 universe. Every p-value comes from a stationary block bootstrap (automatic block length) on the
daily IC series. Replacement decisions take the leader and every candidate it does not beat at one-sided p < 0.05,
then the simplest of those. Additions need one-sided p < 0.10. Every run is in `results/registry.csv`.

## Summary

The repaired baseline (ladder rung R9, v0) has IC 0.0137. The adopted alpha (v2) is a blend of ridge and
random-feature ridge on the 96-factor set S2 with an 8-year rolling window. Its IC is 0.0307 (95% CI 0.020 to
0.041), 0.017 above v0 (one-sided p = 0.002). No deep model enters it. Seven deep encoders cover every family on the
instructor's list (MLP, LSTM, GRU, TCN, CNN+Transformer, temporal Transformer, GRU-ODE), plus a cross-sectional
Transformer, a gated GAT and a FactorVAE head. With the 8-year window the best of them reach ridge (wide MLP 0.0274,
CNN+TF 0.0263, ridge 0.0270), but every one is significantly below random-feature ridge (0.0303, p from 0.003 to
0.028 for the seven encoders, about 0.04 for the wide MLP), and none adds information to the linear signal in a blend. The diagnostics say why: the deep scores have a
cross-sectional correlation of 0.87 to 0.92 with the ridge score and no IC left after projecting it out, validation
winners are test losers (correlation of tuning-year IC and dev IC across families is -0.59), and the deep models
are data-limited (the gain from 5 to 8 years of training data is larger for the MLP than for ridge). The risk-model
study repeats Hao's result: daily nonlinear shrinkage is not beaten by the deep denoisers, also with the full
training budget.

Later in the night four results sharpened this, one of them correcting an earlier reading. Twenty seeds per encoder leave the ranking unchanged (random-feature
ridge better than every deep encoder, p = 0.005 to 0.044). A simulation at the same signal-to-noise ratio
shows that a single MLP needs far more than 8 years to match random-feature ridge even when the truth is
nonlinear, while a 5-seed ensemble ties it at 8 years and a network wins within 4 years at oracle IC 0.20. The weak
signal explains why deep models cannot beat random features here, the remaining real-data shortfall points to the
tuning mismatch and the non-stationary feature set. A placebo with shuffled labels gives IC 0.0002 against 0.0270 for real labels
(p = 1/201). At the portfolio level the IC gain does not reach the unchanged long-only R9 book (market beta about 1),
but in signal-level books v2 earns net Sharpe 0.60 active long-only and 0.49 long-short against 0.11 and 0.00 for
v0, with a gross long-short Sharpe of 1.26 that costs halve. The alpha is largest in the most liquid names and
survives sector neutralisation. Turnover and cost control is therefore the main lever for the monetisation stage.

## Adoption path

| Version | Change | IC | 95% CI | Gain over previous | One-sided p |
|---|---|---|---|---|---|
| v0 | Ladder R9: baseline 21 features, baseline ensemble | 0.0137 | 0.005 to 0.023 | | |
| v1 | Factor set S2 (rolling selection), ridge, 5-year window | 0.0212 | 0.011 to 0.032 | +0.0075 | 0.11 |
| v1b | Window module: 8 years | 0.0270 | 0.016 to 0.038 | +0.0057 | 0.006 |
| v2 | Addition: blend 0.25 ridge + 0.75 random-feature ridge | 0.0307 | 0.020 to 0.041 | +0.0037 | 0.019 |
| | Best deep model, MLP width 1024, 8 years | 0.0274 | 0.017 to 0.038 | v2 better by 0.0033 | 0.045 |

The step v0 to v1 changes features, model and window at once and is not significant on its own. Holding the model
fixed, S2 beats the baseline features with ridge (p = 0.005) and with XGBoost (p = 0.001). The blend weight 0.75 was
chosen on the tuning years 2003-2005, not on the development period.

## Factor pool and selection

Pool: 305 features, Hao's 284 factors computed daily from his code plus the 21 baseline features. All 284 pass the
truncation test at two cuts with zero changed cells. Sets were re-selected every year on that year's training window
only. Development IC with ridge / XGBoost: S0 baseline 0.0089 / 0.0050, S1 all 0.0113 / 0.0121, S2 individually
significant (BH q = 0.10, about 96 features) 0.0183 / 0.0199, S3a tournament plus greedy 0.0157 / 0.0115, S3b
conditional stepwise about 0, S4 clustered stability 0.0044 / 0.0047. S2 leads with both models. S3a ties with
ridge (p = 0.28) but loses with XGBoost (p = 0.035), so S2 is used for the nonlinear models. The same ordering holds
for the deep models at 8 years (MLP: S2 0.0256, S1 0.0225, S3a 0.0176, S0 0.0153). Caveat: S2 shrinks to 3 factors
in 2015. Details and figures: `notebooks/alpha_research.ipynb` Part 1.

## Module A: encoders

Optuna (TPE, 24 trials or 15 minutes per family) on the tuning years 2003-2005 with 4-year windows, epochs fixed at
the best epoch of the averaged validation curve, 5 seeds, annual refits. Non-deep benchmarks tuned on the same years.

| Model | Parameters | Tuning IC | Dev IC, 5 years | Dev IC, 8 years | p (leader better), 8 years |
|---|---|---|---|---|---|
| Ridge | 96 | 0.0502 | 0.0212 | 0.0270 | 0.086 (tie, adopted) |
| Random-feature ridge (8192) | 8192 | 0.0538 | 0.0236 | **0.0303** | leader |
| LightGBM | | 0.0455 | 0.0185 | 0.0240 | 0.008 |
| MLP | 2.3k | 0.0514 | 0.0179 | 0.0256 | 0.006 |
| LSTM | 16k | 0.0650 | 0.0143 | 0.0222 | 0.015 |
| GRU | 5.8k | 0.0628 | 0.0153 | 0.0230 | 0.021 |
| TCN | 16k | 0.0562 | 0.0136 | 0.0222 | 0.003 |
| CNN+Transformer | 4.4k | 0.0503 | 0.0178 | 0.0263 | 0.028 |
| Temporal Transformer | 44k | 0.0601 | 0.0149 | 0.0244 | 0.017 |
| GRU-ODE | 7.9k | 0.0609 | 0.0166 | 0.0236 | 0.028 |

The window module was decided on ridge: 3 years 0.0190, 5 years 0.0212, 8 years 0.0270, expanding 0.0257. 3 and 5
years are significantly worse than 8 (p = 0.008, 0.004), expanding ties (p = 0.15). Refit frequency does not matter
(ridge 12/6/3/1 months: 0.0270 / 0.0268 / 0.0267 / 0.0265, MLP 12/6/3 months: 0.0256 / 0.0257 / 0.0256). Hao's
DL_full rebuilt in our protocol (features plus GRU over 130 days, WPCC, 10-year window, 10 seeds) gives 0.0251.

## Modules B and D, FactorVAE

Each switch is added to the 8-year MLP (0.0256) and tested with the addition rule.

| Module | Dev IC | Gain | One-sided p |
|---|---|---|---|
| Gated GAT (industry plus residual-correlation kNN graph) | 0.0248 | -0.0009 | 0.88 |
| Cross-sectional Transformer (attention over all stocks of the day) | 0.0257 | +0.0001 | 0.45 |
| Volatility auxiliary head | 0.0246 | -0.0010 | 0.81 |
| WPCC loss instead of IC loss | 0.0250 | -0.0006 | 0.97 |
| MSE loss instead of IC loss | 0.0257 | +0.0001 | 0.14 |
| FactorVAE head on the MLP | 0.0235 | -0.0022 | 0.77 |
| FactorVAE head on the GRU (against the 8-year GRU, 0.0230) | 0.0202 | -0.0029 | 0.78 |

The neighbour-mean pretest recommended in the lectures explains the GAT result: on none of three graphs (industry,
correlation kNN, their union) does the neighbour mean of the ridge score or of past residual returns carry IC after
projecting out the stock's own value (best p = 0.09 to 0.10, `results/diagnostics/neighbour_pretest.csv`). Within
the top-100 universe a stock has only 2 to 5 neighbours on average.

## Blends (addition rule on the 8-year ridge)

| Added component | Weight (chosen on 2003-2005) | Score correlation | Gain | One-sided p |
|---|---|---|---|---|
| MLP | 0 | 0.92 | 0 | |
| CNN+TF | 0 | 0.87 | 0 | |
| Average of MLP, CNN+TF, GRU | 0.75 | 0.90 | -0.0004 | 0.61 |
| LightGBM | 0.5 | 0.63 | +0.0011 | 0.21 |
| Random-feature ridge | 0.75 | 0.80 | +0.0037 | 0.019 (adopted) |
| Deep average on top of random-feature ridge | 0.25 | 0.85 | -0.0001 | 0.59 |
| Wide MLP (width 1024) on ridge | 0.25 | 0.78 | +0.0012 | 0.017 |
| Wide MLP on random-feature ridge | 0 | 0.86 | 0 | |
| Wide MLP on v2 | 0 | 0.88 | 0 | |

The wide MLP does add to plain ridge, but what it adds is the nonlinear part that random-feature ridge already
captures, so it gets zero weight on top of v2.

## Why the deep models do not win

- Selection over-fit. Across the ten families the tuning-year IC and the development IC have correlation -0.59: the
  recurrent and attention models win on 2003-2005 (0.060 to 0.065) and lose on 2006-2015
  (`figures/overnight/fig_diag_tune_vs_dev`). This is Hao's finding (validation IC predicts test IC at +0.04) in a
  stronger form.
- Same information as ridge. Deep scores have a daily cross-sectional correlation of 0.87 to 0.92 with the ridge
  score, and after projecting the ridge score out each day their IC is -0.001 to -0.007 (not significant). LightGBM
  is less correlated (0.61) but its orthogonal part is not significant either (+0.0026, p = 0.50).
- Some nonlinear signal exists, but it is small. A LightGBM fitted to the in-sample ridge residual has test IC
  0.0139 (p < 0.001) on its own, yet adding it to ridge gains only 0.0015 (p = 0.27). Random features capture this
  part more efficiently than trained networks.
- Data-limited. From 5 to 8 years the MLP gains 0.0077 and ridge 0.0058. For the wide MLP (width 1024) the
  learning curve is steeper still: 3 / 5 / 8 years and expanding give 0.0174 / 0.0189 / 0.0274 / 0.0283, while ridge
  gives 0.0190 / 0.0212 / 0.0270 / 0.0257. With the expanding window the wide MLP is above ridge (+0.0026, p = 0.16,
  not significant) but below random-feature ridge (0.0315, p = 0.03). Width helps once data are sufficient (MLP
  8-year IC 0.0256 at 2k parameters, 0.0274 at 2.1M, 0.0270 at 8.4M), the opposite of over-fitting by capacity, and
  seeds help a little (1 seed 0.0254, 20 seeds 0.0263). Longer windows for the best sequence model and the tree
  benchmark do not close the gap either: CNN+TF 0.0274 (10 years) and 0.0269 (12 years), LightGBM 0.0242 (10
  years) and 0.0225 (expanding), MLP expanding with 20 seeds 0.0258, against random-feature ridge 0.0318 and 0.0319
  at 10 and 12 years. The learning curve is in
  `figures/overnight/fig_diag_learning_curve`.
- A simulation explains part of the gap, not all of it (`scripts/sim_capacity.py`, `figures/overnight/fig_sim_capacity`). Synthetic
  panels with 100 stocks a day and 40 Gaussian features, a true score that is linear, half nonlinear or purely
  nonlinear (a random ReLU teacher with its linear part removed), and noise set so that the oracle IC is about
  0.047, close to the real problem. Five repetitions, test on 10 fresh years. With a linear truth the MLPs trail
  ridge at every sample size (8 years: 0.039 and 0.037 against 0.044) and only approach it at 64 years. With a half
  nonlinear truth the 8-year ranking is random-feature ridge 0.033, ridge 0.031, MLP width 512 0.029, MLP width 64
  0.026, the same order as on the real data, and the single MLPs match random-feature ridge only at 64 years (0.037
  against 0.038). With a purely nonlinear truth ridge is useless (0.000), but random-feature ridge is still as good as the
  wide MLP at every size (8 years 0.019 and 0.020). These MLPs are single networks. Averaging 5 seeds, as the real
  deep models do, removes most of the gap (`results/diagnostics/sim_seeds5_rep*.csv`, half nonlinear truth): the
  5-seed MLPs reach 0.029 at 4 years, 0.032 to 0.033 at 8 years, 0.036 at 16 years and 0.038 to 0.039 at 32 years,
  level with random-feature ridge (0.029, 0.033, 0.036, 0.038) and above ridge from 8 years on. So at this
  signal-to-noise ratio a single trained network is too noisy, a seed ensemble is not, and the simulation predicts
  a tie with random-feature ridge at 8 years rather than the significant loss seen on real data. Low signal-to-noise
  ratio explains why the deep models cannot beat random features. Why they still fall short of them on real data
  must come from what the simulation leaves out. Correlated features are not it: with a within-group feature
  correlation of 0.5 (8 groups of 5, `sim_corr05_seeds5_rep*.csv`) the 5-seed MLPs still tie random-feature ridge
  (4, 8, 16 years: 0.031, 0.033, 0.038 against 0.031, 0.032, 0.038). Fat-tailed labels are not it either: with
  Student-t noise of 3 degrees of freedom (`sim_t3_seeds5_rep*.csv`, oracle rank IC 0.068) the 5-seed MLPs again
  tie (0.043, 0.047, 0.050 against 0.043, 0.046, 0.051). The candidates left untested are the joint structure of
  the real features (their marginals are rank-Gaussian), a factor set that changes every year, and hyperparameters
  tuned on 4-year windows in 2003-2005 (the tuning-year winners lose on 2006-2015).
  Repeating the half nonlinear case at higher signal-to-noise ratios moves the crossover forward
  (`figures/overnight/fig_sim_snr`). At oracle IC 0.10 the wide MLP reaches random-feature ridge at about 16 years
  (0.080 against 0.077), at oracle IC 0.20 it already leads at 4 years (0.163 against 0.155) and stays ahead. Deep
  networks win where the signal is strong, daily stock returns sit at the low end (single-seed MLPs in this panel).
  A drifting truth closes the remaining escape route, more data (`figures/overnight/fig_sim_drift`). When the true
  score rotates slowly between two teachers (correlation 0.5 after 16 or after 8 years, test on the 2 years after
  training), older data become less relevant, the learning curves flatten or turn down, and longer windows stop
  helping, as on the real data where ridge loses slightly with the expanding window. With slow drift
  random-feature ridge stays at 59 to 63% of the oracle for 2 to 16 years, the wide MLP reaches it only at 16 years
  (61%), with fast drift the best window is 2 to 4 years and the wide MLP trails by 3 to 14 points. If the
  return-generating relation changes over a decade, a data-hungry model cannot be fed enough relevant data.
  The real data do not show fast drift, though (`scripts/signal_decay.py`, `results/diagnostics/signal_decay.csv`).
  Ridge frozen after a 3-year window and scored on each later year up to 2015 keeps an IC of 0.017 to 0.032 for gaps
  of 1 to 9 years (full pool), and with test-year fixed effects removed older models are not worse (gaps 2 to 4
  within 0.003 of gap 1, gaps 5 to 9 better by 0.011 to 0.021, consistent with their windows covering the
  informative 2003-2008 years). The raw IC at gaps of 10 years and more is about zero, but these 15 pairs (trained
  2001-2005) are all tested in the weak years 2011-2015, and after the test-year effects they are within 0.01 of
  gap 1.
  What matters is which years a model learns from more than how recent they are, so the slow-drift panel is the
  relevant case and the fast-drift panel is an upper bound.
- Not seed noise. Every deep encoder was rerun at 8 years with 20 seeds instead of 5 (`results/modules/seeds20_w8.csv`).
  The IC moves by -0.0005 to +0.0009 (MLP 0.0263, wide MLPs 0.0270 to 0.0271, CNN+TF 0.0267, Temporal TF 0.0246,
  GRU, LSTM and GRU-ODE 0.0231 to 0.0232, TCN 0.0224), and random-feature ridge stays better than every one of them
  (one-sided p = 0.005 to 0.044).
- Raw sequences add nothing beyond the factors. Sequence-only encoders reach 0.0125 (GRU), 0.0131 (TCN), 0.0173
  (CNN+TF), so the price history carries signal, but the factors already summarise it.
- Sub-periods (`results/diagnostics/subperiods.csv`). In 2006-2010 every model is significant and random-feature
  ridge leads (0.042 against ridge 0.035 and the deep models 0.033 to 0.035). In 2011-2015 ridge, random-feature
  ridge, LightGBM and the wide MLP all sit at 0.019 to 0.020, while the recurrent encoders (LSTM, GRU, TCN, GRU-ODE)
  fall to 0.010 to 0.013 and are no longer significant (p = 0.20 to 0.30). The sequence models are the least robust
  part of the deep family.
- The ridge advantage is spread over years and volatility regimes (gap 0.002 to 0.005 in each volatility tercile,
  `results/diagnostics/ic_gap_by_year.csv`).

*Figure `fig_sim_capacity`. Simulated test rank IC against the number of training years (log scale) for ridge,
random-feature ridge (4096 features) and two-layer MLPs of width 64 and 512, when the true score is (a) linear,
(b) half linear and half nonlinear, (c) purely nonlinear. 100 stocks a day, 40 features, oracle IC about 0.047
(grey dotted). MLP curves are single networks, except the black dotted curve in (b), the average of 5 seeds of
the width-512 MLP. Mean of five repetitions with standard errors, each scored on 10 fresh years. The vertical line
marks the 8-year window used on the real data.*

*Figure `fig_sim_snr`. Simulated test IC as a percentage of the oracle IC against training years, half nonlinear
truth, at oracle IC 0.05 (a, five repetitions), 0.10 (b) and 0.20 (c, three repetitions each). Error bars are
standard errors across repetitions. The vertical line marks 8 years.*

*Figure `fig_sim_drift`. Simulated test IC as a percentage of the oracle IC against the length of the most recent
training window, half nonlinear truth, oracle IC about 0.047, five repetitions with standard errors. (a) Stationary
truth, test on 10 later years. (b, c) The true score rotates between two independent teachers so that truths 16 or
8 years apart have correlation 0.5, test on the 2 years after training. Windows longer than one drift period are not
shown, because the rotating truth turns negatively correlated with itself beyond 1.5 periods.*

## Look-ahead and timing checks

- Model layer truncation (scramble every label and feature after a cut, rerun the walk-forward, compare scores before
  the cut): ridge, MLP and CNN+TF give identical scores before each of three cuts (max difference 0) and 100%
  changed scores after them (`results/lookahead_models.csv`).
- IC term structure: large negative IC with past residual returns (a reversal signal), positive IC from day t+1
  declining to zero by t+7. Delay profile declines smoothly (v2: 0.0307, 0.0268, 0.0233, 0.0205, 0.0191, 0.0155 for
  0 to 5 extra days), no cliff after day 0 (first-step test p = 0.10 to 0.25). `figures/overnight/fig_timing_checks`.
- Placebo: the adopted ridge (S2, 8 years) refitted 200 times with labels shuffled across stocks within each training
  day, scored against the true labels. Placebo IC mean 0.0002, sd 0.0049, maximum 0.0151, against 0.0270 for the real
  labels (p = 1/201, the smallest value 200 draws can give). `scripts/placebo_ridge.py`, `figures/overnight/fig_placebo`.
  First-step tests are now saved in `results/diagnostics/first_step_tests.csv`.
- Unit tests: `tests/test_dl.py` (embargo, causal sequence input, determinism, permutation equivariance, FactorVAE
  prediction does not read labels).

## First look at PnL (input for the monetisation stage)

The six signals were run through the unchanged ladder R9 portfolio (daily book, 5 tranches, lag 1, 10 bps,
long only, 2% name cap). Net Sharpe ratios for max-Sharpe, target-risk and target-return:

| Signal | IC | Max-Sharpe | Target-risk | Target-return |
|---|---|---|---|---|
| v0 (R9) | 0.0137 | 0.44 | 0.35 | 0.48 |
| Ridge | 0.0270 | 0.47 | 0.34 | 0.53 |
| RF ridge | 0.0303 | 0.48 | 0.36 | 0.53 |
| v2 | 0.0307 | 0.48 | 0.35 | 0.53 |
| MLP | 0.0256 | 0.45 | 0.32 | 0.52 |
| CNN+TF | 0.0263 | 0.46 | 0.33 | 0.53 |
| LightGBM | 0.0240 | 0.47 | 0.35 | 0.51 |

The doubled IC barely moves these numbers. The long-only books have a correlation of 0.97 to 0.98 with the market and a beta of 1.0 to 1.06 (v2), so their
Sharpe is the market's. Target-return is infeasible on 1,464 of 2,510 days and falls back to minimum variance, and
target-risk falls back on 454 days, so two of the three objectives mostly measure the risk model.

To see what the signal itself can earn, `scripts/signal_longshort.py` builds two books without an optimiser, each
with 5 daily tranches, lag 1 and 10 bps per unit of turnover: (a) top quintile minus the equal-weight universe,
(b) top minus bottom quintile, dollar neutral. Net Sharpe (p against v0, one-sided paired bootstrap):

| Signal | (a) active long-only | (b) long-short | Turnover (a) / (b) per year |
|---|---|---|---|
| v0 (R9) | 0.11 | 0.00 | 50 / 102 |
| v2 | 0.60 (p 0.020) | 0.49 (p 0.078) | 58 / 120 |
| RF ridge | 0.65 (p 0.016) | 0.55 (p 0.067) | 58 / 123 |
| Ridge | 0.45 (p 0.071) | 0.30 (p 0.18) | 58 / 116 |
| MLP | 0.49 (p 0.064) | 0.30 (p 0.21) | 56 / 117 |
| CNN+TF | 0.48 (p 0.079) | 0.35 (p 0.17) | 55 / 118 |
| LightGBM | 0.34 (p 0.18) | 0.13 (p 0.33) | 53 / 115 |

The signal is real at the book level, but three facts shape the monetisation work. First, turnover of about 120 per
year in book (b) costs about 12% a year at 10 bps, more than the gross spread in quiet years. Second, most of the
cumulative net return was earned in 2009 and the curves are flat or falling after 2011 (`figures/overnight/fig_signal_pnl`),
which matches the subperiod IC (about 0.04 in 2006-10, 0.02 in 2011-15). Third, the IC term structure and the
horizon study say the information lasts about 5 days, so slower trading (wider bands, partial rebalancing towards
the target, or a turnover penalty) should cut cost faster than it cuts alpha. An active or beta-neutral objective
with a turnover penalty is the natural next rung.

A first exploratory grid (`scripts/turnover_study.py`, `results/monetisation/turnover_grid.csv`) varies the
holding period of each tranche (1 to 20 days) and an EMA smoothing of the signal (half-life 0 to 10 days), and
keeps gross return and turnover so that net Sharpe can be read at 0, 5, 10 and 20 bps. For the v2 long-short book
the gross Sharpe is 1.26 at 5-day holding and 1.56 at 1-day holding, so the signal is strong before costs and
costs take most of it. At 10 bps the current 5-day book (0.50) is already close to the best cell (0.55, half-life
1 day), so smoothing adds little. At 20 bps every fast book loses money and only slow books stay near zero
(0.26 at turnover 22 per year). The right speed therefore depends on the cost assumption, which should be fixed
before the monetisation tests. The grid is in-sample on the development period, so any cell chosen from it needs
its own test.

The same grid with the random-feature ridge trained on 1, 3, 5, 10 and 20-day labels tests whether a slower label
gives a cheaper signal. It does not. With 5-day holding the long-short gross Sharpe is 1.44 (1-day label), 1.42
(3), 1.38 (5), 1.15 (10) and 0.66 (20), so the longer labels lose the short-horizon part of the alpha that pays for
the trading. At 10 bps the 5-day label stays best (0.55). At 20 bps the 10-day label held 20 days is the least bad
long-short book (0.19 against 0.08 for the 5-day label), a difference far inside the noise. Slower trading of the
5-day signal is therefore a better lever than a slower label.

Two facts about where the alpha sits (`scripts/ic_by_liquidity.py`, `results/diagnostics/ic_by_liquidity.csv`)
help the cost model. Within terciles of trailing 20-day dollar volume, v2 has IC 0.026 in the least liquid third,
0.031 in the middle and 0.035 in the most liquid third (all p <= 0.001), so the alpha is not a small-name effect and
is largest where trading is cheapest. Demeaning the signal within sectors every day keeps most of it (0.028 against
0.031), so a sector-neutral book loses little. The same rise with liquidity holds for ridge and the deep models. The
deep models are below v2 in every tercile, with the largest gap in the middle and most liquid terciles (0.006 to
0.007), but in the least liquid tercile the MLP (0.0252) is level with ridge (0.0247).

*Figure `fig_turnover`. Net Sharpe ratio of the v2 long-short quintile book, 2006-2015. (a) Without smoothing,
against the holding period of each tranche, for four cost levels per unit of turnover. (b) Every combination of
holding period (1 to 20 days) and EMA half-life (0 to 10 days) at 10 and 20 bps, against annual turnover. Circles
mark the current book. One point (1-day holding, no smoothing, 20 bps, Sharpe -3.0) lies below the plotted range.*

## Risk-model study (for the portfolio stage)

502 rebalances every 5 days, PIT top-100, holding t+2 to t+6. Long-only GMV with 2% name and 25% sector caps:
only the weekly baseline covariance is significantly worse (+5% variance against NLS, p = 0.003). All daily
estimators (sample, Ledoit-Wolf, NLS, Hao's Det, Diffusion and E2E denoisers, IPCA) are within 1% of NLS because the
2% cap binds on about 54 names. Unconstrained GMV: NLS and the deep denoisers beat Ledoit-Wolf by 8 to 11% of
variance (p < 0.001) but none beats NLS (E2E closest, -3.2%, p = 0.08). Every estimator under-predicts risk in
2008-09 and 2011-12, which suggests a volatility-scaling layer. Covariances per date and estimator are saved in
`results/risk/cov/` (read with `load_covs` in `scripts/run_risk_study.py`).

## Files for the morning

- Signals (dates x tickers, z-scored, dev 2006-2015): `results/signals/` with `v2_ridge_rfridge_w8`, `ridge_w8`,
  `rfridge_w8`, `mlp_w8`, `cnn_tf_w8`, `lgbm_w8`, and horizon variants `h{1,3,5,10,20}_{ridge,rfridge}`.
- Horizon study (random-feature ridge, IC with its own horizon): 1 day 0.0156, 3 days 0.0249, 5 days 0.0303,
  10 days 0.0300, 20 days 0.0298. The 5-day IC is reached by day 5 and does not grow with the horizon, so holding
  longer than 5 days spreads the same information thinner.
- PnL inputs for monetisation: `results/pnl/` (R9-setting summaries per signal, `signal_longshort.csv`),
  `results/monetisation/turnover_grid.csv` (gross return and turnover for every signal, smoothing half-life and
  holding period, net Sharpe at 0, 5, 10, 20 bps), `results/diagnostics/ic_by_liquidity.csv`, covariances per
  rebalance and estimator in `results/risk/cov/` and `results/risk/budget600/cov/` (read with `load_covs` in
  `scripts/run_risk_study.py`). The signal and PnL parquet files are git-ignored (large) but on disk.
- Decision tables: `results/modules/` (moduleA_w8, window_ridge, moduleBD_w8, fvae_w8, blends, adoption_path,
  rf_curve, seeds20_w8, expanding_like_for_like).
- Diagnostics: `results/diagnostics/`. Figures: `figures/overnight/`. Notebooks: the ladder notebook (Parts 1-9) and
  `alpha_research.ipynb` Parts 1 (factors) and 2 (deep models).

## Figure index for the slides

All at 600 dpi, PNG and PDF, under `figures/`.

- Baseline repair (`notebook/`): fig1_universe, fig2_baseline_target, fig3_feature_ic, fig4_covariance,
  fig5_ladder (IC and net Sharpe per rung), fig6 and fig7 equity curves.
- Factors (`alpha/`): fig1_set_sizes, fig2_selection_paths, fig3_selection_stability, fig4_set_ic.
- Deep models (`alpha/`): fig5_module_a, fig6_learning_curve, fig7_capacity, fig8_adoption_path, fig9_tune_vs_dev,
  fig10_timing.
- Overnight extras (`overnight/`): fig_moduleA_w8, fig_window_ridge, fig_moduleBD_w8, fig_fvae_w8,
  fig_expanding_like_for_like, fig_diag_* (learning curve, capacity, gap by year, tune against dev),
  fig_sim_capacity, fig_sim_snr and fig_sim_drift (simulated learning curves), fig_placebo, fig_timing_checks,
  fig_signal_pnl, fig_turnover, risk_gmv_vol and risk_bias_time (also `_budget600`).

## Open issues

- S2 has only 3 factors in 2015. Tested at 05:40: the union of each year's set with the previous year's (set
  `S2u2`, 47 factors in 2015) is not better, ridge 0.0252 against 0.0270 (two-sided p = 0.54), random-feature
  ridge 0.0278 against 0.0303 (p = 0.34), and in 2015 itself the union does worse (-0.012 and -0.017 against 0.002
  and 0.004). The weak 2014-15 IC is common to both sets, not a consequence of the small set. S2 is kept.
- Tuning folds use 4-year windows while the adopted window is 8 years, so the deep hyperparameters were not retuned
  for the longer window.
- The ladder R0 reproduction on 2018-2020 is quoted from the run log, its result files were not kept.
- Not run: training on a wider universe (top 200 or 300 by dollar volume) and evaluating on the top 100, the
  direct real-data test of the data-limited explanation. It needs the feature cache rebuilt with ranks inside the
  wider universe.
- The DL risk denoisers first ran with a reduced step budget because the GPU was shared. The full-budget rerun
  (Det 1500 steps, Diffusion 3000 steps, E2E 200 steps, 3 seeds, finished 07:13, `results/risk/budget600/`) gives
  the same conclusions: capped GMV volatility 0.1764 to 0.1771 for every daily estimator, unconstrained GMV Det
  0.1235, Diffusion 0.1242, E2E 0.1218 against NLS 0.1238 (p against NLS 0.60, 0.62, 0.078), all better than
  Ledoit-Wolf (p <= 0.0003). Figures with the suffix `_budget600`.

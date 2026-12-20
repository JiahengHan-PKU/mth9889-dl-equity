# Overnight plan: alpha research and deep-learning modelling (about 9 hours)

Start after the development-period ladder finishes (about 01:15). Everything runs unattended in tmux on the DGX Spark.
The holdout (2016-01 to 2020-11) is not touched. Each phase has a time box; when a box is exceeded, the
lowest-priority candidates of that phase are dropped (they are listed last) and the plan moves on.

## Fixed rules

**Reference pipeline.** R9 of the ladder:
- point-in-time top 100, total returns;
- label = FF5 residual from the close of t+1 to the close of t+6;
- signal every day, daily book of five tranches held five days;
- one-day execution lag, Ledoit-Wolf, return-unit expected returns.

Monetisation stays fixed tonight. Every alpha decision is judged on the daily rank IC against this label over the
development period, 2006-01-01 to 2015-12-21.

**Tests.**
- Stationary block bootstrap: automatic block length, 10,000 resamples.
- Pairs are aligned on common dates. Labels overlap across days, and the block bootstrap accounts for that.
- Replacing a module:
  - all candidates plus the current component are compared;
  - the leader is the highest mean IC;
  - any candidate whose IC is not significantly below the leader's (one-sided paired p >= 0.05) is tied with it;
  - among tied candidates, the simplest is adopted.
- Adding a module: adopted if one-sided paired p < 0.10 against the current pipeline.
- Every adoption is also compared with the strongest non-deep benchmark of phase 3, and that result is reported.

**Simplicity order, fixed now.** Simpler first; ties go to the earlier entry.
1. Feature sets: fewer features is simpler.
2. Models: ridge, random-feature ridge, LightGBM, baseline ensemble, MLP, LSTM, GRU, TCN, CNN+Transformer, temporal
   Transformer, GRU-ODE.
3. Within a family: fewer parameters is simpler.
4. Relation modules: none, neighbour-mean features, gated GAT, cross-sectional attention, hypergraph.

**Registry and logging.** Every run appends one row to `results/registry.csv`:
- experiment id, phase, module, candidate, feature set, parameters;
- mean IC, CI, p-value against the current pipeline and against the leader;
- decision, runtime, git-free config hash.

Logs go to `logs/<phase>.log`. Nothing is deleted. Rejected candidates stay in the registry and in the report.

**Look-ahead guard.**
- The walk-forward trainer asserts, for every training row, that the label ends before the decision date (with
  the embargo).
- New feature code passes the truncation test before use.
- The final signal of each module gets the IC term structure and delay-profile checks.

**Hyperparameters.**
- Tuned once per model family, before the development period, with Optuna (TPE, median pruner).
- Objective: mean IC over three folds, each with 2 seeds:
  - train 1999-2002, validate 2003;
  - train 2000-2003, validate 2004;
  - train 2001-2004, validate 2005;
  - a 6-day embargo between training and validation in every fold.
- Small search spaces centred on the values in the papers.
- At most 30 trials or 20 minutes per family, with 6 trials in parallel on the GPU.
- The chosen values are frozen. The development years are never used for tuning.
- The number of epochs is fixed during tuning (median best epoch over the folds), because a one-year validation IC
  is too noisy to stop each refit (Hao, E05: correlation +0.04 with out-of-sample IC).

**Walk-forward for all models.**
- Refit once a year (10 refits) on a rolling 5-year window ending 6 days before the first decision of the year.
- 5 seeds averaged for deep models.
- Scores are cross-sectionally standardised each day.

**Resources.**
- Factor work uses 16 CPU processes.
- Deep models use the GPU with 4 data workers.
- BLAS is single-threaded in every worker.

## Phase 0. Close step 1 (00:00 to 00:40)

- R9 finishes. Write `ladder_report` tables and figures:
  - IC and Sharpe per rung with CIs;
  - paired two-sided tests of each rung against the previous one;
  - equity curves of R0, R3, R7, R9.
- Write notebook Parts 4 to 9 for the ladder, and run the notebook end to end with nbconvert.
- Truncation test of the whole R9 walk-forward signal: three cut dates, a one-year window around each cut.
- Freeze R9 as pipeline v0.

## Phase 1. Factor pool (00:40 to 01:30, CPU)

- Compute Hao's 284 factors **daily** by calling his family functions through `use_hao_modules()`.
  - His panel cache is rebuilt in `researchers/jiaheng/cache/hao_panel`; nothing is written under `researchers/hao`.
  - Families are computed in parallel. The output is a float32 cube of factors x days x tickers (about 3.3 GB),
    stored as a memmap.
- Preprocessing inside the PIT universe each day:
  - cross-sectional rank-gauss;
  - clip to [-3, 3];
  - missing values set to 0;
  - coverage flag.
- Truncation test on the whole pool: two cut dates, every family recomputed on scrambled futures.
- Coverage and correlation summary.

## Phase 2. Factor selection (01:30 to 03:30, CPU, concurrent with phase 3)

**Selection protocol.** Selection is redone each year from 2006 to 2015. It uses only the 5-year training window of
that year's refit, with the embargo. All evaluation uses the next year out of sample.

**Feature sets.**

| Set | Rule |
|---|---|
| S0 | the 21 baseline features |
| S1 | all 305 (284 + 21) |
| S2 | features whose univariate daily IC differs from zero in the window: two-sided bootstrap, Benjamini-Hochberg at q = 0.10; sign aligned |
| S3a | the user's tournament: pairwise paired bootstrap of univariate IC within S2, rank by wins, greedy add to a ridge model; keep a feature if the one-sided p of the IC gain is below 0.05 |
| S3b | conditional forward stepwise within S2: at each step add the feature with the largest ridge IC gain; keep it if p < 0.05 / (number remaining); stop at the first failure |
| S4 | clustered stability selection: hierarchical clustering of the S1 correlation matrix (cut at 0.7), lasso and LightGBM on 50 block-bootstrap subsamples, keep a cluster's best member if selected in at least 70% of subsamples |
| S5 | embedded deep selection: an MLP with stochastic gates (Yamada et al. 2020) on S1, keep gates open at the end of training |

**Fast evaluation.**
- The sets are compared with ridge and with LightGBM (GPU), each on the same walk-forward.
- Ridge and LightGBM are refit every 5 days, like R9.
- The winning set is confirmed against S0 with the baseline ensemble, which is slow, so it is run once.

**Figures.**
- The S3a and S3b paths: IC with CI against the number of features, annotated with the added feature.
- Selection stability: a feature-by-year heat map.
- IC of every set with CIs.

**Decision.** The replacement rule, with "fewer features" as the tie-breaker. The result is pipeline v1. If phase 2
is late at 03:30, phase 4 starts on S1 and S2, and the winner is substituted when it arrives.

## Phase 3. Deep-learning infrastructure and strong baselines (01:00 to 03:30, GPU)

**Infrastructure.**
- Tensors for every day: features (100 x F), sequences of the last L days of features and of the FF5 residual,
  mask, label.
- PyTorch trainer:
  - bf16 autocast;
  - batches of 32 days (a full cross-section per day);
  - the loss is selectable among IC (Pearson per day), WPCC and MSE;
  - per-day CSNorm at the output;
  - several seeds trained at once.
- Optuna driver, walk-forward driver, registry writer.
- Unit tests:
  - the embargo assertion;
  - truncation of a deep score;
  - deterministic seeds.

**Strong non-deep benchmarks**, judged under the same rules:
- LightGBM on the v0 features, then on v1;
- random-feature ridge (Kelly, Malamud and Zhou): sin/cos features with gamma in {0.5, 1, 2},
  P in {1e3, 1e4}, ridge on a log grid; kernel form when P exceeds the number of rows.

## Phase 4. Module A: per-stock encoder (03:30 to 06:30, GPU)

The input is the v1 features, plus each stock's own 30 to 60-day history where the model is sequential. All models
are small. For each one: Optuna on the pre-2006 folds, then the 10-refit, 5-seed walk-forward.

| Priority | Candidate | Notes |
|---|---|---|
| 1 | MLP | 1 to 2 layers, the deep baseline |
| 2 | GRU | Hao's encoder, retested with daily signals and a lag |
| 3 | LSTM | required family |
| 4 | TCN | dilated causal convolutions |
| 5 | CNN+Transformer | on the 30-day residual path, as in Guijarro-Ordonez, Pelger and Zanotti: 2 causal conv layers of 8 filters, one encoder layer with d = 8 and 4 heads, dropout 0.25, no positional encoding, last-row readout |
| 6 | Temporal Transformer | PatchTST-style |
| 7 | GRU-ODE | Neural ODE variant, required family |

Rows 1 to 4 combine with the features. Rows 5 to 7 are used as an extra branch next to the MLP.

**Decision.** The replacement rule within module A. The candidates are also compared with LightGBM and with
random-feature ridge. The result is pipeline v2.

**Diagnostics:**
- train, validation and test IC per refit;
- learning curves;
- seed dispersion;
- parameter counts.

## Phase 5. Modules B and D (06:30 to 08:00, GPU)

**B. Relations.** Each step is an additive module on v2.
1. Neighbour-mean features: the mean of the neighbours' features over a graph made of the same GICS industry group
   and the kNN (k = 6) on the trailing 252-day residual correlation. The graph uses data before t only and is
   refreshed monthly. This is the cheap pre-test.
2. Gated GAT: separate self and neighbour weights, one or two layers, a gate initialised at zero, DropEdge 0.2,
   and a market node. Run only if step 1 shows any gain (p < 0.25) or there is time.
3. Cross-sectional attention and the FactorGCL-lite hypergraph are deferred to tomorrow.

**D. Heads and loss.**
1. A multi-task head that predicts return and 5-day realised volatility, as an additive module. The volatility
   output is kept for tomorrow's monetisation.
2. Loss swap on the current best: IC loss, WPCC and MSE, under the replacement rule.

The result is pipeline v3.

## Phase 6. Consolidation (08:00 to 09:00)

- Leave-one-out ablation of every adopted component of v3 (paired two-sided tests).
- Look-ahead checks of the v3 signal:
  - the IC term structure over offsets of -5 to +10 days;
  - the delay profile with the first-step test;
  - truncation at three cuts.
- Overfitting summary:
  - the train, validation and test IC gap;
  - IC by year;
  - seed variance.
- Morning report `docs/overnight_report.md` containing:
  - one table per phase with every candidate;
  - the adoption path v0, v1, v2, v3;
  - figures with captions;
  - open issues.

Figures go to `figures/overnight/`. Factor and deep-learning sections are added to the notebook tomorrow, after
review.

## Added at 02:10: blend test and diagnosis of the deep models

Interim result: on S2 no deep encoder beats ridge (ridge 0.0212, MLP 0.0179, CNN-TF 0.0178, LSTM 0.0143, p of
ridge better 0.01 to 0.03), and an expanding window lifts ridge to 0.0257. The instructor does not require the
deep model to win, so if it keeps losing we explain why. Two additions:

- Blend test (addition rule). Ridge plus a deep component (MLP, the average of MLP, CNN-TF and GRU, and LightGBM
  as a non-deep control). The blend weight is chosen on the tuning years 2003-2005 from out-of-sample scores of
  those years (`run_dl.py --stage T`), frozen, and tested on dev with a one-sided paired bootstrap, p < 0.10.
- Missing family added: a cross-sectional Transformer (attention over all stocks of the day, `relation=csattn`).
- Diagnosis, run whatever the blend result:
  - selection over-fit: tuning-year IC against dev IC per family (complex models win on tuning years and lose on
    dev);
  - learning curve: dev IC against the training window (3, 5, 8 years and expanding) for ridge and MLP, to see
    whether the deep model is data-limited;
  - capacity curve: MLP width (and random-feature ridge width) against dev IC;
  - seed dispersion: IC of single seeds against the 5-seed average;
  - orthogonal information: correlation of deep and ridge scores, and the IC of the deep score after projecting
    out the ridge score each day;
  - where the gap comes from: IC difference by year and by market-volatility regime, and the effect of the thin
    late-year feature sets (S2 has 3 features in 2015);
  - signal-to-noise: the theoretical ceiling of a 5-day cross-sectional IC given the univariate ICs, and the
    effective number of independent observations per refit.

## Deferred to tomorrow

- FactorGCL-lite and FactorVAE retest.
- Risk-model module:
  - conditional autoencoder or IPCA covariance;
  - diffusion or flow-matching resampling (Missaoui 2025);
  - NLS.
- Monetisation:
  - holding length and horizon;
  - beta-neutral constraint;
  - cost-aware optimiser;
  - volatility-scaled sizing from the head of phase 5.
- Holdout run of the final pipeline and of the baseline.
- Slides.

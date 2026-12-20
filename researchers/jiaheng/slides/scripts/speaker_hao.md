# Speaker notes for Hao: research framework, features and deep alpha models (slides 8 to 17)

About 7.5 minutes for ten slides. Read the script as written. Words in **bold** are the ones to stress. Slide and appendix numbers match `slides/main.pdf` as of December 20. If a slide is added before yours, the numbers shift but the order stays the same. Every appendix is one click away from the button in the lower right corner of the slide, and every appendix has a back button.

Part 1 is the script. Part 2 lists likely questions with short answers. Part 3 is documentation for your agent, with the code and result files behind every number.

## Part 1. Script

### Slide 8. Improving the pipeline one module at a time (50 seconds)

> Thank you. Now that the baseline is correct, we can improve it. We split the pipeline into **four modules**: features, the alpha model, the covariance, and the portfolio with its execution.
>
> The bottom row is the incumbent, the corrected baseline that we call **v0**: the 21 baseline features, the ElasticNet, random forest and XGBoost ensemble, Ledoit-Wolf on returns, and a long-only max Sharpe book.
>
> Above each incumbent are the candidates we tried. A candidate **replaces one module** while everything else stays fixed. Features and alpha models are judged by the daily rank IC, the covariance and the portfolio by the daily net PnL.
>
> A candidate replaces the incumbent **only if it wins an A/B test**. The next slide shows that test. I will cover the first two modules, features and the alpha model.

Must say on slide 8:

- One module changes at a time, everything else is held fixed, so every gain can be attributed to one change.
- v0, the corrected baseline, is the incumbent that every candidate has to beat.
- Features and alpha models are judged by the daily rank IC, risk and portfolio modules by net PnL.

### Slide 9. The A/B test behind every change (50 seconds)

> Every test runs on the development years **2006 to 2015**, walk-forward and out of sample. We run the incumbent A and the candidate B on the same days and take the daily difference d t, B minus A.
>
> The example in the middle compares our final alpha model with v0. The difference is positive on average, d bar is **0.0145**. Is that luck? We resample **whole blocks of consecutive days**, which keeps the serial dependence of the daily series, recompute the mean many times under the null, and read off a one-sided p-value. Here p is **0.007**, so B is accepted.
>
> The block length comes from the **Politis-White** rule, here about 15 days. A test that ignores the autocorrelation would understate the standard error by 42 percent and give p-values that are too small.
>
> If several candidates beat A but not each other, we keep the **simplest** one. This rule decides a lot in the deep models later.

Must say on slide 9:

- The test is paired: A and B run on exactly the same days, so market noise common to both cancels in d t.
- Blocks of days, not single days, are resampled, because daily IC differences are autocorrelated.
- The example is the final result: d bar 0.0145, p 0.007, the deep alpha beats v0.
- Ignoring the autocorrelation would understate the standard error by 42 percent.
- Ties go to the simplest model. This rule picks the small MLP later.

### Slide 10. Feature families (40 seconds)

> We start with the features. The pool has **305 features**: the 21 baseline features plus 284 daily factors in seven families.
>
> Momentum and reversal, volatility and tails, price position and candlesticks, volume and liquidity, technical indicators, 106 formulaic alphas, and relations between stocks through their sector and correlation peers. Each family has an economic story, listed under its name, and an appendix with its formulas and sources.
>
> Every feature uses data **up to day t only**. We checked this by recomputing every feature on data cut at t and confirming that nothing changes.

Must say on slide 10:

- 305 features, the 21 baseline features plus 284 daily factors in seven families.
- Every family has an economic story and an appendix with formulas and sources (A5 to A11).
- No look-ahead: all 284 factors were recomputed on data truncated at two cut dates (June 2006 and March 2012), and all 568 checks change zero values.

### Slide 11. Feature selection rules (50 seconds)

> With 305 features, choosing them one by one would give us far too many degrees of freedom, and we would overfit the test period. So we compare **selection rules, not single features**. Each rule is rerun every year on that year's 5-year training window.
>
> S1 keeps everything and lets the model decide through regularization. S2 keeps a feature if its mean daily IC is **significantly different from zero**, with a Benjamini-Hochberg correction for the many tests. S3 runs a tournament of paired tests and adds features greedily to a ridge model. S4 clusters correlated features and keeps a feature only if lasso and XGBoost pick it in 70 percent of subsamples.
>
> From left to right the rules filter **more and more aggressively**.

Must say on slide 11:

- We test rules, not features, to avoid a search over 2 to the power 305 feature sets.
- Each rule is rerun every year on the past five years only.
- S2 is the univariate significance filter with a false-discovery correction, it ends up adopted.

### Slide 12. Selection rules inside the baseline (45 seconds)

> To compare the rules we change **only the selection rule** and keep everything else fixed, with ridge and with the baseline's XGBoost.
>
> On the left, **S2 wins with both models**. Its IC is about 0.018 to 0.020, against 0.005 to 0.009 for the baseline features, with p-values of 0.005 and 0.001. So S2 is adopted, and it is frozen for everything that follows.
>
> S3 and S4 keep only 3 to 8 features and lose information. S1 keeps all 305 and adds noise.
>
> On the right you see the size of the S2 set. It **shrinks over time**, from 167 features in 2006 to 3 in 2015. We come back to this.

Must say on slide 12:

- Only the selection rule changes, the comparison is inside the corrected baseline with two different models.
- S2 wins with both ridge and XGBoost, p 0.005 and 0.001 against the baseline features, so the result does not depend on the model.
- Too aggressive filters (S3, S4) lose information, no filter (S1) adds noise. The middle ground wins.
- S2 shrinks to 3 features by 2015. Flag it now, slide 15 shows its consequence.

### Slide 13. Deep encoders we compared (45 seconds)

> Now the alpha model. Each encoder maps the inputs of a stock on a day to a score, and we train it to **maximize the daily rank IC** directly, with a correlation loss.
>
> We tried four families. The **MLP** mixes today's S2 features nonlinearly. **Recurrent** models, LSTM, GRU, TCN and a neural ODE, read each stock's last 20 to 60 days of returns and volume. **Attention** models, a Transformer and the CNN-Transformer of Guijarro-Ordonez and coauthors, pick which past days matter. **Relational** models, graph attention and graph convolution, let a stock learn from its industry and correlation peers.
>
> The buttons below lead to one appendix per family with the architecture and the equations.

Must say on slide 13:

- Four families cover the options in the assignment: feed-forward, recurrent and temporal, Transformer and attention, graph neural networks.
- All encoders are trained with the same IC loss, the daily correlation of the score with the label, because the portfolio only uses the ranking.
- Every family has an appendix with its architecture and equations (A15 to A18), and A19 lists the search space and frozen values.

### Slide 14. Encoder comparison (50 seconds)

> Every encoder gets the **same treatment**: S2 features, hyperparameters tuned with Optuna on 2003 to 2005 and then frozen, and yearly refits on an 8-year window from 2006 to 2015.
>
> All encoders beat v0, whose IC is 0.014. The leader is an MLP of width 512 at **0.027**. But look at the last column: no encoder is significantly worse than the leader, **every p-value is above 0.06**, and plain ridge regression reaches the same 0.027.
>
> Since they all tie, the simplicity rule picks the **small MLP**, width 32, with about 2 thousand parameters instead of half a million.

Must say on slide 14:

- Same protocol for every encoder: S2, Optuna on 2003 to 2005 then frozen, yearly refits on an 8-year window.
- Every deep model beats v0 (IC 0.022 to 0.027 against 0.014), most of them significantly (p against v0 from 0.012 to 0.09).
- No encoder beats another: all p-values against the leader are above 0.06.
- Ridge with 168 parameters ties the best network with 528 thousand. This is the most important observation of the deep-model part.
- The simplicity rule therefore keeps the small MLP, about 2 thousand parameters.
- Sequence models (LSTM, GRU, TCN, neural ODE) are the weakest group, about 0.023, and have the worst 2014 to 2015 values.

### Slide 15. Why bigger networks do not help (50 seconds)

> Why does more capacity not help? We looked inside the MLP family.
>
> On the left, the small MLP is **almost linear**: its scores have a rank correlation of 0.93 with ridge, and the part that ridge cannot explain carries an IC of only 0.003. Wider networks learn more nonlinear signal, the orange bars grow, but they **lose about as much linear signal**, the gray bars grow too. The two effects cancel.
>
> The deeper reason is the signal-to-noise ratio. An IC near 0.03 means the score explains about **0.1 percent** of the cross-section of returns. There is too little signal to feed millions of parameters.
>
> On the right, by year, in 2014 and 2015 the S2 set has only 47 and 3 features, and **every model falls to zero**, while v0 on its fixed 21 features keeps 0.016.

Must say on slide 15:

- The small MLP is almost a linear model, rank correlation 0.93 with ridge, only 0.003 of IC beyond ridge.
- Wider networks add nonlinear signal (orange bars grow) but lose the same amount of linear signal (gray bars grow), so the IC stays flat.
- The signal is weak: an IC of 0.03 explains about 0.1 percent of the cross-section, too little to fit millions of parameters.
- Single years are noisy, the standard errors are 0.01 to 0.02 per year, so only the overall pattern matters.
- In 2014 and 2015, with 47 and 3 features, every deep model falls to zero while v0 keeps 0.016. The weakness of the deep models at the end comes from the feature set, not the networks.

### Slide 16. Bagging, boosting and blending (45 seconds)

> Finally we combined models in three ways. **Bagging** trains 20 networks, each on a block bootstrap of the training days. **Boosting** fits ridge first and a network on its residual. **Blending** mixes the deep score with v0.
>
> Only one passes the test: **bagging the small MLP**, IC 0.028, against 0.026 for twenty seeds on the same data, p equals 0.033. Since bootstraps beat seeds with the same network, the gain comes from **diverse training data**, not from capacity. Boosting and blending raise the IC a little, but none reaches p below 0.05, so they are not adopted.
>
> Our final alpha is therefore the bagged small MLP, with IC **0.028, twice v0**, and the p-value of 0.007 that you saw on slide 9.

Must say on slide 16:

- Bagging is the only combination that passes the test: 0.0282 against 0.0263 for seeds, p 0.033.
- Bootstraps beat seeds with the same network, so the gain comes from diverse training data, not capacity. Bagging a network of width 1024 does not help (p 0.35).
- Boosting on ridge residuals reaches 0.028 but misses p below 0.05 (best p 0.093), blending with v0 reaches 0.029 but p is 0.17.
- The adopted alpha is the bagged small MLP: IC 0.028, twice v0, p 0.007 against v0.

### Slide 17. Is the deep signal real? (40 seconds)

> To sum up the alpha, on the left is the path from v0 to our final model. Each bar adds one change. S2 with the small MLP is not yet significant on its own. The **8-year window** gives the largest step, p 0.001, and seeds and bagging add smaller but significant steps. We end at **0.028, twice v0**.
>
> Is this real, or can our pipeline find signal in anything? On the right we trained the same bagged model **100 times on shuffled labels**, permuted across stocks within each day. The IC is zero on average and at most 0.015, far below the real 0.028. The signal is **not an artifact** of the pipeline, p equals 1 over 101.
>
> I now hand over to Jiaheng for the risk model, the portfolio and the results.

Must say on slide 17:

- Every step of the path is an A/B test against the step before, p values under the bars.
- The 8-year window is the largest gain (0.0179 to 0.0256, p 0.001).
- 100 placebo runs with shuffled labels: mean 0.0002, maximum 0.0151, real 0.0282, p = 1/101.
- Hand over to Jiaheng.

### If a short version is needed (about 5 minutes)

Skip the third paragraph of slide 9, read only the first and last paragraph of slide 11, and on slide 15 read only the first two paragraphs.

## Part 2. Likely questions and answers

### The A/B test

**Why a block bootstrap and not a t-test?** Daily IC differences are autocorrelated. An i.i.d. test treats 2,510 days as independent and understates the standard error, by 42 percent in our example. Resampling blocks of consecutive days keeps that dependence (appendix A2).

**How is the block length chosen?** By the Politis and White (2004) rule with the Patton, Politis and White (2009) correction, computed on A, B and the difference, taking the largest. We check that the bootstrap SE has reached its plateau at that length (appendix A3, Figure A1(b)).

**Why one-sided?** The question is whether the candidate is better than the incumbent. The null hypothesis is that the mean difference is at most zero.

**You ran many tests. What about multiple testing?** Each module has a small set of candidates and we adopt only at p below 0.05, with ties going to the simplest. Inside S2 the feature tests use Benjamini-Hochberg at q = 0.10. The holdout 2016 to 2020 was not used for any decision, it is shown at the end of the talk as a single out-of-sample check.

**Why is "simpler" a valid tie-breaker?** If two models are statistically equal on ten years, the one with fewer parameters is less likely to be overfitting and is easier to explain and maintain. It is the same logic as the one-standard-error rule in cross-validation.

### Features

**Where do the 284 factors come from?** They are Hao's factor library, computed daily with his code (`researchers/hao/factors.py`), covering momentum (Jegadeesh and Titman), low volatility and lottery effects (Ang et al., Bali et al.), liquidity (Amihud), technical indicators (Wilder and others), Kakushadze's 101 formulaic alphas and network momentum. Each family appendix (A5 to A11) lists formulas, parameters and sources.

**How do you know there is no look-ahead in the features?** Every feature is recomputed on data truncated at a cut date and compared with the full-sample value up to that date. All 284 factors were checked at two cut dates (June 2006 and March 2012), and all 568 checks change zero values. The check is `researchers/jiaheng/scripts/check_factor_pool_lookahead.py`.

**Why compare rules instead of features?** Testing 305 features one by one on the test period is a search over 2 to the power 305 sets, which overfits. A rule is one decision that is applied the same way every year, using only the past five years.

**Why does S2 shrink to 3 features in 2015?** The 5-year window ending in 2014 contains few features whose IC is significantly different from zero after the false-discovery correction. Factor ICs fell in that period. When S2 is empty, which happens in some holdout years, we fall back to all features (S1).

**Why is S0 noisier than v0?** S0 uses the same 21 features but a single ridge or XGBoost model with a 5-year yearly refit, while v0 is the three-model ensemble refitted every 5 days. Ridge scores on these features are more persistent, so the bootstrap interval is wider.

### Deep models

**How were the hyperparameters chosen?** Optuna's TPE sampler, 24 trials per encoder, on three folds that validate 2003, 2004 and 2005, each trained on the four previous years. The search space is width 16, 32 or 64, depth 1 or 2, dropout 0 to 0.4, learning rate 2e-4 to 3e-3, weight decay 1e-5 to 1e-2, sequence length 20, 40 or 60 and 2 or 4 heads. The number of epochs is the best epoch of the validation curve. After that nothing is retuned on 2006 to 2015 (appendix A19).

**What exactly is the small MLP?** Two hidden layers of width 32 with GELU and dropout 0.26, a fusion layer, a linear head, and a daily cross-sectional z-score of the output. It is trained with minus the daily Pearson correlation as the loss, AdamW with learning rate 2.4e-3 and weight decay 6e-3, 4 epochs, 32 days per batch. It has 2.3 to 7.5 thousand parameters depending on the year's number of features (appendix A15).

**Why train on the IC and not on MSE?** The portfolio only uses the ranking of stocks on each day. MSE spends capacity on the level and on outliers. We tested MSE and a weighted correlation loss as one-switch changes, neither was better.

**What is the 8-year window and why 8?** Each year the model is refitted on the previous 8 years. We compared 3, 5 and 8 years and an expanding window with the same frozen hyperparameters. 8 years beats 5 for all four models tested (p from 0.001 to 0.006), and expanding ties 8, so we keep the fixed 8-year window (appendix A21).

**Did the width really not matter?** We swept the width from 8 to 2048, from 185 to 8.4 million parameters. The IC stays between 0.024 and 0.028, inside one confidence interval. Depth 1, 2 and 4 also tie (appendix A20).

**Why do recurrent models do worse?** They are about 0.004 below the leader but not significantly. Their extra input is the price and volume path of the last 20 to 60 days, much of which the momentum, reversal and volatility features in S2 already summarize. Trained on the sequence alone, without the S2 features, they reach only 0.013 (GRU), 0.013 (TCN) and 0.017 (CNN-Transformer).

**What is the 2014 to 2015 column?** The mean IC over the last two development years, when S2 keeps only 47 and 3 features. It shows how the models behave when the feature set collapses. Every deep model is near zero there, v0 keeps 0.016.

**What are seeds?** The number of networks with different random initializations that are trained for each refit. Their scores are averaged. Averaging 20 seeds removes most of the noise from initialization.

**How does bagging differ from seeds?** With seeds every network sees all training days. With bagging each network sees a different block bootstrap of the days, blocks of 21 days. Same network, same number of models, more diversity in the data. Bagging gains 0.002 in IC (p = 0.033).

**How was boosting done?** Ridge is fitted on the training rows, its in-sample residual becomes the label for the network, and the final score is 0.75 times the z-scored ridge score plus 0.25 times the z-scored network score. The weight was chosen on 2003 to 2005 from the grid 0, 0.25, 0.5, 0.75 (appendix A22).

**Why not adopt ridge plus boosting, it has the highest IC (0.0284)?** Its p-value against ridge is 0.09, but it ties the deep-only bag (p = 0.31 and 0.82). The project asks for deep models and the tie goes to the simpler one, the bagged MLP alone.

**Is the deep signal real or overfitting?** A placebo trains the same model on labels shuffled across stocks within each day. Over 100 runs the IC has mean minus 0.0001 and maximum 0.019, the real model has 0.026, so p = 1/101. For the bagged MLP the placebo maximum is 0.015 against 0.028.

**Did you try FactorVAE, multi-task, adversarial training, augmentation?** Yes, each as a one-switch change on the small MLP. None passed. FactorVAE gave 0.0235, a volatility head 0.0246, adversarial training 0.0203, feature jitter 0.0267 (p = 0.12, the closest).

**Your pipeline earlier had IC 0.041, why is it 0.028 here?** The two numbers come from different setups and are not directly comparable. Here the label is the daily FF5 residual return from t+2 to t+6, after a one-day execution lag, the models are refitted once a year on a rolling window, features come from the S2 rule, and the period is 2006 to 2015 only. All numbers on these slides share one setup, so the comparisons between them are fair.

**Which features matter most?** By permutation importance, short-term reversal and oscillators: rccd, kdj_k, ddi_13, rev_2w, rev_1w and the distance to the 52-week high, then Alpha101 formulas 024, 019 and 084. The largest single drop is 0.0036, about an eighth of the IC, so the signal is spread over many features.

## Part 3. Documentation for your agent

Give this part and the repository to your agent and ask it to explain each point with the code. All paths are relative to the repository root `mth9889-dl-equity/`. Your own folder `researchers/hao/` is imported unchanged, never edited.

### Overview documents

- `researchers/jiaheng/docs/deep_only_report.md`: the full account of the deep alpha stage, every module decision with its IC and p-value, ensembles, placebo and feature importance. Read this first.
- `researchers/jiaheng/docs/overnight_report.md`: the earlier report, kept for history (it still treats ridge as an adoptable model).
- `researchers/jiaheng/notebooks/systematic_equity_strategy.ipynb`: the notebook version of the whole pipeline.
- Slides: `researchers/jiaheng/slides/sections/protocol.tex` (slides 8 and 9), `features.tex` (10 to 12), `alpha.tex` (13 to 16). Appendices: `app_protocol.tex`, `app_features.tex`, `app_arch.tex`, `app_alpha.tex`. Build with `cd researchers/jiaheng/slides && ./build.sh`.

### Slides 8 and 9: the framework and the A/B test

- Paired one-sided test used everywhere: `src/eqdl/stats/hypothesis.py`, `paired_bootstrap_test`.
- Stationary bootstrap indices (Politis and Romano 1994): `src/eqdl/stats/indices.py`, `stationary_bootstrap_indices`.
- Block length (Politis and White 2004 with the Patton, Politis and White 2009 correction) and the SE plateau check: `src/eqdl/stats/block_length.py`, `politis_white_block_length` and `select_block_length`.
- Slide 17: `researchers/jiaheng/slides/figures/fig_checks.py` (adoption path with step p-values, output `results/dl/ladder_table.csv`, and the 100 placebo runs in `results/dl/placebo/ic_P_A_mlp_S2_w8_bag20_*.parquet`).
- Figures: `researchers/jiaheng/slides/figures/fig_ab.py` (slide 9, bagged MLP against v0, d bar 0.0145, p 0.007) and `fig_block.py` (appendix A3, block length 15, i.i.d. SE 0.00339 against block SE 0.00583).
- Module-by-module search as pseudocode: appendix A4 in `app_protocol.tex`.
- v0 daily IC: `researchers/jiaheng/results/ladder/dev/R9.pkl`.

### Slides 10 to 12: features and selection

- Factor pool, built from `researchers/hao/factors.py` through `eqdl.paths.use_hao_modules()`: `researchers/jiaheng/scripts/build_factor_pool.py`, output in `data/interim/factor_pool/` (values, meta with family and reference). Look-ahead check: `scripts/check_factor_pool_lookahead.py`, result `researchers/jiaheng/results/lookahead_factor_pool.csv`.
- Alpha panel (features, label, universe mask, dates): `src/eqdl/alpha/panel.py`, `build_alpha_panel`.
- Selection rules: `src/eqdl/alpha/selection.py` (`univariate_significant` for S2, `tournament_greedy` for S3, `clustered_stability` for S4, `forward_stepwise` for S3b). Driver: `researchers/jiaheng/scripts/run_factor_selection.py`.
- Selected sets per year: `researchers/jiaheng/results/factors/sets.json` (development) and `sets_holdout.json`. Per-year feature lists: `results/factors/features_<year>.csv`.
- Figure 3 and Table A14: `researchers/jiaheng/slides/figures/fig_selection.py`, which writes `results/factors/selection_table.csv`.
- Family appendices A5 to A11 with formulas matching `factors.py`: `researchers/jiaheng/slides/sections/app_features.tex`.

### Slides 13 to 16: deep alpha models

- Architectures: `src/eqdl/dl/models.py` (`AlphaNet`, `FeatureMLP`, `TCN`, `CNNTransformer`, `TemporalTransformer`, `GRUODE`, `GatedGAT`, `GatedGCN`, `FactorVAEHead`, `cs_norm`). Appendices A15 to A18 follow this file.
- Training: `src/eqdl/dl/train.py` (`ic_loss` and the other losses, AdamW with a one-cycle schedule, the block bootstrap for bagging with 21-day blocks, the placebo switch).
- Walk-forward and Optuna: `src/eqdl/dl/runner.py` (`tune`, `evaluate_trial`, `walk_forward_dl`). Data and graphs: `src/eqdl/dl/data.py` (`correlation_graph`: same GICS industry group or 6 nearest by 252-day residual correlation, refreshed every 21 days).
- Driver: `researchers/jiaheng/scripts/run_dl.py`, stages A (tune and run encoders), B (relation modules), D (heads, losses, training switches), W (window, width, seeds, bagging and boosting with a frozen configuration), T (scores on the tuning years for blend weights), P (placebo). The launchers are `scripts/queue_*.sh`.
- Frozen configurations and parameter counts: `researchers/jiaheng/results/dl/<run>.json`. Daily IC series: `results/dl/ic_<run>.parquet`. Scores: `results/dl/scores_<run>.npy`. One row per run: `researchers/jiaheng/results/registry.csv`.
- Table 1 (slide 14): `researchers/jiaheng/slides/figures/fig_encoders.py`, output `results/dl/encoder_table.csv` (IC, interval, SE, ICIR, share of positive days, IC 2014 to 2015, p against v0 and against the leader).
- Slide 15: `researchers/jiaheng/scripts/diag_mlp.py` (daily rank correlations, residual IC beyond ridge, IC by year, output `results/dl/diag/`) and `slides/figures/fig_diag.py`.
- Slide 16 and Table 2: `scripts/boost_targets.py` (ridge residual labels per fold), `scripts/blend.py` (weights on 2003 to 2005, output `results/modules/blends.csv`), `slides/figures/fig_ensembles.py` (output `results/dl/ensemble_table.csv`).
- Appendices: capacity sweep `slides/figures/fig_capacity.py` (`results/dl/capacity_table.csv`), window lengths `fig_window.py` (`results/dl/window_table.csv`), search space and frozen values in `app_alpha.tex`.
- Search traces: `researchers/jiaheng/scripts/tune_trace.py` reruns the stage-A search of each encoder and saves every trial to `results/dl/trace/trials_<encoder>.csv`. The original runs kept only the best trial. Parallel TPE is not bit-reproducible, so the rerun's best configuration differs slightly from the frozen one (for the MLP 0.0510 against 0.0514), and the top configurations lie within about 0.001 of each other. `scripts/frozen_curve.py` gives the validation curve of each frozen configuration.
- Placebo: `scripts/queue_placebo_bag.sh` and `run_dl.py --stage P`, figure `scripts/plot_placebo_dl.py`. Feature importance: `scripts/feature_importance.py`.

### Key numbers in one place

| Item | Value |
|---|---|
| v0 IC, 2006 to 2015 | 0.0137 |
| S2 IC, ridge and XGBoost | 0.0183 and 0.0199 (p 0.005 and 0.001 against S0) |
| S2 set size | 167 in 2006 down to 3 in 2015, mean 96 |
| Small MLP, 20 seeds | 0.0263, 2.3k parameters |
| Leader MLP-512 | 0.0271, 528k parameters |
| Ridge, same setup | 0.0270 |
| Bagged small MLP (adopted) | 0.0282, p 0.033 against seeds, p 0.007 against v0 |
| Window 3, 5, 8 years, expanding (MLP) | 0.0187, 0.0179, 0.0256, 0.0258 |
| Rank correlation of small MLP with ridge | 0.93 |
| Placebo maximum over 100 runs | 0.019 (seeds), 0.015 (bagged) |

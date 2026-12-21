# Deep-only pipeline and assignment coverage (Dec 20)

This report supersedes the adoption path of `overnight_report.md`. Ridge and random-feature ridge were never part of
the assignment, so they leave the adopted pipeline and remain only as a reference. Every alpha and risk decision
is now taken among deep models and against the instructor's baseline. The protocol is unchanged. All numbers are on
the development period 2006-01 to 2015-12 (2,510 days, PIT top-100 universe, label = FF5 residual return from the
close of t+1 to the close of t+6), the holdout 2016-2020 is untouched, and every p-value comes from a stationary
block bootstrap of daily series. Replacement takes the leader and every candidate it does not beat at one-sided
p < 0.05, then the simplest. Addition needs one-sided p < 0.10. Blend weights are chosen on 2003-2005.

## Adopted alpha

The adopted alpha is a small MLP (factor set S2, 8-year rolling window, annual refits) bagged over 20 networks, each
trained on a moving-block bootstrap of the training days (blocks of 21 days). Its IC is 0.0282 (95% CI 0.018 to
0.038), 0.0145 above the repaired baseline v0 (one-sided p = 0.005). The signal is
`results/signals/dl_bag_w8.parquet` (dates x tickers, z-scored within the universe each day).

| Step | Change | IC | Gain over previous | One-sided p |
|---|---|---|---|---|
| v0 | Ladder R9: baseline 21 features and baseline ML ensemble | 0.0137 | | |
| 1 | Factor set S2 and the small MLP (5-year window, 5 seeds) | 0.0179 | +0.0041 | 0.24 |
| 2 | 8-year window | 0.0256 | +0.0078 | 0.002 |
| 3 | 20 seeds | 0.0263 | +0.0007 | 0.039 |
| 4 | Bagging instead of seeds (20 bootstrap networks) | 0.0282 | +0.0019 | 0.031 |

Step 1 is not significant on its own. S2 was chosen in the feature stage with the instructor's XGBoost (S2 against
all factors, p = 0.001), a decision that never involved ridge. With the MLP S2 also leads (S2 0.0256, all factors
0.0225, tie at p = 0.20, baseline features 0.0153). The window decision repeats with deep models only (3 years
0.0187, 5 years 0.0179, 8 years 0.0256, expanding 0.0258, 8 years adopted as the simplest of the tie).

The network is 2 hidden layers of width 32 (Linear, GELU, dropout 0.26), a linear head and a daily
cross-sectional standardisation of the score, trained with the IC loss (AdamW, learning rate 2.4e-3, weight decay
6.0e-3, 4 epochs, 32 days per batch), all chosen by Optuna on 2003-2005. It has 2.3k to 7.5k parameters depending
on the year's number of S2 factors (167 in 2006, 3 in 2015), so the bag has about 105k parameters in a year. The
previous candidate, an equal blend of 20 small and 20 width-1024 networks, has 44.1M (about 420 times more), takes
4.4 times longer to train and has the same IC (0.0279, two-sided p = 0.39 against the bag). The gain comes from
diversity in the training data, not from capacity: twenty seeds on the same data give 0.0263, twenty bootstraps
0.0282.

## Module decisions among deep models

All at 8 years on S2. Encoders were tuned on 2003-2005 (Optuna, 24 trials), then frozen.

| Family (assignment option) | Model | IC, 20 seeds | IC, 5 seeds |
|---|---|---|---|
| Feed-forward | MLP, width 32 / 512 / 1024 | 0.0263 / 0.0271 / 0.0270 | 0.0256 / 0.0268 / 0.0274 |
| Temporal (C) | LSTM | 0.0231 | 0.0222 |
| Temporal (C) | GRU | 0.0232 | 0.0230 |
| Temporal (C) | TCN | 0.0224 | 0.0222 |
| Temporal (C) | Neural ODE (GRU-ODE) | 0.0231 | 0.0236 |
| Transformer (B) | Temporal Transformer | 0.0246 | 0.0244 |
| Transformer (B) | CNN + Transformer | 0.0267 | 0.0263 |

Every encoder ties the leader (p from 0.054 to 0.44), so the simplicity rule picks the small MLP. Relation modules,
heads, losses and training switches were tested as one change each on the frozen small MLP (5 seeds, base 0.0256):

| Module | Candidate | IC | Gain | One-sided p |
|---|---|---|---|---|
| GNN (A) | Gated GAT, industry or residual-correlation kNN graph | 0.0248 | -0.0009 | 0.88 |
| GNN (A) | Gated GCN, same graph | 0.0250 | -0.0006 | 0.86 |
| Transformer (B) | Cross-sectional attention | 0.0257 | +0.0001 | 0.45 |
| Transformer (B) | Hybrid: CNN+TF encoder with cross-sectional attention (base CNN+TF 0.0263) | 0.0261 | -0.0002 | 0.65 |
| Transformer (B) | Hybrid: temporal TF with cross-sectional attention (base TF 0.0244) | 0.0246 | +0.0002 | 0.35 |
| Multi-task | Return plus volatility head | 0.0246 | -0.0010 | 0.81 |
| Loss | WPCC / MSE instead of IC | 0.0250 / 0.0257 | -0.0006 / +0.0001 | 0.97 / 0.14 |
| Head | FactorVAE | 0.0235 | | |
| Robustness | Adversarial training (FGSM, eps 0.05 chosen on 2003-2005) | 0.0203 | -0.0053 | 0.95 |
| Augmentation | Gaussian jitter on features (sd 0.2 chosen on 2003-2005) | 0.0267 | +0.0011 | 0.12 |
| Features | Factor exposures x market regime (10 interactions, 20 seeds, base 0.0263) | 0.0249 | -0.0014 | |
| Features | Clustering coefficients of the correlation network (2, 20 seeds) | 0.0261 | -0.0002 | |
| Interpretability | Feature-attention (FT-Transformer feature branch, 5 seeds) | 0.0222 | -0.0034 | |
| Loss | Top-decile classification: BCE / weighted BCE / focal (class imbalance, 1 seed) | 0.0089 / 0.0094 / 0.0095 | | |

None is adopted. Augmentation is closest (p = 0.12).

## Deep models with traditional ML

Three forms were tested, the weights always chosen on 2003-2005.

| Form | Components | IC | Test | p |
|---|---|---|---|---|
| Weighted blend | Deep ensemble + instructor's ML ensemble (v0), weight 0.25 | 0.0294 | gain over the deep ensemble | 0.13 |
| Weighted blend | Bagged MLP + v0, weight 0.25 | 0.0292 | gain over the bagged MLP | 0.19 |
| Equal-weight average | Deep ensemble + v0 | 0.0280 | | |
| Boosting | Ridge, then a small MLP on the in-sample ridge residual of each fold | 0.0281 | gain over ridge (0.0270) | 0.17 |
| Boosting | Ridge, then MLP-1024 on the ridge residual | 0.0284 | gain over ridge | 0.081 |
| Boosting | Ridge, then CNN+TF on the ridge residual | 0.0280 | gain over ridge | 0.19 |
| Bagging | Small MLP on 20 block bootstraps of the training days | 0.0282 | against 20 seeds | 0.031 |
| Bagging | MLP-1024 on 20 block bootstraps | 0.0279 | against 20 seeds (0.0270) | 0.34 |

The baseline ML scores are almost uncorrelated with the deep scores (0.20) but too weak (0.0137) to add
significantly. Boosting confirms the earlier LightGBM finding that a small nonlinear residual remains after ridge
(the residual networks alone have IC 0.0125 to 0.0153). Ridge plus the MLP-1024 residual passes the addition rule
against ridge but ties the deep-only signals (p = 0.31 against the deep ensemble, 0.82 against the bagged MLP), so
the deep-only bag is kept.

## Validity checks

A placebo trains the small MLP exactly as in step 3 (5 seeds) on labels permuted across stocks within each day.
Over 100 runs the IC has mean -0.0001, standard deviation 0.0078 and maximum 0.0189, against 0.0256 with real labels
(p = 1/101, `fig_placebo_dl`). The ridge placebo (200 runs) gives p = 1/201. The placebo of the adopted bagged MLP
(20 block bootstraps, 100 runs) has mean 0.0002, standard deviation 0.0056 and maximum 0.0151, against 0.0282 with
real labels (p = 1/101). The timing checks of the signal are unchanged: the delay profile of the bag falls from 0.0282 at no
extra delay to 0.0243, 0.0211 and 0.0155 at one, two and five extra days (first-step test p = 0.15).

## Feature importance

Permutation importance (IC drop when one factor is shuffled across the day's stocks, evaluated on each
out-of-sample year and averaged over the years in which S2 contains the factor) ranks short-term reversal and
oscillators first for both MLP widths: rccd, kdj_k, ddi_13, rev_2w, rev_1w and the 52-week-high distance high52,
followed by Alpha101 formulas 024, 019 and 084. By family, technical oscillators, price extremes, technical trend
and the baseline features carry most of the signal (`fig_feature_importance`). The largest single drop is 0.0036
(about an eighth of the IC), so the signal is spread over many factors. Gradient saliency and the attention
weights of the feature-attention model are compared below.

Gradient saliency (mean absolute gradient of the head output before the cross-sectional normalisation) agrees only
loosely with permutation importance (Spearman 0.19 for the small MLP, 0.23 for MLP-1024). Gradients rank slow
characteristics first (residual 12-1 momentum, market beta, sector momentum, seasonality), which the network is
locally sensitive to but which carry little out-of-sample IC once shuffled. The attention weights of the
feature-attention encoder (one seed per fold, cut from five because of memory) tell the same story. Averaged over
the ten folds they rank largely the same features as its gradients (Spearman 0.71, 0.82 on average within a year
for 2006-2014) but not those whose shuffling hurts IC (0.16 overall, 0.06 within a year). Attention puts most weight
on formulaic alphas, momentum and industry co-movement (alpha057, alpha010, alpha009, mom_6_1, inducorr), while
permutation ranks short-horizon oscillators and range features first (rccd, aroon_up_20, bias_12, high52). Attention
weights are therefore not a measure of importance for this model (`feature_importance_fattn.csv`).

## Risk model

All estimators use the same dates, universe (PIT top 100), 252-day windows and weekly refits, and are evaluated by
the realised volatility of the minimum-variance book (GMV: long only, 2% name cap, 25% sector cap; UGMV:
unconstrained) on 2006-2015, with paired block-bootstrap tests (`results/risk/vae/risk_summary_all.csv`).

| Estimator | Type | GMV vol | p vs baseline | UGMV vol | p vs baseline |
|---|---|---|---|---|---|
| Baseline (instructor, fixed 0.2 shrinkage) | classical | 0.1819 | | 0.1414 | |
| Ledoit-Wolf | classical | 0.1773 | 0.008 | 0.1291 | 0.042 |
| Nonlinear shrinkage (NLS) | classical | 0.1772 | 0.003 | 0.1238 | 0.016 |
| Det (eigenvalue denoiser, Hao) | deep | 0.1765 | 0.004 | 0.1238 | 0.014 |
| Diffusion denoiser (Hao) | deep | 0.1765 | 0.004 | 0.1239 | 0.011 |
| End-to-end GMV network | deep | 0.1771 | 0.005 | 0.1218 | 0.007 |
| VAE latent factor model | deep | 0.1752 | 0.031 | 0.1403 | 0.81 |
| Matrix VAE (reconstruction of the correlation matrix) | deep | 0.1778 | 0.006 | 0.1259 | 0.020 |
| Conditional VAE on the spectrum (1 seed, 600 steps) | deep | 0.1765 | 0.005 | 0.1233 | 0.012 |

The conditional VAE was cut to one seed and 600 steps to meet the deadline (three seeds and 1,500 steps
would have taken past 13:30). Every deep estimator beats the instructor's covariance on the capped book, and none beats nonlinear shrinkage
(p from 0.11 to 0.72). Among the deep estimators the differences are not significant, so the simplest, Det, is the
deep risk model. Inside the long-short optimiser the choice hardly matters: with the five FF5 exposures neutralised
and the volatility cap rarely binding, net Sharpe ratios range from 0.95 (IPCA) to 1.05 (conditional VAE and E2E) for every estimator
(`results/monetisation/opt_cov_ff5.csv`), all within one bootstrap standard error of the FF5 factor model.

## Portfolio results with the adopted alpha

Execution and costs. The signal at the close of day t is traded at the close of t+1. Costs are split into the
half-spread (literature-anchored model, 1 to 2.5 bp for these stocks, with the EDGE estimator of Ardia, Guidotti
and Kroencke 2024 as a stress case), fees (SEC Section 31 and FINRA TAF on sales from the official schedules, 0.5 bp
commission, 50 bp a year borrow on the short side) and square-root impact Y·σ·sqrt(Q/ADV) with Y = 1 (0.5 and 1.5
as sensitivity). The main capital is $10M.

Horizon. The marginal IC of the bag is 0.011 on the first day after the trade, 0.009 on the second, and
not significant at 5% from the third day on (`fig_horizon_ic`). Rolling rank books held as L daily tranches confirm it: gross Sharpe
falls from 1.9 (L = 1) to 0.95 (L = 15), while costs fall faster, so the net Sharpe is flat at 0.6 to 0.7 for
L ≥ 3 (`fig_ls_grid`).

Optimiser. Each day the book maximises α'w − κ·[c'|Δw| + k'|Δw|^1.5] with α = IC·σ·sqrt(5)·z (Grinold), subject
to dollar, FF5 and sector neutrality, gross exposure 2, 3% name cap, 5% ADV participation and 10% annual volatility.
κ and the signal half-life were tuned on 2003-2005 (κ = 2, no smoothing). FF5 neutrality beats market-beta and
sector neutrality (net Sharpe 1.00 against 0.65, one-sided p = 0.03) and is adopted. Five forecast-to-alpha mappings
(linear, winsorised, signed square root, rank, top/bottom quintile) tie (p ≥ 0.37), the linear z-score has the
highest transfer coefficient (0.45), and both heuristic books without the optimiser are lower (0.69 and 0.67,
`fig_mapping`).

| Book | Signal | CAGR | Sharpe [95% CI] | Sortino | MaxDD | Calmar | Win rate | Turnover/yr | Cost/yr |
|---|---|---|---|---|---|---|---|---|---|
| Long-short | Bagged MLP | 6.8% | 1.00 [0.40, 1.54] | 1.57 | -10.8% | 0.63 | 52.8% | 42 | 2.9% |
| Long-short | Baseline v0 | 0.0% | 0.04 [-0.51, 0.59] | 0.05 | -12.3% | 0.00 | 50.9% | 39 | 3.3% |
| Long-only | Bagged MLP | 14.5% | 0.60 [0.10, 1.24] | 0.87 | -51.7% | 0.28 | 54.5% | 37 | 2.4% |
| Long-only | Baseline v0 | 8.6% | 0.41 [-0.10, 1.07] | 0.58 | -57.6% | 0.15 | 53.7% | 26 | 2.1% |
| Long-only | Market | 7.3% | 0.39 | 0.55 | -54.7% | 0.13 | 54.3% | | |

Same optimiser, period, costs and execution for both signals (`results/monetisation/final_metrics.csv`). The deep
signal raises the net Sharpe by 0.97 in the long-short book (one-sided paired bootstrap p = 0.002) and by 0.19 in
the long-only control (p < 0.001). Capacity: the long-short net Sharpe is 1.11 at $1M, 1.00 at $10M, 0.71 at $50M
and 0.55 at $100M (Y = 1), with impact the largest cost from $10M on (`fig_books`).

## Holdout 2016-2020 (run once)

The design was frozen on 2003-2015 and run once on 2016-01 to 2020-11 (1,234 days): the bagged small MLP with the
same hyperparameters, 8-year window and annual refits, the baseline v0 with its own walk-forward, and the
FF5-neutral optimiser with κ = 2 and the same costs at $10M. One decision had to be made before seeing results: the
S2 rule (univariate significance, q = 0.10, 5-year window) selects no factor in 2016, 2017, 2019 and 2020 and 8 in
2018 (it had already shrunk to 3 in 2015). When the selection is empty we fall back to all factors (S1, which tied S2
on the development period), and we also report S1 in every year as a sensitivity.

| Signal | IC [95% CI] | p (IC > 0) | IC by year 2016 / 17 / 18 / 19 / 20 |
|---|---|---|---|
| Bagged MLP (S2, fallback to all factors) | 0.0113 [-0.0023, 0.0249] | 0.052 | 0.048 / 0.017 / -0.006 / 0.001 / -0.006 |
| Bagged MLP (all factors) | 0.0160 [0.0021, 0.0301] | 0.011 | 0.048 / 0.017 / 0.017 / 0.001 / -0.006 |
| Baseline v0 | 0.0042 [-0.0079, 0.0156] | 0.24 | -0.013 / 0.001 / -0.000 / 0.013 / 0.023 |

The deep signal is ahead of v0 (by 0.007 and 0.012, paired p = 0.23 and 0.11) but the gap is no longer
significant, and the deep IC decays from 0.048 in 2016 to zero in 2019 and 2020.

| Book | Signal | CAGR | Sharpe [95% CI] | MaxDD | Turnover/yr | Cost/yr |
|---|---|---|---|---|---|---|
| Long-short | Bagged MLP | -4.4% | -0.73 [-1.55, 0.08] | -28.7% | 41 | 2.6% |
| Long-short | Bagged MLP, all factors | -2.2% | -0.36 [-1.19, 0.46] | -20.8% | 37 | 2.4% |
| Long-short | Baseline v0 | -4.1% | -0.76 [-1.65, 0.11] | -20.9% | 46 | 3.2% |
| Long-only | Bagged MLP | 20.8% | 0.92 [0.15, 1.99] | -35.0% | 27 | 1.5% |
| Long-only | Baseline v0 | 18.1% | 0.81 [0.09, 1.80] | -39.2% | 29 | 2.1% |
| Long-only | Market | 18.7% | 0.92 | -34.3% | | |

(`results/monetisation/final_metrics_holdout.csv`). The long-short book loses money on the holdout: the gross
Sharpe is already negative (-0.30) because the signal is weak after 2017, and the 2.6% a year of costs then drive
it to -0.73. The long-only books track the market. None of the differences against v0 is significant (p from 0.18
to 0.47). The development result (net Sharpe 1.00) therefore does not carry over: the edge of these daily OHLC
factors decays over 2016-2020, which the shrinking factor selection already announced at the end of the
development period.

## Overfitting risks and mitigation

The main risk is selection on the development period. Dozens of alpha variants, ten covariance estimators and
a grid of book designs were compared on 2006-2015, so the best development numbers are biased upward. We limited this
in five ways. Hyperparameters of the networks and of the optimiser (κ, smoothing half-life) were tuned on 2003-2005
only and never retuned. Every adoption needed a one-sided paired block-bootstrap test against the incumbent, and ties
went to the simpler model, which is why the det covariance and the small bagged MLP were kept over larger models.
Label-permutation placebos (101 runs for the bagged MLP, 201 for ridge) give a null IC near zero with a maximum of
0.015, far below the real 0.028, so the networks do not fit noise in the label. Bagging twenty small networks of
2,273 parameters each, with dropout and an epoch count fixed on 2003-2005, reduces the variance that made single encoders trail random
features. The holdout was touched once, after the design was frozen, and the only choice made there (the fallback
when S2 is empty) was fixed before results were read. The holdout shows that these controls bound selection bias but
not regime change: the IC fell from 0.028 to 0.011 and the long-short book lost money, consistent with the decay of
published predictors documented by McLean and Pontiff (2016).

## Reference: simple models

Ridge (0.0270) and random-feature ridge (0.0303) on the same factors and window remain strong references. The
bagged MLP ties both (two-sided p = 0.44 and 0.25), while every single deep encoder was significantly below
random-feature ridge (p from 0.005 to 0.044 with 20 seeds). This matches the simulation of the overnight report:
at our signal-to-noise ratio a single network trails random features, an ensemble of networks ties them.

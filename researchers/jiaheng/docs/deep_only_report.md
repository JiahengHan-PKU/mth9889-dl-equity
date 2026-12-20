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

The network is 3 hidden layers of width 32 (Linear, GELU, dropout 0.26), a linear head and a daily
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
| Interpretability | Feature-attention (FT-Transformer feature branch) | TBD | | |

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
(p = 1/101, `fig_placebo_dl`). The ridge placebo (200 runs) gives p = 1/201. The placebo of the bagged MLP is
running (TBD). The timing checks of the signal are unchanged: the delay profile of the bag falls from 0.0282 at no
extra delay to 0.0243, 0.0211 and 0.0155 at one, two and five extra days (first-step test p = 0.15).

## Feature importance

Permutation importance (IC drop when one factor is shuffled across the day's stocks, evaluated on each
out-of-sample year and averaged over the years in which S2 contains the factor) ranks short-term reversal and
oscillators first for both MLP widths: rccd, kdj_k, ddi_13, rev_2w, rev_1w and the 52-week-high distance high52,
followed by Alpha101 formulas 024, 019 and 084. By family, technical oscillators, price extremes, technical trend
and the baseline features carry most of the signal (`fig_feature_importance`). The largest single drop is 0.0036
(about an eighth of the IC), so the signal is spread over many factors. Gradient saliency and the attention
weights of the feature-attention model are compared in TBD.

## Risk model

TBD (Det, Diffusion, E2E, conditional VAE, VAE latent factor model, against the baseline covariance).

## Portfolio results with the adopted alpha

TBD (R9 settings, signal-level books, turnover grid, liquidity).

## Reference: simple models

Ridge (0.0270) and random-feature ridge (0.0303) on the same factors and window remain strong references. The
bagged MLP ties both (two-sided p = 0.44 and 0.25), while every single deep encoder was significantly below
random-feature ridge (p from 0.005 to 0.044 with 20 seeds). This matches the simulation of the overnight report:
at our signal-to-noise ratio a single network trails random features, an ensemble of networks ties them.

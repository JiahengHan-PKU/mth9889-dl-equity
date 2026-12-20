# Speaker notes: the baseline and its corrections (slides 5 to 7, appendix A1)

About 2 to 2.5 minutes. Read the script as written. Words in **bold** are the ones to stress. The slide numbers match `slides/main.pdf`.

## Part 1. Script and questions

### Slide 5. The baseline pipeline and its problems (60 seconds)

> Thank you. This is the baseline strategy we were given, read from left to right.
>
> The data step keeps all 403 tickers that have prices on **80 percent** of the days from 2000 to 2020. The target is next week's 52-week average Fama-French residual return. The features are 21 technical indicators, such as momentum, reversal, volatility, RSI and MACD, plus the factor betas. The alpha model averages an ElasticNet, a random forest and XGBoost. The portfolio step estimates a Ledoit-Wolf covariance and runs a long-only max Sharpe optimiser. The backtest rebalances weekly, with a 10 basis point trading cost, from 2018 to 2020.
>
> The orange numbers mark five problems, listed below.
>
> One, dividends are **ignored** in returns.
>
> Two, the universe keeps only stocks with **long histories up to 2020**. To know that a stock has 80 percent of its prices until 2020, you must already know 2020. This is look-ahead.
>
> Three, the target is **not a forecast**. It is an average of the past year, so it is already known when the model is trained.
>
> Four, the optimiser receives **wrong inputs**: the covariance is never actually estimated, and model scores are used as if they were returns.
>
> Five, there is **no execution lag**: the strategy trades at the same closing price that produced the signal.

### Slide 6. Our corrections (45 seconds)

> Here is how we fixed the four most important ones.
>
> Universe and returns: each day we take the **100 stocks** with the largest dollar volume over the past year, using only data up to that day, and returns include dividends.
>
> Target: the baseline target is a regression on the past 52 weeks, so it is **known at t**. Ours is the residual return from t plus 2 to t plus 6, equation two, so it is **unknown at t**. The model now has to predict.
>
> Optimiser inputs: Ledoit-Wolf is fitted on returns, and scores are turned into **return units** with equation three, the standard rule that expected return is IC times volatility times the score.
>
> Execution: the signal is formed at the close of t, we trade at the close of t plus 1, and we **earn the returns from t plus 2 to t plus 6**. We rebalance every day and hold each position for five days.

### Slide 7. The baseline before and after the corrections (45 seconds)

> What did the corrections change? On the left is the forecast quality, the rank IC, as a one-year rolling average, navy before the corrections and orange after. The middle panel makes the difference clear. It shows the average IC with its 95% bootstrap interval. Before the corrections the interval crosses zero, the mean is minus 0.003 with a p-value of 0.69, so there is no forecast. After the corrections the whole interval lies above zero. The IC is **positive and significant**, 0.014 with a p-value of 0.003.
>
> On the right is the long-only book. Notice that the uncorrected baseline actually grows more. That is not skill: its universe was chosen with hindsight, and a long-only book mostly follows the market. After the corrections the strategy **does not beat the market yet**, but it now has a real forecast, so a stronger forecast can turn into profit.
>
> This gives us an honest framework. From here on, every change to the features, the deep alpha model and the optimiser is an **A/B test** inside it. The full step-by-step table is in appendix A1.
>
> I now hand over to Hao for the features and the deep alpha models.

### Appendix A1 (only if asked)

> Each row changes one thing. The largest drop comes from fixing the universe, R1, which shows that the baseline's returns came from hindsight. The only step that makes the forecast significant is the new target, R3. The one-day lag, R8, removes part of the IC, and the daily book, R9, restores it with five times more decisions. R9 is the corrected baseline we call v0.

### Likely questions and answers

**Why is the 80 percent rule look-ahead?** In 2005 you cannot know whether a stock will still have prices in 2015. A stock that listed in 2012, or that disappears later, is excluded from the start. The rule uses the future to pick the stocks.

**Why is the baseline target not a forecast?** The baseline estimates each stock's alpha with a regression over the previous 52 weeks, then uses next week's value of that alpha as the target. Next week's estimate shares 51 of its 52 weeks with today's, so its rank correlation with today's alpha is 0.97. The model learns to copy a past average.

**What was wrong with the covariance?** The code passes returns to a function that expects prices. The function turns them into "returns of returns", gets invalid numbers and fails every week, so the code falls back to a fixed 20 percent shrinkage. The real Ledoit-Wolf estimate was never used.

**What does "wrong units" mean?** The optimiser needs expected returns, for example 0.2 percent per week. The baseline gives it z-scores, numbers like 1 or 2, which read as 100 or 200 percent per week. The return target is then always met and the risk trade-off is meaningless.

**What is equation three?** The Grinold rule: expected excess return equals the information coefficient times the stock's residual volatility times its standardised score, plus a fixed market premium times its beta. It turns a ranking into a return of a realistic size.

**Why does the uncorrected baseline make more money?** Its universe is the stocks that survived and stayed liquid until 2020, which were chosen knowing the future. Removing this alone lowers the Sharpe ratio from 0.54 to 0.29. The rest of the gap is market beta, which any long-only book has.

**Is the improvement in IC significant?** The corrected IC of 0.014 is significantly above zero (p = 0.003, stationary block bootstrap). The step that matters most is the new target.

**Did you reproduce the original numbers first?** Yes. Our reimplementation of the original notebook on its own window, November 2018 to November 2020, gives net Sharpe ratios of 0.39, -0.20 and 0.42 for its three objectives, against 0.39, -0.24 and 0.41 in the notebook.

**Why daily rebalancing instead of weekly?** A daily book with five overlapping tranches uses five times more forecasts, so the result is more precise, and it trades a bit less than the weekly book because each day only one fifth of the capital moves.

## Part 2. Documentation for your agent

Give this section and the repository to your agent and ask it to explain each point with the code. All paths are relative to the repository root `mth9889-dl-equity/`.

### The original baseline

- The instructor's notebook is `course/systematic_equity_strategy.ipynb` (read-only). The universe filter, the FF5 alpha estimation (`alpha_estimates`), the `shift(-1)` target, `CovarianceShrinkage`, the z-score expected returns and the weekly backtest loop are all in that notebook.
- Each defect is explained, with the instructor's code it comes from, in the markdown cells of `researchers/jiaheng/notebooks/systematic_equity_strategy.ipynb` (Parts 1 to 7).

### The corrected pipeline, in code

- The ladder of corrections, one switch per rung: `src/eqdl/ladder.py` (`Rung`, `ladder()`, `build_signal`, `run_rung`). Run with `researchers/jiaheng/scripts/run_ladder.py` (launcher `run_ladder.sh`), results cached in `researchers/jiaheng/results/ladder/dev/`.
- Universe: `src/eqdl/data/universe.py`, `pit_universe` (top 100 by 252-day mean dollar volume, data up to t only).
- Total returns: `src/eqdl/data/panel.py`, `build_daily_panel`.
- Target: `src/eqdl/data/labels.py`, `forward_residual_return` (days t+2 to t+6).
- Baseline features (21, unchanged definitions, one renamed): `src/eqdl/features/baseline21.py`. Equality with the instructor's code is checked in `tests/test_pipeline.py`.
- Baseline ensemble (ElasticNetCV, random forest, XGBoost, equal weights, walk-forward with an embargo): `src/eqdl/models/ml_ensemble.py`, `walk_forward`.
- Covariance: `src/eqdl/portfolio/risk.py`, `baseline_cov` (the fallback the baseline actually used) and `ledoit_wolf_cov` (on returns).
- Expected returns: `src/eqdl/portfolio/expected_return.py`, `zscore_mu` (baseline) and `return_unit_mu` (equation (3), IC 0.02 and premium 5 percent a year fixed in advance).
- Optimiser (cvxpy with Clarabel, same constraints as PyPortfolioOpt: long only, 2 percent per stock, 25 percent per sector, L2 penalty): `src/eqdl/portfolio/optimizer.py`.
- Backtest engine (execution lag, tranches, drifted weights, turnover on all names, costs): `src/eqdl/backtest/engine.py`, `run_book`.

### Numbers on the slides and where they come from

- Rank correlation 0.97 between the baseline target and today's alpha, and IC 0.002 (p = 0.71) of the original target: Figure 2 of `systematic_equity_strategy.ipynb` (Part 2).
- Covariance condition numbers (baseline fallback 593, Ledoit-Wolf 132): Figure 4 (Part 5).
- Wrong units, the expected return is about 340 times the target of target return: Table 2 (Part 6). Infeasible target-return weeks (329 of 520): Table 3.
- Turnover understated by a factor of 1.6 to 2: Table 5 (Part 7).
- Ladder table (appendix A1): `researchers/jiaheng/results/ladder/dev/rung_stats.csv`, paired tests between rungs in `step_tests.csv`, both produced by `researchers/jiaheng/tools/ladder_report.py`. Notebook Tables 6 and 7 and Figure 5 (Part 8).
- Slide 7 figure: `researchers/jiaheng/slides/figures/fig_repair.py`, three panels. (a) rolling IC from `results/ladder/dev/R0.pkl` and `R9.pkl`, (b) mean IC, 95% interval and one-sided p from `results/ladder/dev/rung_stats.csv`, (c) growth of $1 of the max Sharpe book plus the market from the Fama-French file.
- Reproduction of the original notebook on November 2018 to November 2020: `run_ladder.py --period repro`, described in Part 8 of the notebook.

### Why this matters for the rest of the talk

- The corrected baseline R9 is called v0. Every later result (deep alpha models, risk models, the long-short book) is compared against v0 with the same data, engine and paired block-bootstrap tests. See `researchers/jiaheng/docs/deep_only_report.md` and Part 10 of `systematic_equity_strategy.ipynb` for the final comparison.

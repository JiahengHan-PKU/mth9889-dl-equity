# Speaker notes: cover, outline, overview and data (slides 1 to 4)

About 2 to 2.5 minutes. Read the script as written. Words in **bold** are the ones to stress. The slide numbers
match `slides/main.pdf`.

## Part 1. Script and questions

### Slide 1. Cover (10 seconds)

> Good evening. We are Jiaheng Han, Tian Tian, Hao Wang and Jasmine Zhou. Our project is deep learning for a
> systematic equity strategy: we start from Professor Missaoui's baseline and replace its parts with deep models.

### Slide 2. Outline (15 seconds)

> The talk has eight parts. I will cover the overview and the data. My teammate then shows the baseline and how we
> corrected it. Hao presents the features and the deep alpha models, and Jiaheng the risk model, the portfolio,
> the results and the conclusion.

(Adjust the names in the second sentence once the speaking order is fixed.)

### Slide 3. Overview (45 seconds)

> Our goal is a **market-neutral** strategy on the 100 largest US stocks, and we judge it by one number: its
> Sharpe ratio **net of all trading costs**. That means the bid-ask spread, regulatory fees, commission, the cost
> of borrowing stock to short it, and market impact.
>
> Deep learning enters in three places, the three boxes. First, the **alpha model**, which forecasts returns: we
> tried MLPs, recurrent networks, Transformers, graph networks and neural ODEs, and ensembles of them. Second, the
> **covariance matrix**, which measures risk: we compared deep factor, diffusion and VAE estimators with
> classical shrinkage. Third, **trading**: a cost-aware optimiser that trades one day after the signal.
>
> Finally, everything is tested twice: in sample, where we make our choices, and on a **pure out-of-sample**
> holdout that we ran only once at the very end.

### Slide 4. Data sources and processing (60 seconds)

> Our data are daily, from the end of 1997 to November 2020. There are 504 tickers, the **S&P 500 members in
> 2020**. Because the list is taken in 2020, firms that left the index earlier are missing. This is a
> survivorship bias that we cannot remove with this data set, so we keep it the same in every comparison.
>
> For each stock and day we have the open, high, low and close prices, written O, H, L and C, the volume V and the
> dividend D. We also have the daily Fama-French five factors and the risk-free rate.
>
> We make two small calculations. Equation one is the total return, which adds the dividend to the price change.
> Equation two is what our models predict: the return of a stock over the next five days that the five
> Fama-French factors do not explain. The betas come from a one-year rolling regression. The sum starts at t plus
> 2 because we trade one day after the signal.
>
> The figure on the right shows how we split time. Each row is one part of the pipeline. Light blue is
> **2003 to 2005**, used only to tune hyperparameters. Dark blue is **2006 to 2015**, where we compare models and
> choose the design. Orange is **2016 to 2020**, the holdout, run once with everything frozen. The bottom row
> shows that every model is refitted each year on a rolling window: the forecast for 2010 uses only 2002 to 2009.
>
> With that, I hand over to [next speaker] for the baseline.

### Likely questions and answers

**Why only the 100 largest stocks?** The assignment asks for it, and these are the cheapest stocks to trade. Size
is measured by the average dollar volume over the past year, because the data have no market capitalisation.

**Why 504 tickers and not 500?** Some companies have two share classes, for example GOOG and GOOGL, and each class
is a ticker. We keep one class per company.

**How bad is the survivorship bias?** It makes the stocks look better than a real investor would have seen,
because the ones that failed are missing. It affects all our strategies in the same way, so comparisons between
them are still fair, but absolute returns are probably too high.

**What is a residual return?** The part of the stock's return that the market, size, value, profitability and
investment factors do not explain. Predicting it means predicting which stocks beat their factor exposure.

**Why five days?** A week is a natural holding period for a strategy that rebalances often but not too often, and
the baseline also predicted one week ahead.

**Why do you trade one day after the signal and not at the same close?** You cannot compute a signal from the
closing price and also trade at that same closing price. Trading one day later is realistic.

**Why is the development period ten years long?** The forecasts are weak, with a correlation of about 0.02 with
future returns. To tell two models apart we need many days: with about 2,500 days the standard error of the mean
IC is about 0.005, while three years would give about 0.01, too large to separate most models.

**What is the difference between development and holdout?** In development we compare dozens of models and pick
the best, so its numbers are slightly optimistic. The holdout was never used for any choice, so it tells us
whether the result survives on new data.

**Is there any look-ahead in the training windows?** No. Each year's model only sees data that ended before that
year, with a gap of a few days so that no training label overlaps the test period. We also ran a truncation test
that scrambles all future data and checks that no past output changes.

## Part 2. Documentation for your agent

Give this section and the repository to your agent and ask it to explain each point with the code. All paths are
relative to the repository root `mth9889-dl-equity/`.

### Raw data

- Files: `data/raw/sp500_prices_with_metadata.parquet` (daily prices, 2,532,720 rows, 504 tickers, columns
  `date, ticker, name, sector, industry, market_cap_scale, open, high, low, adj_close, close_unadj, volume,
  dividends`), `data/raw/sp500_metadata.csv` (504 tickers, 11 sectors, 114 industries) and
  `data/raw/FamaFrench_5_Factors_daily_returns.csv` (Mkt-RF, SMB, HML, RMW, CMA, RF, daily from 1963).
- Loaders: `src/eqdl/data/raw.py` (`load_prices`, `load_metadata`, `load_ff5_daily`).
- `adj_close`, `open`, `high`, `low` and `volume` are split-adjusted, not dividend-adjusted. Check: Apple's 4-for-1
  split on 2020-08-31 shows in `close_unadj` (499 to 129) but not in `adj_close`.
- First date 1997-12-31, last date 2020-11-24, 5,764 trading days.
- Five pairs of share classes are in the list: GOOG/GOOGL, FOX/FOXA, NWS/NWSA, DISCA/DISCK, UA/UAA. GOOG is
  excluded from the universe (`DUPLICATE_SHARE_CLASSES` in `src/eqdl/data/universe.py`). The other pairs never
  enter the top 100.

### Processing

- Daily panel and total return: `src/eqdl/data/panel.py`, `build_daily_panel`. Total return is
  `(close + dividends) / close.shift(1) - 1`, equation (1) on slide 4.
- Universe: `src/eqdl/data/universe.py`, `pit_universe`. Each day, the 100 stocks with the largest mean dollar
  volume (`adj_close × volume`) over the last 252 days, using only data up to that day, with at least 252 days of
  history. This replaces the baseline's static list (slides 5 and 6).
- Rolling FF5 betas: `src/eqdl/data/betas.py`, `rolling_ff5_betas`, 252-day window ending at t.
- Target: `src/eqdl/data/labels.py`, `forward_residual_return`. Residual return summed over days t+2 to t+6
  (execution lag 1, horizon 5), equation (2). Everything is assembled in `src/eqdl/data/dataset.py`,
  `build_dataset(lag=1, horizon=5, universe_size=100, beta_window=252)`.
- Notebook view: `researchers/jiaheng/notebooks/systematic_equity_strategy.ipynb`, Part 1 (data and universe,
  Figure 1) and Part 2 (betas and the label, Figure 2).

### Sample split (Figure 1 on slide 4)

- Figure script: `researchers/jiaheng/slides/figures/fig_split.py`.
- Annual walk-forward folds: `src/eqdl/alpha/walkforward.py`, `annual_folds`. Each test year is predicted by a
  model trained on the previous `train_years` years, with an embargo of a few days (`LABEL_END`) between the last
  training label and the first test day (`check_embargo`).
- Tuning folds 2003 to 2005 (4-year training windows) and development folds 2006 to 2015 (8-year windows):
  `researchers/jiaheng/scripts/run_dl.py`, variables `tune_folds` and `dev_folds`. Hyperparameters are chosen by
  Optuna on the tuning folds and then frozen.
- Feature selection is recomputed every year from the previous 5 years:
  `researchers/jiaheng/scripts/run_factor_selection.py`.
- Optimiser hyperparameters (cost aversion κ and smoothing half-life) are tuned on 2003 to 2005:
  `researchers/jiaheng/scripts/opt_ls.py --tune`.
- Holdout 2016-01 to 2020-11-24: `run_dl.py --period holdout`, `opt_ls.py --holdout`, results in
  `researchers/jiaheng/results/monetisation/final_metrics_holdout.csv`.
- Why ten development years: bootstrap interval of the adopted model's IC is [0.018, 0.038] over 2,510 days
  (`researchers/jiaheng/docs/deep_only_report.md`, section "Adopted alpha").

### Look-ahead checks

- Truncation test: `src/eqdl/leakage/truncation.py`. Results in
  `researchers/jiaheng/results/lookahead_data_layer.csv` and Table 8 of `systematic_equity_strategy.ipynb`
  (Part 9).

### Overview slide

- The three deep learning areas follow `course/final_project_assignment.md` (sections 1 and 2 and the suggested
  enhancements). Results for each are summarised in `researchers/jiaheng/docs/deep_only_report.md`.

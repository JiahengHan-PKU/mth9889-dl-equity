<div align="center">

# Deep Learning for a Systematic Equity Strategy

Jiaheng Han, Hao Wang, Tian Tian, Yuzhuo Zhou

Baruch College MFE · MTH 9889 Data Science III: Deep Learning · December 2026

[**Slides**](slides/main.pdf) · [**Repaired baseline notebook**](notebooks/systematic_equity_strategy.ipynb) · [**Deep learning pipeline notebook**](notebooks/alpha_research.ipynb) · [**Research record**](archive/)

![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20MPS-orange) ![Optimizer](https://img.shields.io/badge/CVXPY-Clarabel-lightgrey) ![Tests](https://img.shields.io/badge/tests-41%20passed-green)

</div>

## TL;DR

We repair a baseline systematic equity strategy on the 100 most liquid US stocks, then ask where deep learning helps: in the alpha model, in the covariance model, or in neither. A bag of 20 small MLPs on daily price and volume features doubles the information coefficient of the repaired baseline (IC 0.0282 against 0.0137, $p = 0.008$), and a cost-aware, FF5-neutral optimizer turns it into a net Sharpe ratio of 1.00 over 2006 to 2015. Larger and sequence networks do not beat ridge, and no deep covariance estimator beats nonlinear shrinkage. On a one-shot holdout (2016 to 2020) the edge fades to a net Sharpe of $-0.73$, which we trace to the decay of daily price and volume signals.

## Overview

<p align="center"><img src="docs/assets/pipeline.png" width="100%"></p>

<p align="center"><em>Daily data on the point-in-time top 100 US stocks feed 305 candidate features, which a yearly Benjamini–Hochberg test narrows to the set S2. Twenty bagged MLPs turn S2 into a score, the score becomes an expected return, and a cost-aware optimizer with an FF5 risk model and a full cost model sets the next day's positions.</em></p>

The project starts from the course baseline. Ten defects (a target already known at $t$, a covariance that always falls back, expected returns in the wrong units, incomplete costs and no execution lag among them) are fixed one at a time in a ladder of rungs R0 to R9, and rung R9 serves as the reference v0.

On the alpha side, 305 candidate features (284 factors from Hao Wang's library and the 21 baseline features) are screened every year by univariate significance with Benjamini–Hochberg control. Seven deep encoders (MLP, LSTM, GRU, TCN, Neural ODE, Transformer and CNN-Transformer), relational modules, heads, losses and ensembles compete against ridge on the 5-day FF5 residual return from the close of $t+1$ to the close of $t+6$. The adopted model is a bag of 20 small MLPs.

On the risk side, classical estimators (sample, Ledoit–Wolf, nonlinear shrinkage), factor models (IPCA, VAE), deep spectrum denoisers (deterministic, diffusion, conditional VAE), a matrix VAE and an end-to-end GMV estimator are compared on minimum-variance portfolios and inside the final book.

The optimizer maximizes $\alpha^\top w$ net of spread, fees and square-root impact, keeps the book dollar, FF5 and sector neutral under a 10% volatility cap and a 5% ADV participation limit, and trades $10M at the close of $t+1$.

<p align="center"><img src="docs/assets/fig_split.png" width="560"></p>

<p align="center"><em>Hyperparameters are tuned on 2003 to 2005, every module is chosen on an annual walk-forward over 2006 to 2015 with paired block-bootstrap tests, and 2016 to 2020 is run once with everything frozen. Models are refitted every January on a trailing 8-year window.</em></p>

## Main results

Development period 2006 to 2015, net of all costs, with the metrics the assignment asks for. Sharpe intervals are 95% stationary block-bootstrap intervals, and $p$ tests that the Sharpe ratio beats v0 (paired, one-sided).

| Book | Signal | CAGR | Vol | Sharpe | Sortino | Max DD | Calmar | Win rate | Turnover/yr | Cost/yr | $p$ vs v0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Long-short, FF5 neutral | **Bagged MLP** | **6.8%** | 6.7% | **1.00** [0.40, 1.54] | **1.57** | −10.8% | **0.63** | 52.8% | 42 | 2.9% | 0.002 |
| Long-short, FF5 neutral | Baseline v0 | 0.0% | 6.0% | 0.04 [−0.51, 0.59] | 0.05 | −12.3% | 0.00 | 50.9% | 39 | 3.3% | |
| Long-only | **Bagged MLP** | **14.5%** | 26.9% | **0.60** [0.10, 1.24] | **0.87** | −51.7% | **0.28** | 54.5% | 37 | 2.4% | 0.001 |
| Long-only | Baseline v0 | 8.6% | 26.0% | 0.41 [−0.10, 1.07] | 0.58 | −57.6% | 0.15 | 53.7% | 26 | 2.1% | |
| Long-only | Market | 7.3% | 20.9% | 0.39 | 0.55 | −54.7% | 0.13 | 54.3% | | | |

<p align="center"><img src="docs/assets/fig_dev.png" width="780"></p>

Covariance estimators, realized volatility of the capped long-only (GMV) and unconstrained (UGMV) minimum-variance portfolios, bias = realized over predicted variance, and the net Sharpe of the long-short book with each estimator.

| Family | Estimator | GMV vol | UGMV vol | Bias | Net Sharpe |
|---|---|---:|---:|---:|---:|
| Classical | Baseline | 18.19% | 14.14% | 2.44 | |
| | Ledoit–Wolf | 17.73% | 12.91% | 1.18 | 1.00 |
| | Nonlinear shrinkage | 17.72% | 12.38% | 1.13 | 1.01 |
| Factor | IPCA | 17.63% | 14.44% | 1.06 | 0.95 |
| | VAE factor | 17.52% | 14.03% | 1.22 | 0.98 |
| Deep spectrum | Det | 17.65% | 12.38% | 1.10 | 1.04 |
| | Diffusion | 17.65% | 12.39% | 1.16 | 1.04 |
| | Conditional VAE | 17.65% | 12.33% | 1.17 | 1.05 |
| Matrix, decision | Matrix VAE | 17.78% | 12.59% | 1.25 | 0.99 |
| | End-to-end GMV | 17.71% | 12.18% | 1.65 | 1.05 |
| Book default | FF5 factor model | | | | 1.00 |

Holdout 2016 to 2020, run once with the frozen design. The bagged MLP has an IC of 0.0113 ($p = 0.052$) against 0.0042 for v0, and the sensitivity run with all features (S1) reaches 0.0160 ($p = 0.011$).

| Book | Signal | CAGR | Vol | Sharpe | Sortino | Max DD | Calmar | Win rate | Turnover/yr | Cost/yr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Long-short, FF5 neutral | Bagged MLP | −4.4% | 5.9% | −0.73 [−1.55, 0.08] | −0.97 | −28.7% | −0.15 | 48.8% | 41 | 2.5% |
| Long-short, FF5 neutral | Bagged MLP, all features | −2.2% | 5.8% | −0.36 [−1.19, 0.46] | −0.48 | −20.8% | −0.11 | 50.9% | 37 | 2.3% |
| Long-short, FF5 neutral | Baseline v0 | −4.1% | 5.4% | −0.76 [−1.65, 0.11] | −1.05 | −20.9% | −0.20 | 48.1% | 46 | 3.2% |
| Long-only | Bagged MLP | 20.8% | 22.0% | 0.92 [0.15, 1.99] | 1.30 | −35.0% | 0.60 | 55.3% | 27 | 1.5% |
| Long-only | Baseline v0 | 18.1% | 22.4% | 0.81 [0.09, 1.80] | 1.11 | −39.2% | 0.46 | 55.0% | 29 | 2.1% |
| Long-only | Market | 18.7% | 19.5% | 0.92 | 1.27 | −34.3% | 0.55 | 56.4% | | |

<p align="center"><img src="docs/assets/fig_holdout.png" width="780"></p>

The tables point to four conclusions.

- The small MLP of width 32 (2.3k parameters) is almost linear. Wider and sequence networks add some nonlinear signal but lose as much linear signal, and bagging 20 bootstrap networks is the best ensemble we tried.
- Neutralizing all five FF5 betas instead of only the market beta raises the net Sharpe from 0.65 to 1.00 ($p = 0.03$), so the hedge matters about as much as the signal.
- Every covariance estimator gives a net Sharpe between 0.95 and 1.05 once the book is hedged, so the choice hardly matters and the book keeps the FF5 factor model that matches its hedges.
- The median $|t|$ of the 305 features falls from 2.8 in 2003 to 1.5 in 2013, so the edge fades gradually, while Benjamini–Hochberg drops from 47 features in 2014 to 3 in 2015 and none in four of the five holdout years (slides, appendix A15).

## Repository structure

```
mth9889-dl-equity/
├── notebooks/        Final notebooks: the repaired baseline and the full alpha, risk and portfolio study
├── slides/           Presentation: LaTeX sources, figure scripts (figures/), speaker scripts, main.pdf
├── scripts/          Experiment entry points and tmux launchers (*.sh)
├── tools/            Helpers imported by the notebooks
├── docs/             Research reports and README assets
├── src/eqdl/         Installable library: data layer, features, models, optimizer, backtest, statistics, leakage tests
├── tests/            pytest suite for src/eqdl
├── data/             Raw inputs (parquet tracked as .zip), interim and processed panels (git-ignored)
├── course/           Course material, read-only: assignment and the original baseline notebook
├── archive/          Research record of the project, kept as it was
│   ├── hao/          Hao Wang's original pipeline (factor library, AlphaNet, risk models, report)
│   └── jiaheng/      Jiaheng Han's workspace, including results/ (every table and score file) and logs/
├── env/              Environment spec and per-platform lock files
└── pyproject.toml
```

The final code lives at the top level. Scripts and notebooks read and write their results under `archive/jiaheng/results/`, so the record and the final version share one copy of the outputs (`eqdl.paths.JIAHENG_DIR`).

## Installation

```bash
git clone https://github.com/JiahengHan-PKU/mth9889-dl-equity.git && cd mth9889-dl-equity
bash scripts/setup_env.sh       # conda env MTH9889: macOS (MPS) or Linux (CUDA)
conda activate MTH9889
python scripts/check_env.py     # key imports and the available accelerator
pytest -q tests                 # library tests, including the look-ahead truncation tests
```

`setup_env.sh` installs `env/requirements.txt` and `pip install -e .`, then writes `env/lock-<OS>-<arch>.txt` with the exact versions. The experiments were run on an NVIDIA DGX Spark (GB10 GPU, 20 ARM cores, 121 GB unified memory).

## Quick start: rerun the notebooks

Both notebooks are committed with their outputs, so every table and figure can be read on GitHub without running anything. To execute them again, build the data caches once and run the notebooks top to bottom.

```bash
bash scripts/prepare_data.sh    # raw data, Hao's 284 factors and the alpha panel, about 2 minutes and 5 GB
jupyter nbconvert --to notebook --execute --inplace notebooks/systematic_equity_strategy.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/alpha_research.ipynb
```

The notebooks read the saved experiment results in `archive/jiaheng/results/` and do not retrain any model, so they run in a few minutes on a laptop CPU. On our machine, with the GPU hidden, the strategy notebook takes about 20 seconds and the alpha notebook about 2 minutes after the caches are built.

## Data

Daily prices and volumes of a 2020 S&P 500 ticker snapshot from 1998 to 2020 and the daily Fama–French five factors, provided by the course (`data/raw/`). The universe is the point-in-time top 100 stocks by trailing dollar volume. `adj_close` is split-adjusted only, so total returns add dividends explicitly. The snapshot has survivorship bias, which we note as a limitation.

## Reproducing the results

This regenerates every result from scratch. It needs a CUDA GPU and takes several hours, most of it in the deep alpha searches and the covariance study. Run from the repository root with the `MTH9889` environment, after `bash scripts/prepare_data.sh`. Long jobs have a tmux launcher in `scripts/`.

```bash
# 1. Baseline repair ladder (rungs R0 to R9) and its statistics
python scripts/run_ladder.py --period dev
python scripts/analyze_ladder.py

# 2. Factor pool, look-ahead check and yearly feature selection (S0 to S4)
python scripts/build_factor_pool.py
python scripts/check_factor_pool_lookahead.py
python scripts/run_factor_selection.py
python scripts/feature_significance.py          # per-year significance of all features (appendix A15)

# 3. Deep alpha models: tune on 2003-2005, freeze, walk forward over 2006-2015
python scripts/run_dl.py --stage A --set S2 --candidates mlp lstm gru tcn cnn_tf tf gru_ode
python scripts/run_benchmarks.py --set S2 --models ridge rfridge lgbm
bash scripts/queue_bag.sh                       # adopted model: 20 bagged MLPs, 8-year window
python scripts/tune_trace.py --candidates mlp lstm gru tcn cnn_tf tf gru_ode
python scripts/frozen_curve.py --candidates mlp lstm gru tcn cnn_tf tf gru_ode
bash scripts/queue_placebo_bag.sh               # label-permutation placebos

# 4. Covariance study
bash scripts/run_risk_study.sh

# 5. Costs and the optimizer
python scripts/tcost_inputs.py
python scripts/opt_ls.py --tune                 # kappa x half-life grid on 2003-2005
python scripts/opt_ls.py --hl 0 --kappa 2 --neutral ff5 --configs compare
python scripts/monetisation_table.py

# 6. Holdout 2016-2020, run once after every choice above is frozen
python scripts/holdout_prep.py
bash scripts/queue_holdout.sh
python scripts/opt_ls.py --holdout --hl 0 --kappa 2 --neutral ff5 --configs compare
```

Figures and slides are rebuilt from the saved results.

```bash
cd slides/figures && for f in fig_*.py; do python "$f"; done && cd ..
./build.sh                                      # writes slides/main.pdf
```

Every figure script reads the tables listed in its docstring, so a single figure can be regenerated without rerunning the experiments.

## Evaluation

Signals are scored by the mean daily rank IC with the 5-day FF5 residual return, and books by net CAGR, volatility, Sharpe and Sortino ratios, maximum drawdown, turnover and costs. Every comparison is paired on common days and tested with a stationary block bootstrap (Politis–White block length). Leakage is guarded by truncation tests at the data, feature and model layers (`src/eqdl/leakage`), by an embargo between every training label and the first decision it informs, and by label-permutation placebos ($p = 1/101$).

## Notebooks

- `notebooks/systematic_equity_strategy.ipynb` follows the structure of the course baseline and documents the repairs: data and universe, FF5 betas and the target, features, model, risk model, optimizer, backtest engine and timing, the ladder, look-ahead checks, and the step from the repaired baseline to the deep pipeline.
- `notebooks/alpha_research.ipynb` is the deep learning pipeline from the features to the final book. It covers the factor pool and feature selection (Part 1), the deep alpha models and their diagnostics (Part 2), the adoption of the bagged MLP (Part 3), monetisation with the cost model, the optimiser, capacity and the covariance estimators (Part 4), and the holdout (Part 5).

## Citation

```bibtex
@misc{han2026dlequity,
  title  = {Deep Learning for a Systematic Equity Strategy},
  author = {Han, Jiaheng and Wang, Hao and Tian, Tian and Zhou, Yuzhuo},
  year   = {2026},
  note   = {Baruch College MFE, MTH 9889 final project}
}
```

## Acknowledgements

The baseline strategy and the data come from the MTH 9889 course material in `course/`. The factor library, the spectrum denoisers and the first deep pipeline are Hao Wang's (`archive/hao/`). The full reference list is in the appendix of the slides.

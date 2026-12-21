# MTH 9889 Final Project — project memory

Deep-learning-enhanced systematic equity strategy; team Jiaheng Han + Hao Wang. See README.md for the layout.

## Conventions
- All files in English. Python 3.12, conda env `MTH9889` (`scripts/setup_env.sh`).
- `course/` is read-only course material. The final project lives at the top level (`notebooks/`, `slides/`,
  `scripts/`, `tools/`, `docs/`, `src/eqdl/`). `archive/` is the research record: `archive/hao/` (Hao's original
  pipeline, never edit, import with `eqdl.paths.use_hao_modules()`) and `archive/jiaheng/` (Jiaheng's workspace,
  whose `results/` and `logs/` the top-level scripts and notebooks still read and write via `eqdl.paths.JIAHENG_DIR`).
- Shared code lives in `src/eqdl/` (one function per file where practical, Google docstrings, tests in `tests/`).
- Long training runs: `.py` + bash launcher under `scripts/`, logs to `logs/*.log`, inside tmux on
  remote machines (DGX Spark). Notebooks for exploration and presentation only.
- Edit notebooks in place; never regenerate a notebook from a script. Keep `archive/` unchanged.

## Known facts about the data and baseline (checked)
- `adj_close` is split-adjusted only (no dividends); total return = (P_t + D_t) / P_{t-1} - 1. Dollar volume = adj_close × volume.
- Ticker list is a 2020 S&P 500 snapshot (survivorship bias); no shares outstanding / market cap.
- Baseline bugs: LW covariance fed returns as prices (always falls back to manual shrinkage); turnover ignores fully
  sold names; z-score alpha passed as weekly return (target-return constraint slack); target = rolling FF5 intercept
  (not forward-looking).
- Hao's pipeline (archive/hao/docs/REPORT.md): PIT top-100 by dollar volume, next-week FF5 residual target,
  60 burn-in-selected features, DL_full = market gate + MLP + GRU + CSNorm, WPCC loss; OOS 2006–2020 IC 0.041 vs ML 0.035.

## Plan
(To be written: ~10 steps, once Jiaheng chooses the research direction.)

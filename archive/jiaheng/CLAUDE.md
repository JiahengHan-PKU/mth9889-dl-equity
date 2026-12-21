# researchers/jiaheng — Jiaheng Han's workspace

Owned by Jiaheng; Hao does not edit here.

- `notebooks/`  exploration and presentation notebooks (one logical unit per cell, ~50 lines max)
- `tools/`      reusable helpers imported by the notebooks (one function per file, Google docstrings)
- `scripts/`    long-running jobs: `.py` entry points + bash launchers (run in tmux on the DGX Spark)
- `configs/`    experiment configs (YAML / Hydra)
- `logs/`       `.log` files from scripts (git-ignored)
- `results/`    small result tables and score files worth sharing (commit them; no large checkpoints)
- `figures/`    exported charts

Use Hao's code and results through `eqdl.paths.use_hao_modules()` / `eqdl.paths.HAO_RESULTS`; never copy his files.

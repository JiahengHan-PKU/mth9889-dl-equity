# MTH 9889 Final Project: Deep-Learning-Enhanced Systematic Equity Strategy

Team: Jiaheng Han, Hao Wang (Baruch MFE, Data Science III: Deep Learning).

The assignment (`course/final_project_assignment.md`) asks us to enhance the baseline systematic equity strategy
(`course/systematic_equity_strategy.ipynb`) with deep learning, either in the alpha model, in the covariance model,
or in both, on a top-100 S&P 500 universe from 2000 to 2020.

## Repository layout

```
mth9889-dl-equity/
├── course/                 Instructor material, read-only: assignment and the original baseline notebook
├── data/
│   ├── raw/                Raw inputs (parquet tracked as .zip; unzip with scripts/get_data.sh)
│   ├── interim/            Intermediate artefacts (git-ignored)
│   └── processed/          Model-ready panels / tensors (git-ignored)
├── src/eqdl/               Shared, installable library (`pip install -e .`); stable code promoted from researchers/
├── researchers/
│   ├── hao/                Hao Wang's workspace (his original project, kept verbatim)
│   └── jiaheng/            Jiaheng Han's workspace (notebooks, tools, scripts, configs, logs, results, figures)
├── report/                 Joint final deliverables (merged notebook, report, figures)
├── tests/                  Tests for src/eqdl
├── env/                    Environment spec (requirements.txt) and per-platform lock files
├── scripts/                setup_env.sh, get_data.sh, check_env.py
└── pyproject.toml
```

### Working model: independent but connected research

Each researcher owns one directory under `researchers/` and is the only one who edits it, so the two lines of
work never conflict in git. Results flow between the two in three ways:

1. **Read the other's results.** Cached scores, logs and tables are committed under each workspace
   (e.g. `researchers/hao/cache/results/`), so anyone can load them directly.
2. **Import the other's code without copying it.** `eqdl.paths.use_hao_modules()` puts Hao's directory on
   `sys.path`, so his modules import exactly as in his own notebook:

   ```python
   from eqdl.paths import use_hao_modules, HAO_RESULTS
   use_hao_modules()
   import models as hao_models                    # AlphaNet, WPCC loss, seed-batched trainer
   import risk as hao_risk                        # NLS, diffusion / deterministic eigenvalue denoisers, IPCA
   scores = pd.read_parquet(HAO_RESULTS / "DL_full_scores.parquet")
   ```
3. **Promote shared code.** When a function is stable and both of us need it, move it into `src/eqdl/`
   (with a test in `tests/`) through a pull request; both workspaces then import it from `eqdl`.

Branching: one branch per researcher topic (`jiaheng/<topic>`, `hao/<topic>`), merged into `main` by pull request.

## Setup

```bash
git clone <repo-url> && cd mth9889-dl-equity
bash scripts/get_data.sh        # unzip the raw parquet
bash scripts/setup_env.sh       # conda env MTH9889: macOS (MPS) or Linux (CUDA, e.g. DGX Spark)
conda activate MTH9889
```

`setup_env.sh` writes a lock file `env/lock-<OS>-<arch>.txt` with the exact versions installed on that machine.

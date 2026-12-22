#!/usr/bin/env bash
# Build every input the notebooks need from the raw data in data/raw/ (about 2 minutes on 16 cores, 5 GB on disk):
# unzip the raw prices, compute Hao Wang's 284 factors at daily frequency, then the rank-Gaussian alpha panel.
# Usage: bash scripts/prepare_data.sh   (inside the MTH9889 conda environment)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
bash scripts/get_data.sh
mkdir -p archive/jiaheng/logs
python scripts/build_factor_pool.py
python -c "from eqdl.alpha import build_alpha_panel; p = build_alpha_panel(); print('alpha panel', p.X.shape)"

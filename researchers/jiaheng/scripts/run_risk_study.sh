#!/usr/bin/env bash
# Launch the covariance (risk model) study in a detached tmux session named "risk".
# Main run (3-minute time box per yearly DL fit), its figures, then a longer-budget DL variant (10 minutes per fit,
# results/risk/budget600/). Usage: bash run_risk_study.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV="source ~/miniforge3/etc/profile.d/conda.sh && conda activate MTH9889 && cd '${HERE}'"
MAIN="python run_risk_study.py --budget 180 && python plot_risk_study.py"
VARIANT="python run_risk_study.py --budget 600 --tag budget600 && python plot_risk_study.py --tag budget600"
tmux new-session -d -s risk "${ENV} && ${MAIN} && ${VARIANT}; echo finished; sleep 86400"
echo "started tmux session risk; logs: researchers/jiaheng/logs/risk_study.log, risk_study_budget600.log"

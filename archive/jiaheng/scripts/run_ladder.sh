#!/usr/bin/env bash
# Launch the bug-fix ladder in a detached tmux session. Usage: bash run_ladder.sh [period] [rung ...]
set -euo pipefail
PERIOD="${1:-dev}"; shift || true
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="ladder_${PERIOD}"
CMD="source ~/miniforge3/etc/profile.d/conda.sh && conda activate MTH9889 && cd '${HERE}' && python run_ladder.py --period ${PERIOD}"
if [ "$#" -gt 0 ]; then CMD="${CMD} --rungs $*"; fi
tmux new-session -d -s "${SESSION}" "${CMD}; echo finished; sleep 86400"
echo "started tmux session ${SESSION}; log: researchers/jiaheng/logs/ladder_${PERIOD}.log"

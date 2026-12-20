#!/bin/bash
# Coverage queue part 4 (after part 3): feature importance of the adopted deep alpha.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
while tmux has-session -t =cover3 2>/dev/null; do sleep 20; done
python -u feature_importance.py

#!/bin/bash
# Attention importance after the bagged placebo has finished (memory).
while tmux has-session -t =placebo 2>/dev/null; do sleep 30; done
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
python -u feature_importance.py --models FT-attention=D_fattn_S2_w8 --tag _fattn --workers 4 > ../archive/jiaheng/logs/fimp_fattn.log 2>&1
echo FIMP_DONE >> ../archive/jiaheng/logs/fimp_fattn.log

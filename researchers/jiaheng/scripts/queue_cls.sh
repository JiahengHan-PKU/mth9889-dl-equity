#!/bin/bash
# Class imbalance (Dec 20): top-decile classification losses on the small MLP base, 8-year window, 5 seeds.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
while tmux has-session -t =fattn 2>/dev/null; do sleep 20; done
python run_dl.py --stage D --set S2 --base A_mlp_S2 --candidates loss_cls loss_clsw loss_focal --train-years 8 --workers 6 --tag _w8

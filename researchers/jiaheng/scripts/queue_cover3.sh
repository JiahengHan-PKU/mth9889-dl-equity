#!/bin/bash
# Coverage queue part 3 (after part 2): extra feature groups on the adopted small MLP, 8-year window, 20 seeds
# (compared with W_mlp_S2_w8_seed20).
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
while tmux has-session -t =cover2 2>/dev/null; do sleep 20; done
set -x
python run_dl.py --stage W --set S2 --base A_mlp_S2 --candidates mlp --train-years 8 --seeds 20 --extra interact --tag _w8_seed20_interact
python run_dl.py --stage W --set S2 --base A_mlp_S2 --candidates mlp --train-years 8 --seeds 20 --extra cluster --tag _w8_seed20_cluster

#!/bin/bash
# Placebo of the adopted bagged small MLP (100 label-permuted runs), after the feature-attention queue.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
while tmux has-session -t =fattn 2>/dev/null || tmux has-session -t =cls 2>/dev/null; do sleep 20; done
python run_dl.py --stage P --set S2 --base A_mlp_S2 --train-years 8 --seeds 20 --bootstrap --workers 12 --tag _w8_bag20 --candidates $(seq 0 99)

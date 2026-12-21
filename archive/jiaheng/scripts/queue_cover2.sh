#!/bin/bash
# Coverage queue part 2: waits for part 1 (tmux session "cover"), then GCN, adversarial training, augmentation,
# and the deep placebo (100 label-permuted runs of the small MLP, 8-year window, 5 seeds each).
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
while tmux has-session -t =cover 2>/dev/null; do sleep 20; done
set -x
python run_dl.py --stage B --set S2 --base A_mlp_S2 --candidates gcn --train-years 8 --tag _w8
python run_dl.py --stage D --set S2 --base A_mlp_S2 --candidates adv aug --train-years 8 --tag _w8
python run_dl.py --stage P --set S2 --base A_mlp_S2 --train-years 8 --tag _w8 --candidates $(seq 0 99)

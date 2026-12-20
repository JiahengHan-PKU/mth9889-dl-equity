#!/bin/bash
# Sequential GPU queue after Module A on S2 (one worker pool at a time: unified memory is the limit).
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
while tmux has-session -t dlA 2>/dev/null; do sleep 30; done
python run_dl.py --stage W --set S2 --base A_mlp_S2 --candidates mlp --train-years 50 --tag _w50
python run_dl.py --stage W --set S2 --base A_gru_S2 --candidates gru --train-years 50 --tag _w50
python run_dl.py --stage D --set S2 --base A_mlp_S2 --candidates aux_vol loss_wpcc loss_mse
python run_dl.py --stage B --set S2 --base A_mlp_S2 --candidates gat
python run_dl.py --stage A --set S1 --candidates mlp gru

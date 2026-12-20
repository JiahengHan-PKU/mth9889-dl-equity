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
python run_dl.py --stage B --set S2 --base A_mlp_S2 --candidates csattn
python run_dl.py --stage T --set S2 --base A_mlp_S2 --candidates mlp
python run_dl.py --stage T --set S2 --base A_cnn_tf_S2 --candidates cnn_tf
python run_dl.py --stage T --set S2 --base A_gru_S2 --candidates gru
python run_dl.py --stage W --set S2 --base A_mlp_S2 --candidates mlp --train-years 3 --tag _w3
python run_dl.py --stage W --set S2 --base A_mlp_S2 --candidates mlp --train-years 8 --tag _w8
# ---- night queue 2 (02:30): window module for every encoder ----
for e in mlp gru; do python run_dl.py --stage W --set S2 --base A_${e}_S2 --candidates $e --train-years 50 --tag _w50; done
for e in lstm gru tcn cnn_tf tf gru_ode; do python run_dl.py --stage W --set S2 --base A_${e}_S2 --candidates $e --train-years 8 --tag _w8; done
# relation and head/loss modules at the 8-year window
python run_dl.py --stage B --set S2 --base A_mlp_S2 --candidates gat csattn --train-years 8 --tag _w8
python run_dl.py --stage D --set S2 --base A_mlp_S2 --candidates aux_vol loss_wpcc loss_mse --train-years 8 --tag _w8
# capacity curve (MLP width and depth) at 8 years
for h in 8 16 64 128 256 512; do python run_dl.py --stage W --set S2 --base cap_mlp_h$h --candidates mlp --train-years 8 --tag _w8_h$h; done
for l in l1 l4; do python run_dl.py --stage W --set S2 --base cap_mlp_$l --candidates mlp --train-years 8 --tag _w8_$l; done
# seed ensemble size
for s in 1 10 20; do python run_dl.py --stage W --set S2 --base A_mlp_S2 --candidates mlp --train-years 8 --seeds $s --tag _w8_seed$s; done
# feature sets for the deep models
for st in S0 S1 S3a S4; do python run_dl.py --stage W --set $st --base A_mlp_S2 --candidates mlp --train-years 8 --tag _w8; done
for st in S0 S1 S3a; do python run_dl.py --stage W --set $st --base A_gru_S2 --candidates gru --train-years 8 --tag _w8; done
# tuning-year scores for blends of the remaining encoders
for e in lstm tcn tf gru_ode; do python run_dl.py --stage T --set S2 --base A_${e}_S2 --candidates $e; done

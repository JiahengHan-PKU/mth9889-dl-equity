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
# ---- night queue 3 (03:00) ----
python run_dl.py --stage W --set S2 --base hao_dlfull --candidates gru --train-years 10 --seeds 10 --tag _haofull_w10
for h in h1024 h2048 h512_wd; do python run_dl.py --stage W --set S2 --base cap_mlp_$h --candidates mlp --train-years 8 --tag _w8_$h; done
python run_dl.py --stage W --set S2 --base cap_mlp_h512 --candidates mlp --train-years 8 --seeds 20 --tag _w8_h512_seed20
python run_dl.py --stage W --set S2 --base A_cnn_tf_S2 --candidates cnn_tf --train-years 8 --seeds 20 --tag _w8_seed20
python run_dl.py --stage W --set S2 --base A_gru_ode_S2 --candidates gru_ode --train-years 50 --tag _w50
python run_dl.py --stage W --set S2 --base A_cnn_tf_S2 --candidates cnn_tf --train-years 50 --tag _w50
python check_model_lookahead.py --models A_mlp_S2 A_cnn_tf_S2
for m in 6 3; do python run_dl.py --stage W --set S2 --base A_mlp_S2 --candidates mlp --train-years 8 --refit-months $m --tag _w8_r${m}m; done
# sequence-only encoders (no factor features)
for e in gru tcn cnn_tf; do python run_dl.py --stage W --set S2 --base seqonly_$e --candidates $e --train-years 8 --tag _w8_seqonly; done
# refit frequency for the linear benchmarks (run here, after the DL pools, to keep unified memory free)
for m in 6 3 1; do python run_benchmarks.py --set S2 --train-years 8 --refit-months $m --models ridge rfridge; done
# ---- night queue 4 (03:45) ----
python run_dl.py --stage T --set S2 --base cap_mlp_h1024 --candidates mlp
for w in 3 5 50; do python run_dl.py --stage W --set S2 --base cap_mlp_h1024 --candidates mlp --train-years $w --tag _w${w}_h1024; done
python run_benchmarks.py --set S1 --train-years 8 --models ridge rfridge
# FactorVAE head (Hao's E41 retest) on the MLP and GRU bases, 8-year window
python run_dl.py --stage D --set S2 --base A_mlp_S2 --candidates fvae --train-years 8 --tag _w8
python run_dl.py --stage D --set S2 --base A_gru_S2 --candidates fvae --train-years 8 --tag _w8
for e in cnn_tf gru; do python run_dl.py --stage W --set S2 --base A_${e}_S2 --candidates $e --train-years 3 --tag _w3; done
python run_dl.py --stage W --set S2 --base cap_mlp_h1024 --candidates mlp --train-years 8 --seeds 20 --tag _w8_h1024_seed20
python run_dl.py --stage W --set S1 --base cap_mlp_h1024 --candidates mlp --train-years 8 --tag _w8_h1024
python run_dl.py --stage W --set S2 --base A_lstm_S2 --candidates lstm --train-years 50 --tag _w50
python run_dl.py --stage W --set S2 --base A_tcn_S2 --candidates tcn --train-years 50 --tag _w50
python run_dl.py --stage W --set S2 --base A_tf_S2 --candidates tf --train-years 50 --tag _w50
python run_dl.py --stage D --set S2 --base A_mlp_S2 --candidates fvae --train-years 8 --tag _w8_mlpbase
python run_dl.py --stage D --set S2 --base A_gru_S2 --candidates fvae --train-years 8 --tag _w8_grubase
# ---- night queue 5 (04:35): expanding window, like for like ----
python run_benchmarks.py --set S2 --train-years 50 --models rfridge
python run_dl.py --stage W --set S2 --base cap_mlp_h1024 --candidates mlp --train-years 50 --seeds 20 --tag _w50_h1024_seed20
python run_dl.py --stage W --set S2 --base cap_mlp_h1024 --candidates mlp --train-years 10 --tag _w10_h1024
python run_dl.py --stage W --set S2 --base cap_mlp_h1024 --candidates mlp --train-years 12 --tag _w12_h1024
for w in 10 12; do python run_benchmarks.py --set S2 --train-years $w --models ridge rfridge; done
# ---- night queue 6 (04:45): 20 seeds for every encoder at 8 years ----
for e in gru lstm tcn tf gru_ode; do python run_dl.py --stage W --set S2 --base A_${e}_S2 --candidates $e --train-years 8 --seeds 20 --tag _w8_seed20; done
# ---- night queue 7 (05:10): long windows for the best sequence model and the tree benchmark ----
for w in 10 12; do python run_dl.py --stage W --set S2 --base A_cnn_tf_S2 --candidates cnn_tf --train-years $w --tag _w${w}; done
for w in 10 50; do python run_benchmarks.py --set S2 --train-years $w --models lgbm; done
python run_dl.py --stage W --set S2 --base A_mlp_S2 --candidates mlp --train-years 50 --seeds 20 --tag _w50_seed20

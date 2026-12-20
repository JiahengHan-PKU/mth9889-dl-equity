#!/bin/bash
# Parallel GPU queue (12 workers) for learning curves and the strongest DL configuration.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
for e in cnn_tf gru; do python run_dl.py --stage W --set S2 --base A_${e}_S2 --candidates $e --train-years 3 --workers 12 --tag _w3; done
python run_dl.py --stage W --set S2 --base cap_mlp_h1024 --candidates mlp --train-years 8 --seeds 20 --workers 12 --tag _w8_h1024_seed20
python run_dl.py --stage W --set S1 --base cap_mlp_h1024 --candidates mlp --train-years 8 --workers 12 --tag _w8_h1024
python run_dl.py --stage W --set S2 --base A_lstm_S2 --candidates lstm --train-years 50 --workers 12 --tag _w50
python run_dl.py --stage W --set S2 --base A_tcn_S2 --candidates tcn --train-years 50 --workers 12 --tag _w50
python run_dl.py --stage W --set S2 --base A_tf_S2 --candidates tf --train-years 50 --workers 12 --tag _w50

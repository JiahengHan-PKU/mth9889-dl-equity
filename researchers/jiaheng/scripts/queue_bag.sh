#!/bin/bash
# Bagging (Dec 20): 20 networks each trained on a moving-block bootstrap of the training days, small MLP and
# MLP-1024, development and tuning-year scores. Waits for the feature-attention queue.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"

set -x
python run_dl.py --stage W --set S2 --base A_mlp_S2 --candidates mlp --train-years 8 --seeds 20 --bootstrap --tag _w8_bag20
python run_dl.py --stage W --set S2 --base cap_mlp_h1024 --candidates mlp --train-years 8 --seeds 20 --bootstrap --tag _w8_h1024_bag20
for b in A_mlp_S2 cap_mlp_h1024; do
  python run_dl.py --stage T --set S2 --base $b --candidates x --seeds 20 --bootstrap --tag _bag20
done

#!/bin/bash
# Holdout 2016-2020 (run once): bagged small MLP, primary S2 with fallback to all features, then S1 sensitivity.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
python run_dl.py --stage W --set S2fb --base A_mlp_S2 --candidates mlp --train-years 8 --seeds 20 --bootstrap --tag _w8_bag20 --period holdout --workers 4
python run_dl.py --stage W --set S1 --base A_mlp_S2 --candidates mlp --train-years 8 --seeds 20 --bootstrap --tag _w8_bag20 --period holdout --workers 4
echo HOLDOUT_DL_DONE

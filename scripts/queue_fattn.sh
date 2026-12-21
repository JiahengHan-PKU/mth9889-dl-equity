#!/bin/bash
# Feature-attention (FT-Transformer feature branch) on the small MLP base, 8-year window, then its importance
# (attention, permutation, gradient). Waits for the boosting queue.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"

set -x
python run_dl.py --stage D --set S2 --base A_mlp_S2 --candidates fattn --train-years 8 --workers 4 --tag _w8
python -u feature_importance.py --models "FT-attention=D_fattn_S2_w8" --tag _fattn --workers 4
python -u feature_importance.py

#!/bin/bash
# Coverage queue (Dec 20): assignment items not yet run. One DL pool at a time.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
set -x
# hybrid temporal + cross-sectional attention
python run_dl.py --stage B --set S2 --base A_cnn_tf_S2 --candidates csattn --train-years 8 --tag _w8_cnntf
python run_dl.py --stage B --set S2 --base A_tf_S2 --candidates csattn --train-years 8 --tag _w8_tf

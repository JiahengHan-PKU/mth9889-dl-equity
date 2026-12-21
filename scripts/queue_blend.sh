#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
B=bench_ridge_S2_w8
python blend.py --name blend_w8_ridge+mlp --base $B --add W_mlp_S2_w8:A_mlp_S2
python blend.py --name blend_w8_ridge+cnntf --base $B --add W_cnn_tf_S2_w8:A_cnn_tf_S2
python blend.py --name blend_w8_ridge+dlavg --base $B --add W_mlp_S2_w8:A_mlp_S2+W_cnn_tf_S2_w8:A_cnn_tf_S2+W_gru_S2_w8:A_gru_S2
python blend.py --name blend_w8_ridge+lgbm --base $B --add bench_lgbm_S2_w8
python blend.py --name blend_w8_ridge+rfridge --base $B --add bench_rfridge_S2_w8
python blend.py --name blend_w8_rfridge+dlavg --base bench_rfridge_S2_w8 --add W_mlp_S2_w8:A_mlp_S2+W_cnn_tf_S2_w8:A_cnn_tf_S2+W_gru_S2_w8:A_gru_S2
python blend.py --name blend_w8_rfridge+mlp --base bench_rfridge_S2_w8 --add W_mlp_S2_w8:A_mlp_S2

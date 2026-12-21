#!/bin/bash
# Two-stage boosting (Dec 20): networks trained on the in-sample ridge residual of each fold (boost_targets.py),
# development scores (8-year window) and tuning-year scores (for the blend weight). Waits for queue part 4.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
while tmux has-session -t =cover4 2>/dev/null; do sleep 20; done
set -x
python run_dl.py --stage W --set S2 --base A_mlp_S2 --candidates mlp --train-years 8 --seeds 20 --target-file "boost/resid_dev_{year}.npy" --tag _w8_boost
python run_dl.py --stage W --set S2 --base cap_mlp_h1024 --candidates mlp --train-years 8 --seeds 20 --target-file "boost/resid_dev_{year}.npy" --tag _w8_h1024_boost
python run_dl.py --stage W --set S2 --base A_cnn_tf_S2 --candidates cnn_tf --train-years 8 --target-file "boost/resid_dev_{year}.npy" --tag _w8_boost
for b in A_mlp_S2 cap_mlp_h1024 A_cnn_tf_S2; do
  python run_dl.py --stage T --set S2 --base $b --candidates x --target-file "boost/resid_tune_{year}.npy" --tag _boost
done

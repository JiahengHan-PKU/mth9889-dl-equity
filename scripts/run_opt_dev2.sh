#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
F="warn\|prob.solve\|return (s\|var = nan"
python opt_ls.py --hl 0 --kappa 2 --configs compare --workers 4 --neutral ff5 2>&1 | grep -v -i "$F" > ../archive/jiaheng/logs/opt_compare.log &
python opt_ls.py --hl 0 --kappa 2 --configs cov --workers 8 --neutral ff5 2>&1 | grep -v -i "$F" > ../archive/jiaheng/logs/opt_cov.log &
wait; echo OPT_DEV2_DONE

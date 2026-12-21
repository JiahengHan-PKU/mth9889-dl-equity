#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
F="warn\|prob.solve\|return (s\|var = nan"
python opt_ls.py --hl 0 --kappa 2 --configs neutral --workers 2 2>&1 | grep -v -i "$F" > ../archive/jiaheng/logs/opt_neutral.log &
python opt_ls.py --hl 0 --kappa 2 --configs mapping --workers 5 --neutral ff5 2>&1 | grep -v -i "$F" > ../archive/jiaheng/logs/opt_mapping_ff5.log &
python opt_ls.py --hl 0 --kappa 2 --configs capacity --workers 15 --neutral ff5 2>&1 | grep -v -i "$F" > ../archive/jiaheng/logs/opt_capacity_ff5.log &
wait; echo OPT_DEV_DONE

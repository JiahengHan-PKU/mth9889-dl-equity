#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
while tmux has-session -t bench 2>/dev/null; do sleep 30; done
python run_benchmarks.py --set S2 --train-years 50 --models ridge lgbm
python run_benchmarks.py --set S1 --models ridge lgbm
python run_benchmarks.py --set S2 --models rfridge
python run_benchmarks.py --set S2 --models lgbm

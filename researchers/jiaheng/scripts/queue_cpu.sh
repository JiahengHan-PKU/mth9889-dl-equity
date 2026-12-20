#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh; conda activate MTH9889
cd "$(dirname "$0")"
python run_benchmarks.py --set S2 --train-years 8 --models lgbm rfridge
python rf_curve.py

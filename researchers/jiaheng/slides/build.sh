#!/usr/bin/env bash
# Compile main.pdf. One-time setup: conda create -n latex -c conda-forge tectonic
cd "$(dirname "$0")" && "${TECTONIC:-$HOME/miniforge3/envs/latex/bin/tectonic}" main.tex

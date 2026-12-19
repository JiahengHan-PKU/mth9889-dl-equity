#!/usr/bin/env bash
# Create (or update) the conda environment MTH9889 on macOS arm64 or Linux (DGX Spark / any CUDA box).
# Usage:  bash scripts/setup_env.sh            # from the repo root
# Env vars: ENV_NAME (default MTH9889), PY (default 3.12), TORCH_CUDA (default cu130, Linux only)
set -euo pipefail

ENV_NAME="${ENV_NAME:-MTH9889}"
PY="${PY:-3.12}"
TORCH_CUDA="${TORCH_CUDA:-cu130}"
# torch 2.16 removed torch.jit.script, which torch_geometric 2.8.1 still calls at import time; pin until PyG catches up.
TORCH_SPEC="${TORCH_SPEC:-torch>=2.9,<2.16}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Make `conda` usable inside a non-interactive shell.
eval "$(conda shell.bash hook)"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" "python=$PY" pip
fi
conda activate "$ENV_NAME"
python -m pip install --upgrade pip wheel

# 1) PyTorch: the wheel depends on the platform.
case "$(uname -s)" in
  Darwin) python -m pip install "$TORCH_SPEC" torchvision ;;                # MPS backend
  Linux)  python -m pip install "$TORCH_SPEC" torchvision \
            --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}" ;; # CUDA backend
  *) echo "Unsupported OS: $(uname -s)"; exit 1 ;;
esac

# 2) Everything else, then the project package itself (editable).
python -m pip install -r "$ROOT/env/requirements.txt"
python -m pip install -e "$ROOT"

# 3) Jupyter kernel and a platform-specific lock file for reproducibility.
python -m ipykernel install --user --name "$ENV_NAME" --display-name "Python ($ENV_NAME)"
python -m pip freeze --exclude-editable > "$ROOT/env/lock-$(uname -s)-$(uname -m).txt"

python "$ROOT/scripts/check_env.py"

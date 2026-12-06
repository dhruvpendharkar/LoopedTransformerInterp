#!/usr/bin/env bash
# Source this from the launch/setup scripts. All project runtime storage is local
# to this checkout, regardless of the caller's current directory or cache env.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export REPO_ROOT
cd "$REPO_ROOT"

for directory in .venv .tools .cache .tmp data results logs; do
  if [[ -L "$REPO_ROOT/$directory" ]]; then
    echo "$REPO_ROOT/$directory is a symlink. Use a real directory inside the checkout." >&2
    echo "For the old .venv link only: unlink .venv; then run bash scripts/setup_node.sh" >&2
    return 1
  fi
done

export XDG_CACHE_HOME="$REPO_ROOT/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export HF_XET_CACHE="$HF_HOME/xet"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export UV_PYTHON_INSTALL_DIR="$XDG_CACHE_HOME/uv-python"
export UV_PYTHON_DOWNLOADS=never
export TMPDIR="$REPO_ROOT/.tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export PYTHONPATH="$REPO_ROOT/src"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export USE_HUB_KERNELS=0 HF_DEACTIVATE_ASYNC_LOAD=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"

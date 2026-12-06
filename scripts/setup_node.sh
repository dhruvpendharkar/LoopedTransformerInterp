#!/usr/bin/env bash
# CPU-only installation; does not start model inference or reserve GPUs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime_env.sh"

SYSTEM_PYTHON="${SYSTEM_PYTHON:-python3}"
"$SYSTEM_PYTHON" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required"'

# uv also handles cluster Python installations without ensurepip. Its bootstrap,
# environment, downloads, package cache, and temporary files stay in the repo.
if command -v uv >/dev/null; then
  uv_command=(uv)
else
  "$SYSTEM_PYTHON" -m pip install --target "$REPO_ROOT/.tools" uv
  uv_command=(env "PYTHONPATH=$REPO_ROOT/.tools" "$SYSTEM_PYTHON" -m uv)
fi
if [[ ! -x .venv/bin/python ]]; then
  "${uv_command[@]}" venv --python "$SYSTEM_PYTHON" --seed .venv
fi
"${uv_command[@]}" pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu126 'torch==2.14.1'
"${uv_command[@]}" pip install --python .venv/bin/python -e '.[model,legacy,dev]'
.venv/bin/python -m pip check
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q --basetemp="$REPO_ROOT/.tmp/pytest"
echo "Setup complete. Prepare calibration with: .venv/bin/python -m inkling_eval.cli prepare"
echo "Model episodes additionally require a local Docker/Podman image; see README.md."

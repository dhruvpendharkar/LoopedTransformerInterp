"""Keep runtime storage in the checkout even for direct Python CLI invocations."""

from __future__ import annotations

import os
from pathlib import Path


def configure_runtime(root):
    root = Path(root).resolve()
    for name in (".venv", ".tools", ".cache", ".tmp", "data", "results", "logs"):
        if (root / name).is_symlink():
            raise ValueError(
                f"{root / name} is a symlink; use repository-local runtime directories"
            )
    cache = root / ".cache"
    values = {
        "REPO_ROOT": root,
        "XDG_CACHE_HOME": cache,
        "HF_HOME": cache / "huggingface",
        "HF_HUB_CACHE": cache / "huggingface/hub",
        "HUGGINGFACE_HUB_CACHE": cache / "huggingface/hub",
        "HF_DATASETS_CACHE": cache / "huggingface/datasets",
        "HF_ASSETS_CACHE": cache / "huggingface/assets",
        "HF_XET_CACHE": cache / "huggingface/xet",
        "TORCH_HOME": cache / "torch",
        "TRITON_CACHE_DIR": cache / "triton",
        "CUDA_CACHE_PATH": cache / "cuda",
        "MPLCONFIGDIR": cache / "matplotlib",
        "PIP_CACHE_DIR": cache / "pip",
        "UV_CACHE_DIR": cache / "uv",
        "TMPDIR": root / ".tmp",
        "TMP": root / ".tmp",
        "TEMP": root / ".tmp",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "USE_HUB_KERNELS": "0",
        "HF_DEACTIVATE_ASYNC_LOAD": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1",
    }
    os.environ.update({key: str(value) for key, value in values.items()})
    (root / ".tmp").mkdir(parents=True, exist_ok=True)
    (cache / "matplotlib").mkdir(parents=True, exist_ok=True)

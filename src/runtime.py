"""Runtime guards for GPU-only experiments."""

from __future__ import annotations

import os
from pathlib import Path


def is_managed_gpu_runtime() -> bool:
    return bool(
        os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
        or os.environ.get("KAGGLE_URL_BASE")
        or os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU")
        or Path("/kaggle").is_dir()
    )


def require_managed_gpu_runtime(purpose: str) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"{purpose} requires a CUDA GPU in Kaggle or Google Colab.")
    if not is_managed_gpu_runtime():
        raise RuntimeError(f"{purpose} may run only in a Kaggle or Google Colab GPU runtime.")

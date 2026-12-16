from __future__ import annotations

import sys
from functools import lru_cache

import torch

DEVICE_PREFERENCE = ("mps", "cuda", "cpu")
LEGACY_GPU_HINT = ("Run the aeAtmos installer again: it detects older NVIDIA GPUs (Maxwell, Pascal, Volta) "
                   "and installs the PyTorch build that supports them.")


@lru_cache(maxsize=None)
def cuda_problem() -> str | None:
    if not torch.cuda.is_available():
        return "no CUDA GPU was found"
    try:
        (torch.ones(3, device="cuda") + 1).sum().item()
    except RuntimeError as error:
        major, minor = torch.cuda.get_device_capability(0)
        reason = str(error).strip().splitlines()[0]
        return (f"your GPU ({torch.cuda.get_device_name(0)}, compute capability {major}.{minor}) is not supported "
                f"by the installed PyTorch build ({torch.__version__}): {reason}. {LEGACY_GPU_HINT}")
    return None


def is_device_available(device_name: str) -> bool:
    if device_name == "mps":
        return torch.backends.mps.is_available()
    if device_name == "cuda":
        return cuda_problem() is None
    return device_name == "cpu"


def select_device(requested: str | None = None) -> torch.device:
    if requested and requested != "auto":
        if requested == "cuda" and cuda_problem():
            raise RuntimeError(f"CUDA cannot be used: {cuda_problem()}")
        if not is_device_available(requested):
            raise RuntimeError(f"Requested device '{requested}' is not available on this machine")
        return torch.device(requested)
    for device_name in DEVICE_PREFERENCE:
        if is_device_available(device_name):
            return torch.device(device_name)
        if device_name == "cuda" and torch.cuda.is_available():
            print(f"[aeatmos] warning: GPU fallback: {cuda_problem()} Simulating on the CPU (much slower).",
                  file=sys.stderr, flush=True)
    return torch.device("cpu")

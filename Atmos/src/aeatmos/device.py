from __future__ import annotations

import torch

DEVICE_PREFERENCE = ("mps", "cuda", "cpu")


def is_device_available(device_name: str) -> bool:
    if device_name == "mps":
        return torch.backends.mps.is_available()
    if device_name == "cuda":
        return torch.cuda.is_available()
    return device_name == "cpu"


def select_device(requested: str | None = None) -> torch.device:
    if requested and requested != "auto":
        if not is_device_available(requested):
            raise RuntimeError(f"Requested device '{requested}' is not available on this machine")
        return torch.device(requested)
    for device_name in DEVICE_PREFERENCE:
        if is_device_available(device_name):
            return torch.device(device_name)
    return torch.device("cpu")

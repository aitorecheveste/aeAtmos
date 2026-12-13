from __future__ import annotations

from pathlib import Path
from typing import Literal, Mapping

import numpy as np
import OpenEXR
import torch

CHANNEL_SUFFIXES = ("R", "G", "B", "A")
METADATA_PREFIX = "aeatmos/"
Precision = Literal["half", "float"]
MetadataValue = int | float | str

_NUMPY_DTYPES: dict[Precision, type] = {"half": np.float16, "float": np.float32}


def _to_numpy(layer: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(layer, torch.Tensor):
        return layer.detach().to("cpu", torch.float32).numpy()
    return np.asarray(layer, dtype=np.float32)


def _validate_layer(layer_name: str, layer_array: np.ndarray, expected_shape: tuple[int, int] | None) -> None:
    if layer_array.ndim != 3 or not 1 <= layer_array.shape[0] <= len(CHANNEL_SUFFIXES):
        raise ValueError(f"Layer '{layer_name}' must have shape [channels(1-4), nz, nx], got {layer_array.shape}")
    if expected_shape is not None and layer_array.shape[1:] != expected_shape:
        raise ValueError(f"Layer '{layer_name}' has grid shape {layer_array.shape[1:]}, expected {expected_shape}")


def write_cache_frame(
    path: str | Path,
    layers: Mapping[str, torch.Tensor | np.ndarray],
    metadata: Mapping[str, MetadataValue] | None = None,
    precision: Precision = "half",
) -> Path:
    """Write sim layers shaped [channels, nz, nx] (row 0 = min Z) so Nuke shows min Z at the bottom."""
    if not layers:
        raise ValueError("At least one layer is required")
    if precision not in _NUMPY_DTYPES:
        raise ValueError(f"Unknown precision '{precision}', expected one of {list(_NUMPY_DTYPES)}")

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    channels: dict[str, np.ndarray] = {}
    grid_shape: tuple[int, int] | None = None
    for layer_name, layer in layers.items():
        layer_array = _to_numpy(layer)
        _validate_layer(layer_name, layer_array, grid_shape)
        grid_shape = layer_array.shape[1:]
        for channel_index, channel_array in enumerate(layer_array):
            image_rows = np.ascontiguousarray(np.flipud(channel_array)).astype(_NUMPY_DTYPES[precision])
            channels[f"{layer_name}.{CHANNEL_SUFFIXES[channel_index]}"] = image_rows

    header: dict[str, object] = {
        "compression": OpenEXR.ZIP_COMPRESSION,
        "type": OpenEXR.scanlineimage,
    }
    for key, value in (metadata or {}).items():
        header[f"{METADATA_PREFIX}{key}"] = value

    with OpenEXR.File(header, channels) as exr_file:
        exr_file.write(str(output_path))
    return output_path


def read_cache_frame(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, MetadataValue]]:
    """Read a cache frame back into float32 layers shaped [channels, nz, nx] (row 0 = min Z) plus metadata."""
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Cache frame not found: {input_path}")

    with OpenEXR.File(str(input_path), separate_channels=True) as exr_file:
        exr_header = dict(exr_file.header())
        exr_channels = {name: channel.pixels.copy() for name, channel in exr_file.channels().items()}

    channels_by_layer: dict[str, dict[str, np.ndarray]] = {}
    for channel_name, pixels in exr_channels.items():
        layer_name, _, suffix = channel_name.rpartition(".")
        if not layer_name or suffix not in CHANNEL_SUFFIXES:
            raise ValueError(f"Unexpected channel name '{channel_name}' in {input_path}")
        channels_by_layer.setdefault(layer_name, {})[suffix] = np.flipud(pixels).astype(np.float32)

    layers: dict[str, np.ndarray] = {}
    for layer_name, channel_arrays in channels_by_layer.items():
        ordered_suffixes = [suffix for suffix in CHANNEL_SUFFIXES if suffix in channel_arrays]
        if ordered_suffixes != list(CHANNEL_SUFFIXES[: len(ordered_suffixes)]):
            raise ValueError(f"Layer '{layer_name}' has non-contiguous channels {ordered_suffixes} in {input_path}")
        layers[layer_name] = np.stack([channel_arrays[suffix] for suffix in ordered_suffixes])

    metadata = {
        key[len(METADATA_PREFIX):]: value
        for key, value in exr_header.items()
        if key.startswith(METADATA_PREFIX)
    }
    return layers, metadata

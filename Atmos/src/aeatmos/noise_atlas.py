from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from aeatmos.io_exr import write_cache_frame

ATLAS_COLUMNS = 16


def _tileable_perlin(size: int, period: int, generator: torch.Generator) -> torch.Tensor:
    gradients = torch.randn(period, period, period, 3, generator=generator)
    gradients = gradients / gradients.norm(dim=-1, keepdim=True)
    coordinates = (torch.arange(size, dtype=torch.float32) + 0.5) * period / size
    grid_z, grid_y, grid_x = torch.meshgrid(coordinates, coordinates, coordinates, indexing="ij")
    cell = torch.stack([grid_x.floor(), grid_y.floor(), grid_z.floor()], dim=-1).long()
    local = torch.stack([grid_x, grid_y, grid_z], dim=-1) - cell
    fade = local * local * local * (local * (local * 6.0 - 15.0) + 10.0)

    result = torch.zeros(size, size, size)
    for corner_x in (0, 1):
        for corner_y in (0, 1):
            for corner_z in (0, 1):
                offset = torch.tensor([corner_x, corner_y, corner_z])
                corner = (cell + offset) % period
                gradient = gradients[corner[..., 2], corner[..., 1], corner[..., 0]]
                dot = (gradient * (local - offset)).sum(dim=-1)
                weight = (
                    (fade[..., 0] if corner_x else 1 - fade[..., 0])
                    * (fade[..., 1] if corner_y else 1 - fade[..., 1])
                    * (fade[..., 2] if corner_z else 1 - fade[..., 2])
                )
                result += weight * dot
    return result


def _tileable_worley(size: int, cells: int, generator: torch.Generator) -> torch.Tensor:
    features = torch.rand(cells, cells, cells, 3, generator=generator)
    coordinates = (torch.arange(size, dtype=torch.float32) + 0.5) * cells / size
    grid_z, grid_y, grid_x = torch.meshgrid(coordinates, coordinates, coordinates, indexing="ij")
    position = torch.stack([grid_x, grid_y, grid_z], dim=-1)
    cell = position.floor().long()
    nearest = torch.full((size, size, size), float("inf"))
    for offset_x in (-1, 0, 1):
        for offset_y in (-1, 0, 1):
            for offset_z in (-1, 0, 1):
                offset = torch.tensor([offset_x, offset_y, offset_z])
                neighbour = cell + offset
                wrapped = neighbour % cells
                feature = neighbour + features[wrapped[..., 2], wrapped[..., 1], wrapped[..., 0]]
                nearest = torch.minimum(nearest, (feature - position).norm(dim=-1))
    return (1.0 - nearest / math.sqrt(3.0)).clamp(0.0, 1.0)


def _normalise(field: torch.Tensor) -> torch.Tensor:
    return (field - field.min()) / (field.max() - field.min()).clamp(min=1e-9)


def _worley_fbm(size: int, base_cells: int, generator: torch.Generator) -> torch.Tensor:
    return _normalise(
        0.625 * _tileable_worley(size, base_cells, generator)
        + 0.25 * _tileable_worley(size, base_cells * 2, generator)
        + 0.125 * _tileable_worley(size, base_cells * 4, generator)
    )


def _ridged_fbm(size: int, generator: torch.Generator) -> torch.Tensor:
    """Sum of ridged Perlin octaves: thin sheets along the zero-crossing surfaces of each octave."""
    total = torch.zeros(size, size, size)
    weight_sum = 0.0
    for amplitude, period in ((0.55, 4), (0.3, 8), (0.15, 16)):
        octave = _tileable_perlin(size, period, generator)
        octave = octave / octave.abs().max().clamp(min=1e-9)
        total += amplitude * (1.0 - octave.abs()) ** 3
        weight_sum += amplitude
    return _normalise(total / weight_sum)


def build_noise_volume(size: int = 128, seed: int = 7) -> torch.Tensor:
    """Tileable [4, size, size, size] (z, y, x) volume (atlas v2):
    R Perlin-Worley, G Worley fBm (billows), B ridged Perlin fBm (smoke sheets), A Perlin fBm (warp)."""
    generator = torch.Generator().manual_seed(seed)
    perlin = _normalise(sum(
        amplitude * _tileable_perlin(size, period, generator)
        for amplitude, period in ((1.0, 4), (0.5, 8), (0.25, 16), (0.125, 32))
    ))
    low_worley = _worley_fbm(size, 4, generator)
    perlin_worley = ((perlin - (low_worley - 1.0)) / (1.0 - (low_worley - 1.0))).clamp(0.0, 1.0)
    warp_perlin = _normalise(sum(
        amplitude * _tileable_perlin(size, period, generator)
        for amplitude, period in ((1.0, 4), (0.5, 8), (0.25, 16))
    ))
    return torch.stack([
        _normalise(perlin_worley),
        _worley_fbm(size, 4, generator),
        _ridged_fbm(size, generator),
        warp_perlin,
    ])


def volume_to_atlas(volume: torch.Tensor, columns: int = ATLAS_COLUMNS) -> np.ndarray:
    """Pack z slices into a 2D atlas; each tile has a 1-pixel wrapped gutter so bilinear filtering tiles cleanly.
    Returns [channels, rows * (size + 2), columns * (size + 2)] with row 0 = image bottom (atlas tile 0 bottom-left)."""
    channels, depth, size, _ = volume.shape
    tile = size + 2
    rows = math.ceil(depth / columns)
    atlas = np.zeros((channels, rows * tile, columns * tile), dtype=np.float32)
    padded = np.pad(volume.numpy(), ((0, 0), (0, 0), (1, 1), (1, 1)), mode="wrap")
    for slice_index in range(depth):
        row, column = divmod(slice_index, columns)
        atlas[:, row * tile:(row + 1) * tile, column * tile:(column + 1) * tile] = padded[:, slice_index]
    return atlas


def write_noise_atlas(path: Path, size: int = 128, seed: int = 7) -> Path:
    atlas = volume_to_atlas(build_noise_volume(size, seed))
    metadata = {"noise_size": size, "noise_columns": ATLAS_COLUMNS, "noise_seed": seed}
    return write_cache_frame(path, {"noise": torch.from_numpy(atlas)}, metadata, precision="half")

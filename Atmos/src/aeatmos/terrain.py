from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import OpenEXR
import torch

from aeatmos.config import BoxTerrain, CylinderTerrain, ExrTerrain, InitialFogRegion, StepTerrain, TerrainFeature
from aeatmos.grid import StaggeredGrid


def read_first_channel(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Terrain height map not found: {path}")
    with OpenEXR.File(str(path), separate_channels=True) as exr_file:
        channels = {name: channel.pixels.copy() for name, channel in exr_file.channels().items()}
    preferred = next((name for name in ("scene.R", "R", "Y") if name in channels), sorted(channels)[0])
    return np.flipud(channels[preferred]).astype(np.float32)


def resample_nearest(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    rows = np.minimum((np.arange(shape[0]) + 0.5) * image.shape[0] / shape[0], image.shape[0] - 1).astype(np.int64)
    columns = np.minimum((np.arange(shape[1]) + 0.5) * image.shape[1] / shape[1], image.shape[1] - 1).astype(np.int64)
    return image[rows[:, None], columns[None, :]]


def build_terrain(grid: StaggeredGrid, features: list[TerrainFeature], base_dir: Path | None = None) -> torch.Tensor:
    terrain = grid.zeros(grid.centre_shape)
    world_x, world_z = grid.world_centre_positions()
    for feature in features:
        if isinstance(feature, BoxTerrain):
            inside = (
                ((world_x - feature.center[0]).abs() <= feature.size[0] / 2)
                & ((world_z - feature.center[1]).abs() <= feature.size[1] / 2)
            )
            terrain = torch.where(inside, torch.maximum(terrain, torch.tensor(feature.height, device=grid.device)), terrain)
        elif isinstance(feature, StepTerrain):
            coordinate = world_x if feature.axis == "x" else world_z
            step = torch.where(coordinate < feature.position, feature.height_min_side, feature.height_max_side)
            terrain = torch.maximum(terrain, step.to(torch.float32))
        elif isinstance(feature, CylinderTerrain):
            distance = torch.hypot(world_x - feature.center[0], world_z - feature.center[1])
            heights = torch.where(distance <= feature.radius, feature.height, 0.0)
            if feature.inner_radius > 0.0:
                heights = torch.where(distance < feature.inner_radius, feature.inner_height, heights)
            terrain = torch.maximum(terrain, heights.to(torch.float32))
        elif isinstance(feature, ExrTerrain):
            path = Path(feature.path)
            if not path.is_absolute() and base_dir is not None:
                path = base_dir / path
            heights = resample_nearest(read_first_channel(path), grid.centre_shape)
            terrain = torch.maximum(terrain, torch.from_numpy(heights.copy()).to(grid.device))
    return terrain


def layer_noise(world_x: torch.Tensor, world_z: torch.Tensor, scale: float, seed: int) -> torch.Tensor:
    """Smooth fBm-like field in [-1, 1] from random plane waves, three octaves (deterministic per seed)."""
    generator = torch.Generator().manual_seed(seed)
    total = torch.zeros_like(world_x)
    for octave in range(3):
        frequency = 2.0 * math.pi * 2.0 ** octave / scale
        for _ in range(4):
            angle, phase = (torch.rand(2, generator=generator) * 2.0 * math.pi).tolist()
            wave = frequency * (world_x * math.cos(angle) + world_z * math.sin(angle)) + phase
            total = total + 0.5 ** octave * torch.cos(wave)
    return total / total.abs().max().clamp(min=1e-6)


def initial_fog_thickness(world_x: torch.Tensor, world_z: torch.Tensor, regions: list[InitialFogRegion],
                          seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Layer thickness (m) and coldness of the initial fog regions; later regions overwrite earlier ones."""
    thickness = torch.zeros_like(world_x)
    coldness = torch.zeros_like(world_x)
    for index, region in enumerate(regions):
        inside = (
            (world_x >= region.x_range[0]) & (world_x <= region.x_range[1])
            & (world_z >= region.z_range[0]) & (world_z <= region.z_range[1])
        )
        local = torch.full_like(thickness, region.depth)
        if region.depth_noise > 0.0:
            local = local * (1.0 + region.depth_noise * layer_noise(world_x, world_z, region.noise_scale, seed + index))
        if region.edge > 0.0:
            border = torch.minimum(
                torch.minimum(world_x - region.x_range[0], region.x_range[1] - world_x),
                torch.minimum(world_z - region.z_range[0], region.z_range[1] - world_z),
            )
            local = local * (border / region.edge).clamp(0.0, 1.0)
        thickness = torch.where(inside, local.clamp(min=0.0), thickness)
        coldness = torch.where(inside, torch.full_like(coldness, region.coldness), coldness)
    return thickness, coldness


def build_initial_fog(
    grid: StaggeredGrid, regions: list[InitialFogRegion], seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    world_x, world_z = grid.world_centre_positions()
    return initial_fog_thickness(world_x, world_z, regions, seed)

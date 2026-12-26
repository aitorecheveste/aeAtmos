"""Density upres for the slab, in the spirit of Wavelet Turbulence (Kim et al. 2008).

A finer density grid (factor 2) covers the lower part of the slab, where the fog lives. Once per frame it is advected in
CFL-limited substeps (MacCormack, clamped) with the coarse velocity plus a sub-grid curl-noise velocity whose amplitude follows the local
coarse vorticity, so filaments only appear where the flow is actually stirred. The large scales are then pinned to
the coarse simulation: fine <- up(coarse) + presence * (fine - up(down(fine))), where `presence` fades the detail out
where the coarse density vanishes (otherwise clamping its negative half at 0 grows a halo around fast, stirred flows).
Mass and position come from the physics; only the detail below the coarse voxel is synthesised.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as functional

from aeatmos.noise_atlas import _tileable_perlin
from aeatmos.slab3d import SlabSolver, SlabState

MAX_SHIFT_PER_SUBSTEP = 2.0
MAX_SUBSTEPS = 16
DETAIL_PRESENCE = 0.02


def _upsample(volume: torch.Tensor, factor: int) -> torch.Tensor:
    return functional.interpolate(volume[None, None], scale_factor=factor, mode="trilinear", align_corners=False)[0, 0]


def _downsample(volume: torch.Tensor, factor: int) -> torch.Tensor:
    return functional.avg_pool3d(volume[None, None], factor)[0, 0]


def _neighbourhood_bounds(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if field.device.type != "cpu":
        high = functional.max_pool3d(field[None, None], 3, stride=1, padding=1)
        low = -functional.max_pool3d(-field[None, None], 3, stride=1, padding=1)
        return low[0, 0], high[0, 0]

    # A 3x3x3 min or max separates into three 1D passes. Use the same
    # out-of-volume sentinel as max_pool3d for both extrema.
    low = functional.pad(field, (1, 1, 1, 1, 1, 1), value=math.inf)
    high = functional.pad(field, (1, 1, 1, 1, 1, 1), value=-math.inf)
    for axis, length in enumerate(field.shape):
        a, b, c = (low.narrow(axis, offset, length) for offset in range(3))
        low = torch.minimum(torch.minimum(a, b), c)
        a, b, c = (high.narrow(axis, offset, length) for offset in range(3))
        high = torch.maximum(torch.maximum(a, b), c)
    return low, high


class DensityUpres:
    def __init__(self, solver: SlabSolver, factor: int, height: float, turbulence: float, scale: float,
                 speed: float = 0.3, seed: int = 0) -> None:
        self.solver = solver
        self.factor = factor
        self.coarse_slices = max(2, min(solver.size_y, math.ceil(height / solver.voxel)))
        self.shape = (self.coarse_slices * factor, solver.size_z * factor, solver.size_x * factor)
        self.voxel = solver.voxel / factor
        self.turbulence = turbulence
        self.scale = scale
        self.speed = speed
        self.density: torch.Tensor | None = None
        self._noise: tuple[torch.Tensor, ...] | None = None
        self._noise_time = -1.0
        device = solver.device
        size_y, size_z, size_x = self.shape
        axes = [torch.arange(count, device=device, dtype=torch.float32) + 0.5 for count in (size_y, size_z, size_x)]
        self.centre_y, self.centre_z, self.centre_x = torch.meshgrid(*axes, indexing="ij")
        generator = torch.Generator().manual_seed(seed + 101)
        tiles = []
        for _ in range(3):
            tile = _tileable_perlin(32, 4, generator) + 0.5 * _tileable_perlin(32, 8, generator)
            tiles.append(tile / tile.abs().max())
        tile = torch.stack(tiles)
        self.tile = torch.cat([tile[:, -1:], tile, tile[:, :1]], dim=1)
        self.tile = torch.cat([self.tile[:, :, -1:], self.tile, self.tile[:, :, :1]], dim=2)
        self.tile = torch.cat([self.tile[:, :, :, -1:], self.tile, self.tile[:, :, :, :1]], dim=3).to(device)
        spacing = scale / tile.shape[-1]

        def periodic(field: torch.Tensor, dim: int) -> torch.Tensor:
            return (torch.roll(field, -1, dim) - torch.roll(field, 1, dim)) / (2.0 * spacing)
        curl = solver._curl(tile, periodic)
        self.curl_rms = float(torch.sqrt((curl[0] ** 2 + curl[1] ** 2 + curl[2] ** 2).mean()))

    def _sample(self, volume: torch.Tensor, index_y: torch.Tensor, index_z: torch.Tensor, index_x: torch.Tensor) -> torch.Tensor:
        """Trilinear sample of a (Y, Z, X) volume at continuous cell indices (centre of cell i at i)."""
        size_y, size_z, size_x = volume.shape[-3:]
        grid = torch.stack([(2.0 * index_x + 1.0) / size_x - 1.0, (2.0 * index_z + 1.0) / size_z - 1.0,
                            (2.0 * index_y + 1.0) / size_y - 1.0], dim=-1)[None]
        batch = volume.reshape(1, -1, size_y, size_z, size_x)
        return functional.grid_sample(batch, grid, mode="bilinear", padding_mode="border", align_corners=False)[0]

    def _noise_velocity(self, time: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Refreshed at 24 Hz: the pattern drifts slowly compared with the substep."""
        if self._noise is not None and abs(time - self._noise_time) < 1.0 / 24.0:
            return self._noise
        size = self.tile.shape[-1] - 2
        drift = time * self.speed / self.scale * size
        to_tile = self.voxel / self.scale * size
        coordinates = [(self.centre_y * to_tile + drift * 0.37) % size + 0.5, (self.centre_z * to_tile + drift * 0.61) % size + 0.5,
                       (self.centre_x * to_tile + drift) % size + 0.5]
        potential = self._sample(self.tile, *coordinates)
        curl = self.solver._curl(potential, lambda field, dim: self.solver._central_difference(field, dim, self.voxel))
        self._noise = tuple(component / max(self.curl_rms, 1e-9) for component in curl)
        self._noise_time = time
        return self._noise

    def _coarse_fields(self, state: SlabState) -> tuple[torch.Tensor, ...]:
        slices = self.coarse_slices
        velocity_x, velocity_y, velocity_z = self.solver._centre_velocity(state)
        spacing = self.solver.voxel
        derivative = self.solver._central_difference
        vorticity = torch.sqrt((derivative(velocity_z, 0, spacing) - derivative(velocity_y, 1, spacing)) ** 2
                               + (derivative(velocity_x, 1, spacing) - derivative(velocity_z, 2, spacing)) ** 2
                               + (derivative(velocity_y, 2, spacing) - derivative(velocity_x, 0, spacing)) ** 2)
        energy = vorticity * spacing
        fields = (velocity_x, velocity_y, velocity_z, energy, state.density)
        return tuple(_upsample(field[:slices].contiguous(), self.factor) for field in fields)

    def step(self, state: SlabState, time_step: float) -> None:
        """Advance the fine density over `time_step` (one frame), in substeps that move it at most
        `MAX_SHIFT_PER_SUBSTEP` fine voxels, so fast flows (jets) are carried rather than scrambled."""
        velocity_x, velocity_y, velocity_z, energy, coarse_density = self._coarse_fields(state)
        solid = self.solver.solid[:self.coarse_slices].repeat_interleave(self.factor, 0).repeat_interleave(
            self.factor, 1).repeat_interleave(self.factor, 2)
        if self.density is None:
            self.density = coarse_density.clamp(0.0, 1.0)
        amplitude = self.turbulence * energy
        fastest = float(torch.sqrt(velocity_x ** 2 + velocity_y ** 2 + velocity_z ** 2).max()) + float(amplitude.max())
        substeps = min(MAX_SUBSTEPS, max(1, math.ceil(fastest * time_step / self.voxel / MAX_SHIFT_PER_SUBSTEP)))
        presence = (coarse_density / DETAIL_PRESENCE).clamp(0.0, 1.0)
        noise_x, noise_y, noise_z = self._noise_velocity(state.time)
        scale = time_step / substeps / self.voxel
        shift_x = (velocity_x + amplitude * noise_x) * scale
        shift_y = (velocity_y + amplitude * noise_y) * scale
        shift_z = (velocity_z + amplitude * noise_z) * scale
        centre_y, centre_z, centre_x = self.centre_y - 0.5, self.centre_z - 0.5, self.centre_x - 0.5
        for _ in range(substeps):
            field = self.density
            forward = self._sample(field, centre_y - shift_y, centre_z - shift_z, centre_x - shift_x)[0]
            returned = self._sample(forward, centre_y + shift_y, centre_z + shift_z, centre_x + shift_x)[0]
            low, high = _neighbourhood_bounds(field)
            high = self._sample(high, centre_y - shift_y, centre_z - shift_z, centre_x - shift_x)[0]
            low = self._sample(low, centre_y - shift_y, centre_z - shift_z, centre_x - shift_x)[0]
            advected = torch.minimum(torch.maximum(forward + 0.5 * (field - returned), low), high)
            detail = advected - _upsample(_downsample(advected, self.factor), self.factor)
            guided = coarse_density + detail * presence
            self.density = torch.where(solid, torch.zeros_like(guided), guided.clamp(0.0, 1.0))

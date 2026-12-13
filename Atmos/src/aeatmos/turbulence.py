from __future__ import annotations

import math

import torch

from aeatmos.config import PhysicsConfig
from aeatmos.grid import StaggeredGrid, face_x_to_centre, face_z_to_centre

PRESENCE_DEPTH = 0.005
MODES_PER_OCTAVE = 24
OCTAVE_AMPLITUDES = (1.0, 0.5)
PHASE_DRIFT_HERTZ = 0.15
STREAM_REFRESH_SECONDS = 1.0 / 48.0


def _presence(depth: torch.Tensor) -> torch.Tensor:
    return (depth / PRESENCE_DEPTH).clamp(0.0, 1.0)


def _corner_average(cell_values: torch.Tensor) -> torch.Tensor:
    padded = torch.nn.functional.pad(cell_values[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    return 0.25 * (padded[:-1, :-1] + padded[:-1, 1:] + padded[1:, :-1] + padded[1:, 1:])


class TurbulenceForcing:
    """Vorticity confinement plus curl-noise stirring, both limited to where there is fog."""

    def __init__(self, grid: StaggeredGrid, physics: PhysicsConfig, seed: int = 0) -> None:
        self.grid = grid
        self.physics = physics
        generator = torch.Generator().manual_seed(seed)
        corner_z, corner_x = torch.meshgrid(
            torch.arange(grid.resolution_z + 1, dtype=torch.float32),
            torch.arange(grid.resolution_x + 1, dtype=torch.float32),
            indexing="ij",
        )
        self._corner_x = (grid.origin_x + corner_x * grid.cell_size).to(grid.device)
        self._corner_z = (grid.origin_z + corner_z * grid.cell_size).to(grid.device)

        wave_numbers, amplitudes, phases, drifts = [], [], [], []
        for octave, amplitude in enumerate(OCTAVE_AMPLITUDES):
            base = 2.0 * math.pi / (physics.noise_scale / (2 ** octave))
            angles = torch.rand(MODES_PER_OCTAVE, generator=generator) * 2.0 * math.pi
            magnitudes = base * (0.75 + 0.5 * torch.rand(MODES_PER_OCTAVE, generator=generator))
            wave_numbers.append(torch.stack([magnitudes * torch.cos(angles), magnitudes * torch.sin(angles)], dim=1))
            amplitudes.append(torch.full((MODES_PER_OCTAVE,), amplitude / (base * math.sqrt(MODES_PER_OCTAVE))))
            phases.append(torch.rand(MODES_PER_OCTAVE, generator=generator) * 2.0 * math.pi)
            drifts.append((torch.rand(MODES_PER_OCTAVE, generator=generator) - 0.5) * 4.0 * math.pi * PHASE_DRIFT_HERTZ)
        self._wave_numbers = torch.cat(wave_numbers).to(grid.device)
        self._amplitudes = torch.cat(amplitudes).to(grid.device)
        self._phases = torch.cat(phases).to(grid.device)
        self._drifts = torch.cat(drifts).to(grid.device)
        self._cached_stream: torch.Tensor | None = None
        self._cached_time = -math.inf

    @property
    def enabled(self) -> bool:
        return self.physics.vorticity_confinement > 0.0 or self.physics.noise_forcing > 0.0

    def stream_function(self, time: float) -> torch.Tensor:
        """Unit-gradient stream function at cell corners [nz + 1, nx + 1]."""
        phase = (
            self._corner_x[..., None] * self._wave_numbers[:, 0]
            + self._corner_z[..., None] * self._wave_numbers[:, 1]
            + self._phases
            + self._drifts * time
        )
        return (torch.sin(phase) * self._amplitudes).sum(dim=-1)

    def apply(self, velocity_x: torch.Tensor, velocity_z: torch.Tensor, depth: torch.Tensor,
              time: float, time_step: float) -> tuple[torch.Tensor, torch.Tensor]:
        if self.physics.noise_forcing > 0.0:
            velocity_x, velocity_z = self._apply_curl_noise(velocity_x, velocity_z, depth, time, time_step)
        if self.physics.vorticity_confinement > 0.0:
            velocity_x, velocity_z = self._apply_vorticity_confinement(velocity_x, velocity_z, depth, time_step)
        return velocity_x, velocity_z

    def _stream_for_time(self, time: float) -> torch.Tensor:
        if self._cached_stream is None or abs(time - self._cached_time) >= STREAM_REFRESH_SECONDS:
            self._cached_stream = self.stream_function(time)
            self._cached_time = time
        return self._cached_stream

    def _apply_curl_noise(self, velocity_x, velocity_z, depth, time, time_step):
        stream = self._stream_for_time(time) * _corner_average(_presence(depth))
        scale = self.physics.noise_forcing * time_step / self.grid.cell_size
        force_x = (stream[1:, :] - stream[:-1, :]) * scale
        force_z = -(stream[:, 1:] - stream[:, :-1]) * scale
        return velocity_x + force_x, velocity_z + force_z

    def _apply_vorticity_confinement(self, velocity_x, velocity_z, depth, time_step):
        cell_size = self.grid.cell_size
        centre_x = face_x_to_centre(velocity_x)
        centre_z = face_z_to_centre(velocity_z)
        padded_x = torch.nn.functional.pad(centre_x[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        padded_z = torch.nn.functional.pad(centre_z[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        vorticity = (
            (padded_z[1:-1, 2:] - padded_z[1:-1, :-2]) - (padded_x[2:, 1:-1] - padded_x[:-2, 1:-1])
        ) / (2.0 * cell_size)

        magnitude = torch.nn.functional.pad(vorticity.abs()[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        gradient_x = (magnitude[1:-1, 2:] - magnitude[1:-1, :-2]) / (2.0 * cell_size)
        gradient_z = (magnitude[2:, 1:-1] - magnitude[:-2, 1:-1]) / (2.0 * cell_size)
        norm = torch.sqrt(gradient_x ** 2 + gradient_z ** 2).clamp(min=1e-9)
        strength = self.physics.vorticity_confinement * cell_size * vorticity * _presence(depth)
        force_x_centre = strength * gradient_z / norm
        force_z_centre = -strength * gradient_x / norm

        padded_force_x = torch.nn.functional.pad(force_x_centre, (1, 1))
        padded_force_z = torch.nn.functional.pad(force_z_centre, (0, 0, 1, 1))
        force_x = 0.5 * (padded_force_x[:, :-1] + padded_force_x[:, 1:])
        force_z = 0.5 * (padded_force_z[:-1, :] + padded_force_z[1:, :])
        return velocity_x + force_x * time_step, velocity_z + force_z * time_step

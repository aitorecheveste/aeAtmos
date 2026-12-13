from __future__ import annotations

import math

import torch

from aeatmos.grid import StaggeredGrid, sample_centre
from aeatmos.swe import FogState

ENERGY_REFERENCE_PER_SECOND = 1.0
PRESENCE_DEPTH = 0.002


def phase_fraction(time: float, period_seconds: float, phase_index: int) -> float:
    value = time / period_seconds + 0.5 * phase_index
    return value - math.floor(value)


def phase_zero_weight(time: float, period_seconds: float) -> float:
    """Blend weight of phase 0: zero at its own reset, one half a period later. Phase 1 gets 1 - weight."""
    return 1.0 - abs(1.0 - 2.0 * phase_fraction(time, period_seconds, 0))


class AdvectedCoordinates:
    """Two-phase advected texture coordinates (Neyret 2003) stored as displacement from rest position, in metres."""

    def __init__(self, grid: StaggeredGrid, period_seconds: float) -> None:
        self.grid = grid
        self.period_seconds = period_seconds
        self.displacements = [grid.zeros((2, *grid.centre_shape)), grid.zeros((2, *grid.centre_shape))]
        self._centre_x, self._centre_z = grid.centre_positions()

    def advance(self, state: FogState, time_before: float, time_step: float) -> None:
        velocity_x, velocity_z = state.centre_velocity()
        departure_x = self._centre_x - velocity_x * time_step / self.grid.cell_size
        departure_z = self._centre_z - velocity_z * time_step / self.grid.cell_size
        time_after = time_before + time_step
        for phase_index, displacement in enumerate(self.displacements):
            moved_x = sample_centre(displacement[0], departure_x, departure_z)[0] - velocity_x * time_step
            moved_z = sample_centre(displacement[1], departure_x, departure_z)[0] - velocity_z * time_step
            wrapped = phase_fraction(time_after, self.period_seconds, phase_index) < phase_fraction(
                time_before, self.period_seconds, phase_index
            )
            if wrapped:
                moved_x = torch.zeros_like(moved_x)
                moved_z = torch.zeros_like(moved_z)
            self.displacements[phase_index] = torch.stack([moved_x, moved_z])

    def layer(self) -> torch.Tensor:
        return torch.cat(self.displacements)


def detail_energy(state: FogState, cell_size: float) -> torch.Tensor:
    """0-1 measure of local stirring (Frobenius norm of the velocity gradient), only where there is fog."""
    velocity_x, velocity_z = state.centre_velocity()
    gradients = []
    for component in (velocity_x, velocity_z):
        padded = torch.nn.functional.pad(component[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        gradients.append((padded[1:-1, 2:] - padded[1:-1, :-2]) / (2.0 * cell_size))
        gradients.append((padded[2:, 1:-1] - padded[:-2, 1:-1]) / (2.0 * cell_size))
    magnitude = torch.sqrt(sum(gradient * gradient for gradient in gradients))
    presence = (state.depth / PRESENCE_DEPTH).clamp(0.0, 1.0)
    return (1.0 - torch.exp(-magnitude / ENERGY_REFERENCE_PER_SECOND)) * presence

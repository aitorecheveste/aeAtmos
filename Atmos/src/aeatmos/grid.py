from __future__ import annotations

from dataclasses import dataclass

import torch

from aeatmos.config import DomainConfig


@dataclass(frozen=True)
class StaggeredGrid:
    """C-grid in cell units: cell (j, i) centre at (i + 0.5, j + 0.5); x faces at (i, j + 0.5); z faces at (i + 0.5, j)."""

    resolution_x: int
    resolution_z: int
    cell_size: float
    origin_x: float
    origin_z: float
    device: torch.device

    @classmethod
    def from_domain(cls, domain: DomainConfig, device: torch.device) -> StaggeredGrid:
        return cls(domain.resolution_x, domain.resolution_z, domain.cell_size, domain.origin_x, domain.origin_z, device)

    @property
    def centre_shape(self) -> tuple[int, int]:
        return self.resolution_z, self.resolution_x

    @property
    def face_x_shape(self) -> tuple[int, int]:
        return self.resolution_z, self.resolution_x + 1

    @property
    def face_z_shape(self) -> tuple[int, int]:
        return self.resolution_z + 1, self.resolution_x

    def zeros(self, shape: tuple[int, int]) -> torch.Tensor:
        return torch.zeros(shape, dtype=torch.float32, device=self.device)

    def positions(self, shape: tuple[int, int], offset_x: float, offset_z: float) -> tuple[torch.Tensor, torch.Tensor]:
        rows, columns = shape
        position_z, position_x = torch.meshgrid(
            torch.arange(rows, dtype=torch.float32, device=self.device) + offset_z,
            torch.arange(columns, dtype=torch.float32, device=self.device) + offset_x,
            indexing="ij",
        )
        return position_x, position_z

    def centre_positions(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.positions(self.centre_shape, 0.5, 0.5)

    def face_x_positions(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.positions(self.face_x_shape, 0.0, 0.5)

    def face_z_positions(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.positions(self.face_z_shape, 0.5, 0.0)

    def world_centre_positions(self) -> tuple[torch.Tensor, torch.Tensor]:
        position_x, position_z = self.centre_positions()
        return self.origin_x + position_x * self.cell_size, self.origin_z + position_z * self.cell_size


def sample_bilinear(
    field: torch.Tensor, index_x: torch.Tensor, index_z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `field` at continuous array indices (clamped to the edges). Returns value, corner min, corner max."""
    rows, columns = field.shape
    clamped_x = index_x.clamp(0.0, columns - 1.0)
    clamped_z = index_z.clamp(0.0, rows - 1.0)
    x0 = clamped_x.floor().long().clamp(max=max(columns - 2, 0))
    z0 = clamped_z.floor().long().clamp(max=max(rows - 2, 0))
    x1 = (x0 + 1).clamp(max=columns - 1)
    z1 = (z0 + 1).clamp(max=rows - 1)
    weight_x = clamped_x - x0
    weight_z = clamped_z - z0
    value_00 = field[z0, x0]
    value_01 = field[z0, x1]
    value_10 = field[z1, x0]
    value_11 = field[z1, x1]
    bottom = value_00 + (value_01 - value_00) * weight_x
    top = value_10 + (value_11 - value_10) * weight_x
    value = bottom + (top - bottom) * weight_z
    corner_min = torch.minimum(torch.minimum(value_00, value_01), torch.minimum(value_10, value_11))
    corner_max = torch.maximum(torch.maximum(value_00, value_01), torch.maximum(value_10, value_11))
    return value, corner_min, corner_max


def sample_face_x(velocity_x: torch.Tensor, position_x: torch.Tensor, position_z: torch.Tensor):
    return sample_bilinear(velocity_x, position_x, position_z - 0.5)


def sample_face_z(velocity_z: torch.Tensor, position_x: torch.Tensor, position_z: torch.Tensor):
    return sample_bilinear(velocity_z, position_x - 0.5, position_z)


def sample_centre(field: torch.Tensor, position_x: torch.Tensor, position_z: torch.Tensor):
    return sample_bilinear(field, position_x - 0.5, position_z - 0.5)


def face_x_to_centre(velocity_x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (velocity_x[:, :-1] + velocity_x[:, 1:])


def face_z_to_centre(velocity_z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (velocity_z[:-1, :] + velocity_z[1:, :])

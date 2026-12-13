from __future__ import annotations

import math

import torch

from aeatmos.swe import FogState

STEP_THRESHOLD = 0.02
SOURCE_DEPTH_THRESHOLD = 1e-3
FRONT_REFERENCE_PER_METRE = 8.0
POUR_REFERENCE_SPEED = 0.2


def _shift(field: torch.Tensor, offset_row: int, offset_column: int, fill: float) -> torch.Tensor:
    """Value of the neighbour at (row + offset_row, column + offset_column), `fill` outside the grid."""
    rows, columns = field.shape
    shifted = torch.full_like(field, fill)
    source_rows = slice(max(offset_row, 0), rows + min(offset_row, 0))
    target_rows = slice(max(-offset_row, 0), rows + min(-offset_row, 0))
    source_columns = slice(max(offset_column, 0), columns + min(offset_column, 0))
    target_columns = slice(max(-offset_column, 0), columns + min(-offset_column, 0))
    shifted[target_rows, target_columns] = field[source_rows, source_columns]
    return shifted


def curtain_layer(state: FogState, cell_size: float, radius_cells: int = 6) -> torch.Tensor:
    """Per cell on the low side of a terrain step: [edge height above local ground (m), fog depth at the lip (m),
    proximity 0-1 (1 at the wall), pour 0-1 (how much the lip fog flows towards this cell)]."""
    terrain, depth = state.terrain, state.depth
    velocity_x, velocity_z = state.centre_velocity()
    best_score = torch.zeros_like(depth)
    edge_height = torch.zeros_like(depth)
    lip_depth = torch.zeros_like(depth)
    proximity = torch.zeros_like(depth)
    pour = torch.zeros_like(depth)

    for offset_row in range(-radius_cells, radius_cells + 1):
        for offset_column in range(-radius_cells, radius_cells + 1):
            distance = math.hypot(offset_row, offset_column)
            if distance == 0.0 or distance > radius_cells:
                continue
            neighbour_terrain = _shift(terrain, offset_row, offset_column, -1e6)
            neighbour_depth = _shift(depth, offset_row, offset_column, 0.0)
            neighbour_velocity_x = _shift(velocity_x, offset_row, offset_column, 0.0)
            neighbour_velocity_z = _shift(velocity_z, offset_row, offset_column, 0.0)
            height = neighbour_terrain - terrain
            closeness = 1.0 - (distance - 1.0) / radius_cells
            outward = -(neighbour_velocity_x * offset_column + neighbour_velocity_z * offset_row) / distance
            pouring = (0.3 + 0.7 * (outward / POUR_REFERENCE_SPEED).clamp(0.0, 1.0))
            valid = (height > STEP_THRESHOLD) & (neighbour_depth > SOURCE_DEPTH_THRESHOLD)
            score = torch.where(valid, closeness * neighbour_depth * pouring, torch.zeros_like(depth))
            better = score > best_score
            best_score = torch.where(better, score, best_score)
            edge_height = torch.where(better, height, edge_height)
            lip_depth = torch.where(better, neighbour_depth, lip_depth)
            proximity = torch.where(better, torch.full_like(depth, closeness), proximity)
            pour = torch.where(better, pouring, pour)
    return torch.stack([edge_height, lip_depth, proximity, pour])


def front_strength(state: FogState, cell_size: float) -> torch.Tensor:
    """0-1: how much a cell sits on the advancing edge of the current (relative depth gradient)."""
    depth = state.depth
    padded = torch.nn.functional.pad(depth[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    gradient_x = (padded[1:-1, 2:] - padded[1:-1, :-2]) / (2.0 * cell_size)
    gradient_z = (padded[2:, 1:-1] - padded[:-2, 1:-1]) / (2.0 * cell_size)
    relative = torch.sqrt(gradient_x ** 2 + gradient_z ** 2) / (depth + 0.005)
    return (relative / (relative + FRONT_REFERENCE_PER_METRE)) * (depth > 1e-4)

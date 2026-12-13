"""Moving solid obstacles of the slab: analytic shapes with keyframed position, elevation and rotation.

Local frame of every shape: base centre at the origin, Y up. World transform M = T(translation) T(pivot) R T(-pivot),
with R built in Nuke's default rot_order ZXY (Z applied first, then X, then Y), so the same matrices drive the
voxelised solid in the simulation and the geometry in Nuke (written per frame to the cache's obstacles.json).
"""
from __future__ import annotations

import math

import torch

from aeatmos.config import ObstacleConfig

Matrix = list[list[float]]


def _matmul(left: Matrix, right: Matrix) -> Matrix:
    return [[sum(left[row][k] * right[k][column] for k in range(len(right))) for column in range(len(right[0]))]
            for row in range(len(left))]


def rotation_matrix(degrees: tuple[float, float, float]) -> Matrix:
    rx, ry, rz = (math.radians(value) for value in degrees)
    rot_x = [[1.0, 0.0, 0.0], [0.0, math.cos(rx), -math.sin(rx)], [0.0, math.sin(rx), math.cos(rx)]]
    rot_y = [[math.cos(ry), 0.0, math.sin(ry)], [0.0, 1.0, 0.0], [-math.sin(ry), 0.0, math.cos(ry)]]
    rot_z = [[math.cos(rz), -math.sin(rz), 0.0], [math.sin(rz), math.cos(rz), 0.0], [0.0, 0.0, 1.0]]
    return _matmul(rot_y, _matmul(rot_x, rot_z))


def pose(obstacle: ObstacleConfig, frame: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """(translation (x, elevation, z), rotation in degrees) at a continuous frame: linear between keyframes, held outside."""
    keyframes = obstacle.keyframes

    def unpack(keyframe):
        return (keyframe.position[0], keyframe.elevation, keyframe.position[1]), tuple(keyframe.rotation)

    if frame <= keyframes[0].frame:
        return unpack(keyframes[0])
    if frame >= keyframes[-1].frame:
        return unpack(keyframes[-1])
    for previous, following in zip(keyframes, keyframes[1:]):
        if previous.frame <= frame <= following.frame:
            blend = (frame - previous.frame) / max(following.frame - previous.frame, 1e-9)
            (start_t, start_r), (end_t, end_r) = unpack(previous), unpack(following)
            translation = tuple(a + (b - a) * blend for a, b in zip(start_t, end_t))
            rotation = tuple(a + (b - a) * blend for a, b in zip(start_r, end_r))
            return translation, rotation
    return unpack(keyframes[-1])


def world_matrix(obstacle: ObstacleConfig, frame: float) -> Matrix:
    """4x4 row-major, column-vector convention."""
    translation, rotation = pose(obstacle, frame)
    rotation_part = rotation_matrix(rotation)
    pivot = obstacle.pivot
    rotated_pivot = [sum(rotation_part[row][k] * pivot[k] for k in range(3)) for row in range(3)]
    offset = [translation[row] + pivot[row] - rotated_pivot[row] for row in range(3)]
    return [rotation_part[0] + [offset[0]], rotation_part[1] + [offset[1]], rotation_part[2] + [offset[2]],
            [0.0, 0.0, 0.0, 1.0]]


def is_moving(obstacle: ObstacleConfig) -> bool:
    first = obstacle.keyframes[0]
    return any((keyframe.position, keyframe.elevation, tuple(keyframe.rotation))
               != (first.position, first.elevation, tuple(first.rotation)) for keyframe in obstacle.keyframes[1:])


def _apply(matrix: Matrix, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
    return (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z + matrix[0][3],
            matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z + matrix[1][3],
            matrix[2][0] * x + matrix[2][1] * y + matrix[2][2] * z + matrix[2][3])


def _inverse(matrix: Matrix) -> Matrix:
    rotation_t = [[matrix[column][row] for column in range(3)] for row in range(3)]
    offset = [-sum(rotation_t[row][k] * matrix[k][3] for k in range(3)) for row in range(3)]
    return [rotation_t[0] + [offset[0]], rotation_t[1] + [offset[1]], rotation_t[2] + [offset[2]], [0.0, 0.0, 0.0, 1.0]]


def inside(obstacle: ObstacleConfig, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Point-in-shape test in the shape's local frame."""
    half_x, half_z = obstacle.size[0] / 2.0, obstacle.size[1] / 2.0
    radius = half_x
    if obstacle.kind == "box":
        return (x.abs() <= half_x) & (z.abs() <= half_z) & (y >= 0.0) & (y <= obstacle.height)
    if obstacle.kind == "cylinder":
        return (x * x + z * z <= radius * radius) & (y >= 0.0) & (y <= obstacle.height)
    if obstacle.kind == "sphere":
        return x * x + (y - radius) ** 2 + z * z <= radius * radius
    axis_y = y.clamp(radius, max(obstacle.height - radius, radius))
    return x * x + (y - axis_y) ** 2 + z * z <= radius * radius


def solid_and_velocity(obstacle: ObstacleConfig, frame: float, fps: float, x: torch.Tensor, y: torch.Tensor,
                       z: torch.Tensor, epsilon: float = 0.05) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Voxel mask of the obstacle at `frame` and the rigid-body velocity (m/s) of its material points."""
    matrix = world_matrix(obstacle, frame)
    local_x, local_y, local_z = _apply(_inverse(matrix), x, y, z)
    mask = inside(obstacle, local_x, local_y, local_z)
    next_x, next_y, next_z = _apply(world_matrix(obstacle, frame + epsilon), local_x, local_y, local_z)
    scale = fps / epsilon
    zero = torch.zeros_like(x)
    velocity = tuple(torch.where(mask, (moved - now) * scale, zero) for moved, now in ((next_x, x), (next_y, y), (next_z, z)))
    return mask, velocity

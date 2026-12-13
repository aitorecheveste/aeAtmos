"""Triangle-mesh obstacles: OBJ files or OBJ sequences (Nuke's WriteGeo writes one per frame) voxelised on the slab.

Closed meshes: voxelisation counts, for every vertical column of voxels, how many triangles the column's centre line
crosses below each voxel centre: an odd count is inside. Triangles are split until each covers at most
`MAX_TRIANGLE_COLUMNS` columns, so the rasterisation is one batched test on the GPU.
Open meshes (holes at the neck or the hands, a floor card) would fill or empty whole column segments that way, so
they become a shell instead: the surface, sampled finer than a voxel, marks its voxels and is thickened by one voxel
each side. `is_closed` tells them apart (vertices welded by position first: exporters duplicate them along seams).

Velocity: with the same vertex count in every frame (a deforming or moving mesh), vertices move between frames and
their velocity is splatted to the voxels they fall in, then spread through the solid, so moving limbs push the fog.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

from aeatmos.config import MeshObstacleConfig

MAX_TRIANGLE_COLUMNS = 6
SHELL_SAMPLE = 0.6
SHELL_MAX_TRIANGLES = 6_000_000
VELOCITY_FILL_ITERATIONS = 6
COLUMN_JITTER = (0.000137, 0.000291)
_HASHES = re.compile(r"#+")
_PRINTF = re.compile(r"%0?(\d*)d")


def read_obj(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (V, 3) float32 and triangles (T, 3) int64 of an OBJ (polygons are fan-triangulated)."""
    vertices: list[list[float]] = []
    triangles: list[list[int]] = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(value) for value in line.split()[1:4]])
        elif line.startswith("f "):
            corners = []
            for token in line.split()[1:]:
                index = int(token.split("/")[0])
                corners.append(index - 1 if index > 0 else len(vertices) + index)
            triangles.extend([corners[0], corners[k], corners[k + 1]] for k in range(1, len(corners) - 1))
    return np.asarray(vertices, dtype=np.float32).reshape(-1, 3), np.asarray(triangles, dtype=np.int64).reshape(-1, 3)


def frame_path(pattern: str, frame: int) -> str:
    """`name.####.obj` or `name.%04d.obj` at `frame`; a path without a frame token is a single static file."""
    if _HASHES.search(pattern):
        return _HASHES.sub(lambda match: f"{frame:0{len(match.group(0))}d}", pattern, count=1)
    if _PRINTF.search(pattern):
        return pattern % frame
    return pattern


def available_frames(pattern: str) -> list[int]:
    if not (_HASHES.search(pattern) or _PRINTF.search(pattern)):
        return []
    head, tail = re.split(r"#+|%0?\d*d", Path(pattern).name, maxsplit=1)
    regex = re.compile("^" + re.escape(head) + r"(-?\d+)" + re.escape(tail) + "$")
    folder = Path(pattern).parent
    return sorted(int(match.group(1)) for child in folder.glob("*") if (match := regex.match(child.name)))


def subdivide(vertices: torch.Tensor, triangles: torch.Tensor, max_size: float) -> torch.Tensor:
    """Triangle corners (T, 3, C), split 4-ways until every triangle's XZ extent is at most `max_size`. Channels 0-2
    are the position; further channels (e.g. velocity) are interpolated along."""
    corners = vertices[triangles]
    for _ in range(16):
        extent = corners[:, :, [0, 2]].amax(dim=1) - corners[:, :, [0, 2]].amin(dim=1)
        large = extent.amax(dim=1) > max_size
        if not bool(large.any()):
            break
        big = corners[large]
        a, b, c = big[:, 0], big[:, 1], big[:, 2]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        split = torch.stack([torch.stack([a, ab, ca], 1), torch.stack([ab, b, bc], 1),
                             torch.stack([ca, bc, c], 1), torch.stack([ab, bc, ca], 1)], 1).reshape(-1, 3, big.shape[-1])
        corners = torch.cat([corners[~large], split])
    return corners


def voxelise(corners: torch.Tensor, origin: tuple[float, float], voxel: float,
             shape: tuple[int, int, int]) -> torch.Tensor:
    """Solid mask (Y, Z, X) of the closed surface given as triangle corners (T, 3, 3) in metres (sim frame)."""
    size_y, size_z, size_x = shape
    device = corners.device
    if corners.shape[0] == 0:
        return torch.zeros(shape, dtype=torch.bool, device=device)
    column_x = (corners[:, :, 0] - origin[0]) / voxel - 0.5 - COLUMN_JITTER[0]
    column_z = (corners[:, :, 2] - origin[1]) / voxel - 0.5 - COLUMN_JITTER[1]
    start_x = torch.ceil(column_x.amin(dim=1)).long()
    start_z = torch.ceil(column_z.amin(dim=1)).long()
    window = MAX_TRIANGLE_COLUMNS + 2
    offsets = torch.arange(window, device=device)
    candidate_x = (start_x[:, None, None] + offsets[None, None, :]).expand(-1, window, window)
    candidate_z = (start_z[:, None, None] + offsets[None, :, None]).expand(-1, window, window)
    px, pz = candidate_x.float(), candidate_z.float()
    x0, x1, x2 = (column_x[:, k, None, None] for k in range(3))
    z0, z1, z2 = (column_z[:, k, None, None] for k in range(3))
    w0 = (x1 - px) * (z2 - pz) - (x2 - px) * (z1 - pz)
    w1 = (x2 - px) * (z0 - pz) - (x0 - px) * (z2 - pz)
    w2 = (x0 - px) * (z1 - pz) - (x1 - px) * (z0 - pz)
    area = w0 + w1 + w2
    positive = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    negative = (w0 <= 0) & (w1 <= 0) & (w2 <= 0)
    hit = (positive | negative) & (area.abs() > 1e-12)
    hit &= (candidate_x >= 0) & (candidate_x < size_x) & (candidate_z >= 0) & (candidate_z < size_z)
    safe_area = torch.where(area.abs() > 1e-12, area, torch.ones_like(area))
    height = (w0 * corners[:, 0, 1, None, None] + w1 * corners[:, 1, 1, None, None]
              + w2 * corners[:, 2, 1, None, None]) / safe_area
    level = (torch.floor(height[hit] / voxel - 0.5) + 1).clamp(0, size_y).long()
    crossings = torch.zeros((size_y + 1) * size_z * size_x, device=device, dtype=torch.int32)
    flat = (level * size_z + candidate_z[hit]) * size_x + candidate_x[hit]
    crossings.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    below = crossings.view(size_y + 1, size_z, size_x)[:size_y].cumsum(dim=0)
    return below % 2 == 1


def is_closed(vertices: np.ndarray, triangles: np.ndarray, tolerance: float = 1e-5) -> bool:
    """True when every edge (vertices welded by position) is shared by an even number of triangles."""
    if len(triangles) == 0:
        return False
    extent = float(np.ptp(vertices, axis=0).max()) or 1.0
    keys = np.round(vertices / (tolerance * extent)).astype(np.int64)
    _, welded = np.unique(keys, axis=0, return_inverse=True)
    corners = welded.reshape(-1)[triangles]
    edges = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool((counts % 2 == 0).all())


def shell(corners: torch.Tensor, origin: tuple[float, float], voxel: float, shape: tuple[int, int, int]) -> torch.Tensor:
    """Voxels touched by the surface (triangles split finer than SHELL_SAMPLE voxels in 3D, then corners, edge midpoints
    and centroids marked), dilated by one voxel: a closed band 2-3 voxels thick that fog cannot leak through."""
    size_y, size_z, size_x = shape
    for _ in range(20):
        edges = torch.stack([(corners[:, 1] - corners[:, 0]).norm(dim=1), (corners[:, 2] - corners[:, 1]).norm(dim=1),
                             (corners[:, 0] - corners[:, 2]).norm(dim=1)], dim=1)
        large = edges.amax(dim=1) > SHELL_SAMPLE * voxel
        if not bool(large.any()) or corners.shape[0] * 4 > SHELL_MAX_TRIANGLES:
            break
        big = corners[large]
        a, b, c = big[:, 0], big[:, 1], big[:, 2]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        split = torch.stack([torch.stack([a, ab, ca], 1), torch.stack([ab, b, bc], 1),
                             torch.stack([ca, bc, c], 1), torch.stack([ab, bc, ca], 1)], 1).reshape(-1, 3, 3)
        corners = torch.cat([corners[~large], split])
    points = torch.cat([corners.reshape(-1, 3), corners.mean(dim=1), 0.5 * (corners + corners.roll(1, dims=1)).reshape(-1, 3)])
    index_x = torch.floor((points[:, 0] - origin[0]) / voxel).long()
    index_y = torch.floor(points[:, 1] / voxel).long()
    index_z = torch.floor((points[:, 2] - origin[1]) / voxel).long()
    valid = ((index_x >= 0) & (index_x < size_x) & (index_y >= 0) & (index_y < size_y)
             & (index_z >= 0) & (index_z < size_z))
    marked = torch.zeros(size_y * size_z * size_x, device=corners.device)
    marked[((index_y * size_z + index_z) * size_x + index_x)[valid]] = 1.0
    marked = marked.view(1, 1, size_y, size_z, size_x)
    return functional.max_pool3d(marked, 3, stride=1, padding=1)[0, 0] > 0.5


def splat_velocity(points: torch.Tensor, velocities: torch.Tensor, solid: torch.Tensor, origin: tuple[float, float],
                   voxel: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-voxel velocity inside `solid`: point velocities averaged per voxel, then spread to the solid voxels
    no point fell in (a few rounds of neighbour averaging)."""
    size_y, size_z, size_x = solid.shape
    index_x = torch.floor((points[:, 0] - origin[0]) / voxel).long()
    index_y = torch.floor(points[:, 1] / voxel).long()
    index_z = torch.floor((points[:, 2] - origin[1]) / voxel).long()
    valid = ((index_x >= 0) & (index_x < size_x) & (index_y >= 0) & (index_y < size_y)
             & (index_z >= 0) & (index_z < size_z))
    flat = ((index_y * size_z + index_z) * size_x + index_x)[valid]
    total = torch.zeros(4, size_y * size_z * size_x, device=solid.device)
    total[:3].index_add_(1, flat, velocities[valid].T)
    total[3].index_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
    total = total.view(4, size_y, size_z, size_x)
    for _ in range(VELOCITY_FILL_ITERATIONS):
        spread = functional.avg_pool3d(total[None], 3, stride=1, padding=1)[0]
        empty = (total[3] == 0) & solid
        total = torch.where(empty[None], spread, total)
    count = total[3].clamp(min=1e-9)
    zero = torch.zeros_like(count)
    return tuple(torch.where(solid & (total[3] > 0), total[k] / count, zero) for k in range(3))


class MeshObstacle:
    """One OBJ (static) or OBJ sequence (animated) in the sim frame, voxelised on demand and cached per time sample."""

    def __init__(self, config: MeshObstacleConfig, device: torch.device, base_dir: Path | None = None) -> None:
        pattern = config.path
        if not Path(pattern).is_absolute() and base_dir is not None:
            pattern = str(Path(base_dir) / pattern)
        self.config = config
        self.pattern = pattern
        self.device = device
        self.frames = available_frames(pattern)
        if not self.frames and not Path(pattern).is_file():
            raise FileNotFoundError(f"mesh obstacle: no OBJ found for {pattern}")
        matrix = np.asarray(config.transform, dtype=np.float32).reshape(4, 4)
        self._matrix = torch.from_numpy(matrix).to(device)
        self._loaded: dict[int, torch.Tensor] = {}
        self._triangles: torch.Tensor | None = None
        self.closed: bool | None = None
        self._samples: dict[float, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}

    @property
    def solid_fill(self) -> bool:
        """Fill the inside (closed meshes, or fill "solid") or only a shell (open meshes, or fill "shell")."""
        if self.config.fill != "auto":
            return self.config.fill == "solid"
        return bool(self.closed)

    @property
    def static(self) -> bool:
        return self.config.static or len(self.frames) <= 1

    def _file_frame(self, frame: float) -> float:
        file_frame = frame + self.config.frame_offset
        if self.frames:
            file_frame = min(max(file_frame, self.frames[0]), self.frames[-1])
        return file_frame

    def _vertices(self, file_frame: int) -> torch.Tensor:
        if self.frames:
            file_frame = min(self.frames, key=lambda available: abs(available - file_frame))
        if file_frame not in self._loaded:
            path = frame_path(self.pattern, file_frame) if self.frames else self.pattern
            vertices, triangles = read_obj(path)
            points = torch.from_numpy(vertices).to(self.device) * self.config.scale
            homogeneous = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
            self._loaded[file_frame] = (homogeneous @ self._matrix.T)[:, :3]
            if self._triangles is None:
                self._triangles = torch.from_numpy(triangles).to(self.device)
                self.closed = is_closed(vertices, triangles)
            if len(self._loaded) > 4:
                self._loaded.pop(next(iter(self._loaded)))
        return self._loaded[file_frame]

    def _pose(self, frame: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Vertices at a continuous frame (linear between files) and their velocity in frames^-1."""
        file_frame = self._file_frame(frame)
        if self.static:
            vertices = self._vertices(int(round(file_frame)) if self.frames else 0)
            return vertices, torch.zeros_like(vertices)
        low = math.floor(file_frame)
        high = low + 1
        before, after = self._vertices(low), self._vertices(high)
        if before.shape != after.shape:
            nearest = before if file_frame - low < 0.5 else after
            return nearest, torch.zeros_like(nearest)
        blend = file_frame - low
        return before + (after - before) * blend, after - before

    def solid_and_velocity(self, frame: float, fps: float, origin: tuple[float, float], voxel: float,
                           shape: tuple[int, int, int]) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        key = 0.0 if self.static else round(frame * self.config.samples_per_frame) / self.config.samples_per_frame
        if key not in self._samples:
            vertices, motion = self._pose(key)
            corners = subdivide(torch.cat([vertices, motion], dim=1), self._triangles, MAX_TRIANGLE_COLUMNS * voxel)
            if self.solid_fill:
                solid = voxelise(corners[:, :, :3], origin, voxel, shape)
            else:
                solid = shell(corners[:, :, :3], origin, voxel, shape)
            if self.static:
                zero = torch.zeros(shape, device=self.device)
                velocity = (zero, zero, zero)
            else:
                samples = torch.cat([torch.cat([vertices, motion], dim=1), corners.mean(dim=1)])
                velocity = splat_velocity(samples[:, :3], samples[:, 3:] * fps, solid, origin, voxel)
            self._samples = {k: v for k, v in self._samples.items() if abs(k - key) < 2.0}
            self._samples[key] = (solid, velocity)
        return self._samples[key]

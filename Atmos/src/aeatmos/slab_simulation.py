from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from aeatmos import __version__
from aeatmos.advect import AdvectedCoordinates, phase_zero_weight
from aeatmos.config import SimConfig
from aeatmos.device import select_device
from aeatmos.grid import StaggeredGrid
from aeatmos.io_exr import write_cache_frame
from aeatmos.meshes import MeshObstacle
from aeatmos.obstacles import is_moving, solid_and_velocity, world_matrix
from aeatmos.slab3d import SlabEmitter, SlabSolver, sample_trilinear
from aeatmos.terrain import build_terrain, initial_fog_thickness
from aeatmos.upres import DensityUpres
from aeatmos.vdb import slab_grids, write_vdb_grids

SKIP_BLOCK = 8
OCCUPANCY_THRESHOLD = 1e-3

FRAME_PATTERN = "aeatmos.{frame:04d}.exr"
VDB_PATTERN = "aeatmos.{frame:04d}.vdb"
SLAB_PATTERN = "aeatmos_slab.{frame:04d}.exr"
FINE_PATTERN = "aeatmos_fine.{frame:04d}.exr"
ATLAS_COLUMNS = 8


class _ColumnVelocity:
    def __init__(self, velocity_x: torch.Tensor, velocity_z: torch.Tensor) -> None:
        self._velocity = (velocity_x, velocity_z)

    def centre_velocity(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._velocity


def volume_noise(world_x: torch.Tensor, world_y: torch.Tensor, world_z: torch.Tensor, scale: float, seed: int) -> torch.Tensor:
    """Smooth 3D fBm in [0, 1] with features about `scale` metres across (tileable Perlin, deterministic per seed)."""
    from aeatmos.noise_atlas import _tileable_perlin
    generator = torch.Generator().manual_seed(seed + 101)
    size, period = 48, 4
    volume = _tileable_perlin(size, period, generator) + 0.5 * _tileable_perlin(size, 2 * period, generator)
    low, high = torch.quantile(volume.flatten(), torch.tensor([0.05, 0.95])).tolist()
    volume = ((volume - low) / max(high - low, 1e-9)).clamp(0.0, 1.0)
    padded = torch.cat([volume, volume[:1]], dim=0)
    padded = torch.cat([padded, padded[:, :1]], dim=1)
    padded = torch.cat([padded, padded[:, :, :1]], dim=2).to(world_x.device)
    cells = size / (period * scale)
    return sample_trilinear(padded, (world_y * cells) % size, (world_z * cells) % size, (world_x * cells) % size,
                            bounds=False)[0]


def slab_atlas(volume: torch.Tensor, columns: int = ATLAS_COLUMNS) -> torch.Tensor:
    """(Y, Z, X) volume -> 2D atlas [Z tiles rows, X tiles columns], tile index = y slice, row 0 = image bottom."""
    size_y, size_z, size_x = volume.shape
    rows = math.ceil(size_y / columns)
    atlas = torch.zeros(rows * size_z, columns * size_x, device=volume.device)
    for slice_index in range(size_y):
        row, column = divmod(slice_index, columns)
        atlas[row * size_z:(row + 1) * size_z, column * size_x:(column + 1) * size_x] = volume[slice_index]
    return atlas


class SlabSimulation:
    def __init__(self, config: SimConfig, device: torch.device | None = None, base_dir: Path | None = None) -> None:
        if config.slab is None:
            raise ValueError("config has no slab section")
        self.config = config
        self.device = device or select_device(config.device)
        terrain_grid = StaggeredGrid.from_domain(config.domain, self.device)
        terrain = build_terrain(terrain_grid, config.terrain, base_dir)
        self.solver = SlabSolver(config.domain, config.slab, config.boundaries, terrain, config.domain.cell_size, self.device)
        self.state = self.solver.new_state()
        self._fill_initial_fog()
        self.emitters = [SlabEmitter(emitter, self.solver, config.output.seed + index)
                         for index, emitter in enumerate(config.emitters)]
        column_domain = type(config.domain)(
            origin_x=config.domain.origin_x, origin_z=config.domain.origin_z,
            size_x=self.solver.size_x * self.solver.voxel, size_z=self.solver.size_z * self.solver.voxel,
            resolution_x=self.solver.size_x,
        )
        self.column_grid = StaggeredGrid.from_domain(column_domain, self.device)
        self.advect_period_seconds = config.output.advect_period / config.output.fps
        self.coordinates = AdvectedCoordinates(self.column_grid, self.advect_period_seconds)
        self.frames_done = 0
        self.substeps_done = 0
        self.emitted_volume = 0.0
        self.world = self.solver.world_centre_positions()
        self.fans = [self._fan_field(fan) for fan in config.fans]
        slab = config.slab
        self.upres = (DensityUpres(self.solver, slab.upres, slab.upres_height, slab.upres_turbulence, slab.upres_scale,
                                   seed=config.output.seed) if slab.upres > 1 else None)
        self._static_obstacles = None
        self.meshes = [MeshObstacle(mesh, self.device, base_dir) for mesh in config.meshes]

    def _fill_initial_fog(self) -> None:
        """Fog already pooled on the floor (a level layer up to the region thickness, around the solids). A region's
        `density` and `density_noise` turn it into a thinner, uneven haze (smooth 3D noise about `noise_scale` across)."""
        regions = self.config.initial_fog
        if not regions:
            return
        world_x, world_y, world_z = self.solver.world_centre_positions()
        thickness, coldness = initial_fog_thickness(world_x[0], world_z[0], regions, self.config.output.seed)
        level = torch.zeros_like(thickness)
        variation = torch.zeros_like(thickness)
        for region in regions:
            inside = ((world_x[0] >= region.x_range[0]) & (world_x[0] <= region.x_range[1])
                      & (world_z[0] >= region.z_range[0]) & (world_z[0] <= region.z_range[1]))
            level = torch.where(inside, torch.full_like(level, region.density), level)
            variation = torch.where(inside, torch.full_like(variation, region.density_noise), variation)
        layer = ((thickness[None] - world_y) / self.solver.voxel + 0.5).clamp(0.0, 1.0) * self.solver.fluid
        if bool((variation > 0).any()):
            scale = min(region.noise_scale for region in regions if region.density_noise > 0)
            layer = layer * (1.0 - variation[None] * volume_noise(world_x, world_y, world_z, scale, self.config.output.seed))
        layer = layer * level[None]
        self.state.density = torch.maximum(self.state.density, layer)
        if self.state.coldness is not None:
            self.state.coldness = torch.maximum(self.state.coldness, layer * coldness[None])

    @property
    def frame_duration(self) -> float:
        return 1.0 / self.config.output.fps

    def _column_velocity(self) -> tuple[torch.Tensor, torch.Tensor]:
        velocity_x, _, velocity_z = self.solver._centre_velocity(self.state)
        weights = self.state.density
        total = weights.sum(dim=0).clamp(min=1e-6)
        return (velocity_x * weights).sum(dim=0) / total, (velocity_z * weights).sum(dim=0) / total

    def _apply_obstacles(self, frame: float) -> None:
        """Voxelise every obstacle at this continuous frame; per-voxel velocities (rigid v + w x r for the analytic
        shapes, splatted vertex motion for meshes)."""
        obstacles = self.config.obstacles
        if not obstacles and not self.meshes:
            return
        moving = any(is_moving(obstacle) for obstacle in obstacles) or any(not mesh.static for mesh in self.meshes)
        if not moving and self._static_obstacles is not None:
            return
        world_x, world_y, world_z = self.world
        mask = torch.zeros_like(self.solver.static_solid)
        velocity = [torch.zeros_like(world_x) for _ in range(3)]
        fps = self.config.output.fps
        for obstacle in obstacles:
            solid, solid_velocity = solid_and_velocity(obstacle, frame, fps, world_x, world_y, world_z)
            mask |= solid
            velocity = [torch.where(solid, component, current) for component, current in zip(solid_velocity, velocity)]
        origin = (self.config.domain.origin_x, self.config.domain.origin_z)
        for mesh in self.meshes:
            solid, solid_velocity = mesh.solid_and_velocity(frame, fps, origin, self.solver.voxel, self.solver.shape)
            mask |= solid
            velocity = [torch.where(solid, component, current) for component, current in zip(solid_velocity, velocity)]
        self.solver.set_obstacles(mask, tuple(velocity))
        self._static_obstacles = mask

    def _fan_field(self, fan) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per face grid (x, y, z): blending weight and target velocity component of the jet."""
        direction = torch.tensor(fan.direction, dtype=torch.float32)
        direction = (direction / direction.norm()).tolist()
        voxel, domain = self.solver.voxel, self.config.domain
        fields = []
        for component, positions in ((0, self.solver.face_x_positions), (1, self.solver.face_y_positions),
                                     (2, self.solver.face_z_positions)):
            position_y, position_z, position_x = positions
            relative = (domain.origin_x + position_x * voxel - fan.position[0], position_y * voxel - fan.position[1],
                        domain.origin_z + position_z * voxel - fan.position[2])
            along = sum(r * d for r, d in zip(relative, direction))
            across = torch.sqrt(sum((r - along * d) ** 2 for r, d in zip(relative, direction)))
            width = fan.radius + fan.spread * along.clamp(min=0.0)
            weight = ((width - across) / (0.3 * width)).clamp(0.0, 1.0) * ((along >= 0.0) & (along <= fan.length))
            weight = weight * (1.0 - along / fan.length).clamp(0.0, 1.0).sqrt()
            target = fan.speed * fan.radius / width * direction[component]
            fields.append((weight, target))
        return fields

    def _apply_fans(self, time_step: float, frame: float) -> None:
        for fan, fields in zip(self.config.fans, self.fans):
            if (fan.start_frame is not None and frame < fan.start_frame) or (fan.end_frame is not None and frame > fan.end_frame):
                continue
            for name, (weight, target) in zip(("velocity_x", "velocity_y", "velocity_z"), fields):
                velocity = getattr(self.state, name)
                response = 1.0 - torch.exp(-8.0 * time_step * weight)
                setattr(self.state, name, velocity + (target - velocity) * response)

    def advance_frame(self) -> int:
        end_time = self.state.time + self.frame_duration
        start_frame = self.config.output.start_frame
        while self.state.time < end_time - 1e-9:
            time_step = self.solver.stable_time_step(self.state, min(end_time - self.state.time, self.frame_duration / 2))
            frame = start_frame - 1 + (self.state.time + 0.5 * time_step) / self.frame_duration
            self._apply_obstacles(frame)
            self._apply_fans(time_step, frame)
            for emitter in self.emitters:
                self.emitted_volume += emitter.apply(self.state, time_step, frame)
            time_before = self.state.time
            self.solver.step(self.state, time_step)
            self.coordinates.advance(_ColumnVelocity(*self._column_velocity()), time_before, time_step)
            self.substeps_done += 1
        if self.upres is not None:
            self.upres.step(self.state, self.frame_duration)
        self.frames_done += 1
        return start_frame + self.frames_done - 1

    def column_layers(self) -> dict[str, torch.Tensor]:
        voxel = self.solver.voxel
        equivalent_depth = self.state.density.sum(dim=0) * voxel
        velocity_x, velocity_z = self._column_velocity()
        terrain = self.solver.column_terrain
        if self.config.obstacles or self.meshes:
            obstacle_top = (self.solver.obstacle * (self.world[1] + 0.5 * voxel)).amax(dim=0)
            terrain = torch.maximum(terrain, obstacle_top)
        blend = torch.full_like(terrain, phase_zero_weight(self.state.time, self.advect_period_seconds))
        zeros = torch.zeros_like(terrain)
        column_top, block_top = self.occupancy(terrain)
        return {
            "state": torch.stack([equivalent_depth, velocity_x, velocity_z, torch.ones_like(terrain)]),
            "advect": self.coordinates.layer(),
            "scene": torch.stack([terrain, zeros, zeros, blend]),
            "curtain": torch.stack([column_top, block_top, zeros, zeros]),
        }

    def occupancy(self, terrain: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For empty-space skipping in the render: per column, the top of the fog (or of the solids, whichever is
        higher) in metres; and the same maximum over SKIP_BLOCK x SKIP_BLOCK columns, written to every column of
        the block. Above it a ray can jump to the block's edge."""
        voxel = self.solver.voxel
        occupied = self.state.density > OCCUPANCY_THRESHOLD
        tops = torch.where(occupied, self.world[1] + 0.5 * voxel, torch.zeros_like(self.world[1])).amax(dim=0)
        column_top = torch.maximum(tops, terrain)
        size_z, size_x = column_top.shape
        pad_z, pad_x = -size_z % SKIP_BLOCK, -size_x % SKIP_BLOCK
        padded = torch.nn.functional.pad(column_top[None, None], (0, pad_x, 0, pad_z), mode="replicate")
        blocks = torch.nn.functional.max_pool2d(padded, SKIP_BLOCK)
        block_top = blocks.repeat_interleave(SKIP_BLOCK, 2).repeat_interleave(SKIP_BLOCK, 3)[0, 0, :size_z, :size_x]
        return column_top, block_top

    def slab_layer(self) -> torch.Tensor:
        velocity_x, velocity_y, velocity_z = self.solver._centre_velocity(self.state)
        speed = torch.sqrt(velocity_x ** 2 + velocity_y ** 2 + velocity_z ** 2)
        zeros = torch.zeros_like(self.state.density)
        coldness = self.state.coldness if self.state.coldness is not None else zeros
        return torch.stack([slab_atlas(self.state.density), slab_atlas(speed), slab_atlas(coldness), slab_atlas(zeros)])

    def metadata(self, frame: int) -> dict[str, float | int | str]:
        domain = self.config.domain
        return {
            "origin_x": domain.origin_x, "origin_z": domain.origin_z,
            "size_x": self.solver.size_x * self.solver.voxel, "size_z": self.solver.size_z * self.solver.voxel,
            "dx": self.solver.voxel, "fps": self.config.output.fps, "frame": frame,
            "advect_period": self.config.output.advect_period, "version": __version__, "name": self.config.name,
            "skip_block": SKIP_BLOCK,
            "slab_voxel": self.solver.voxel, "slab_size_y": self.solver.size_y, "slab_size_z": self.solver.size_z,
            "slab_size_x": self.solver.size_x, "slab_columns": ATLAS_COLUMNS,
            **({"fine_voxel": self.upres.voxel, "fine_size_y": self.upres.shape[0], "fine_size_z": self.upres.shape[1],
                "fine_size_x": self.upres.shape[2], "fine_columns": ATLAS_COLUMNS} if self.upres is not None else {}),
        }

    def fine_density(self) -> tuple[torch.Tensor, float]:
        """Density at the upres resolution over the whole slab height (the coarse field, upsampled, above the
        upres band), or the coarse density without upres."""
        if self.upres is None or self.upres.density is None:
            return self.state.density, self.solver.voxel
        factor = self.upres.factor
        upper = self.state.density[self.upres.coarse_slices:]
        if upper.shape[0] == 0:
            return self.upres.density, self.upres.voxel
        upsampled = upper.repeat_interleave(factor, 0).repeat_interleave(factor, 1).repeat_interleave(factor, 2)
        return torch.cat([self.upres.density, upsampled]), self.upres.voxel

    def write_vdb(self, path: Path) -> Path:
        """OpenVDB frame: density (upres resolution), temperature and vel (coarse), placed in the scene by
        output.vdb_transform (sim metres to scene units; identity keeps the sim frame), vel in scene units per second."""
        density, fine_voxel = self.fine_density()
        voxel = self.solver.voxel
        domain = self.config.domain
        velocity = [component.cpu().numpy() for component in self.solver._centre_velocity(self.state)]
        sim_to_world = np.asarray(self.config.output.vdb_transform, dtype=np.float64).reshape(4, 4)
        linear = sim_to_world[:3, :3]
        velocity = tuple(sum(linear[row, k] * velocity[k] for k in range(3)).astype(np.float32) for row in range(3))
        temperature = self.state.coldness if self.state.coldness is not None else self.state.density
        coarse = slab_grids(self.state.density.cpu().numpy(), temperature.cpu().numpy(), velocity)
        fine = slab_grids(density.cpu().numpy())[0]
        return write_vdb_grids(path, [(fine, fine_voxel), (coarse[1], voxel), (coarse[2], voxel)],
                               (domain.origin_x, 0.0, domain.origin_z), self.config.output.vdb_transform)

    def _write_obstacle_motion(self, output_dir: Path, total_frames: int) -> None:
        """Per-frame world matrices (row-major 4x4) of every obstacle: the render builds its geometry from these."""
        if not self.config.obstacles:
            return
        start = self.config.output.start_frame
        motion = {"fps": self.config.output.fps, "obstacles": [
            {"kind": obstacle.kind, "size": list(obstacle.size), "height": obstacle.height, "pivot": list(obstacle.pivot),
             "matrices": {str(frame): [value for row in world_matrix(obstacle, frame) for value in row]
                          for frame in range(start, start + total_frames)}}
            for obstacle in self.config.obstacles]}
        (output_dir / "obstacles.json").write_text(json.dumps(motion) + "\n")

    def run(self, output_dir: Path, frames: int | None = None,
            on_frame: Callable[[int, int, "SlabSimulation"], None] | None = None) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.config.save(output_dir / "sim.json")
        total_frames = frames or self.config.output.frames
        precision = self.config.output.precision
        written = []
        started = time.perf_counter()
        for _ in range(total_frames):
            frame = self.advance_frame()
            metadata = self.metadata(frame)
            write_cache_frame(output_dir / FRAME_PATTERN.format(frame=frame), self.column_layers(), metadata, precision)
            write_cache_frame(output_dir / SLAB_PATTERN.format(frame=frame), {"slab": self.slab_layer()}, metadata, precision)
            if self.upres is not None and self.upres.density is not None:
                write_cache_frame(output_dir / FINE_PATTERN.format(frame=frame), {"fine": slab_atlas(self.upres.density)[None]},
                                  metadata, precision)
            if self.config.output.vdb:
                self.write_vdb(output_dir / VDB_PATTERN.format(frame=frame))
            written.append(output_dir / FRAME_PATTERN.format(frame=frame))
            if on_frame is not None:
                on_frame(frame, total_frames, self)
        self._write_obstacle_motion(output_dir, total_frames)
        summary = {
            "mode": "slab", "frames": total_frames, "substeps": self.substeps_done,
            "seconds": round(time.perf_counter() - started, 3), "device": str(self.device),
            "grid": list(self.solver.shape), "final_volume_m3": float(self.state.density.sum()) * self.solver.voxel ** 3,
            "emitted_volume_m3": self.emitted_volume, "health": asdict(self.solver.health),
        }
        (output_dir / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
        return written

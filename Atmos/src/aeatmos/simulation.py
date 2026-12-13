from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import torch

from aeatmos import __version__
from aeatmos.advect import AdvectedCoordinates, detail_energy, phase_zero_weight
from aeatmos.config import SimConfig
from aeatmos.curtain import curtain_layer, front_strength
from aeatmos.device import select_device
from aeatmos.emitters import build_emitters
from aeatmos.grid import StaggeredGrid
from aeatmos.io_exr import write_cache_frame
from aeatmos.swe import FogState, GravityCurrentSolver
from aeatmos.terrain import build_initial_fog, build_terrain

FRAME_PATTERN = "aeatmos.{frame:04d}.exr"


class Simulation:
    def __init__(self, config: SimConfig, device: torch.device | None = None, base_dir: Path | None = None) -> None:
        if config.obstacles:
            raise NotImplementedError("Moving obstacles are not implemented yet (PLAN F4.1)")
        self.config = config
        self.device = device or select_device(config.device)
        self.grid = StaggeredGrid.from_domain(config.domain, self.device)
        self.solver = GravityCurrentSolver(self.grid, config.physics, config.boundaries, config.output.seed)
        terrain = build_terrain(self.grid, config.terrain, base_dir)
        depth, coldness = build_initial_fog(self.grid, config.initial_fog, config.output.seed)
        self.state: FogState = self.solver.new_state(terrain, depth, coldness)
        self.emitters = build_emitters(config.emitters, self.grid, base_dir)
        self.advect_period_seconds = config.output.advect_period / config.output.fps
        self.coordinates = AdvectedCoordinates(self.grid, self.advect_period_seconds)
        self.frames_done = 0
        self.substeps_done = 0
        self.emitted_volume = 0.0

    @property
    def frame_duration(self) -> float:
        return 1.0 / self.config.output.fps

    @property
    def current_frame(self) -> float:
        """Continuous frame number of the current state: start_frame - 1 at t = 0, N once frame N is complete."""
        return self.config.output.start_frame - 1 + self.state.time / self.frame_duration

    def advance(self, duration: float) -> None:
        end_time = self.state.time + duration
        while self.state.time < end_time - 1e-9:
            time_step = self.solver.stable_time_step(self.state, end_time - self.state.time)
            frame = self.current_frame + 0.5 * time_step / self.frame_duration
            for emitter in self.emitters:
                self.emitted_volume += emitter.apply(self.state, time_step, frame)
            time_before = self.state.time
            self.solver.step(self.state, time_step)
            self.coordinates.advance(self.state, time_before, time_step)
            self.substeps_done += 1

    def advance_frame(self) -> int:
        self.advance(self.frame_duration)
        self.frames_done += 1
        return self.config.output.start_frame + self.frames_done - 1

    def frame_layers(self) -> dict[str, torch.Tensor]:
        velocity_x, velocity_z = self.state.centre_velocity()
        state_layer = torch.stack([self.state.depth, velocity_x, velocity_z, self.state.coldness])
        blend = torch.full_like(self.state.terrain, phase_zero_weight(self.state.time, self.advect_period_seconds))
        scene_layer = torch.stack([
            self.state.terrain,
            front_strength(self.state, self.grid.cell_size),
            detail_energy(self.state, self.grid.cell_size),
            blend,
        ])
        return {
            "state": state_layer,
            "advect": self.coordinates.layer(),
            "scene": scene_layer,
            "curtain": curtain_layer(self.state, self.grid.cell_size),
        }

    def frame_metadata(self, frame: int) -> dict[str, float | int | str]:
        domain = self.config.domain
        return {
            "origin_x": domain.origin_x,
            "origin_z": domain.origin_z,
            "size_x": domain.size_x,
            "size_z": domain.size_z,
            "dx": domain.cell_size,
            "fps": self.config.output.fps,
            "frame": frame,
            "advect_period": self.config.output.advect_period,
            "version": __version__,
            "name": self.config.name,
        }

    def run(
        self,
        output_dir: Path,
        frames: int | None = None,
        on_frame: Callable[[int, int, "Simulation"], None] | None = None,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.config.save(output_dir / "sim.json")
        total_frames = frames or self.config.output.frames
        written = []
        started = time.perf_counter()
        for _ in range(total_frames):
            frame = self.advance_frame()
            path = output_dir / FRAME_PATTERN.format(frame=frame)
            write_cache_frame(path, self.frame_layers(), self.frame_metadata(frame), self.config.output.precision)
            written.append(path)
            if on_frame is not None:
                on_frame(frame, total_frames, self)
        summary = {
            "frames": total_frames,
            "substeps": self.substeps_done,
            "seconds": round(time.perf_counter() - started, 3),
            "device": str(self.device),
            "final_volume_m3": self.state.volume(self.grid.cell_size),
            "emitted_volume_m3": self.emitted_volume,
        }
        (output_dir / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
        return written

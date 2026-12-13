from __future__ import annotations

from pathlib import Path

import torch

from aeatmos.config import EmitterConfig
from aeatmos.grid import StaggeredGrid
from aeatmos.swe import FogState
from aeatmos.terrain import read_first_channel, resample_nearest

VELOCITY_RESPONSE_PER_SECOND = 10.0


def _interpolate_keyframes(emitter: EmitterConfig, frame: float) -> tuple[tuple[float, float], float]:
    keyframes = emitter.keyframes
    if not keyframes:
        return emitter.position, emitter.flow_rate
    if frame <= keyframes[0].frame:
        return keyframes[0].position, keyframes[0].flow_rate
    if frame >= keyframes[-1].frame:
        return keyframes[-1].position, keyframes[-1].flow_rate
    for previous, following in zip(keyframes, keyframes[1:]):
        if previous.frame <= frame <= following.frame:
            blend = (frame - previous.frame) / max(following.frame - previous.frame, 1e-9)
            position = tuple(a + (b - a) * blend for a, b in zip(previous.position, following.position))
            return position, previous.flow_rate + (following.flow_rate - previous.flow_rate) * blend
    return keyframes[-1].position, keyframes[-1].flow_rate


def _segment_distance(world_x: torch.Tensor, world_z: torch.Tensor,
                      start: tuple[float, float], end: tuple[float, float]) -> torch.Tensor:
    segment_x, segment_z = end[0] - start[0], end[1] - start[1]
    length_squared = max(segment_x * segment_x + segment_z * segment_z, 1e-12)
    along = (((world_x - start[0]) * segment_x + (world_z - start[1]) * segment_z) / length_squared).clamp(0.0, 1.0)
    return torch.hypot(world_x - (start[0] + along * segment_x), world_z - (start[1] + along * segment_z))


def radial_profile(distance: torch.Tensor, radius: float, profile: str, cell_size: float) -> torch.Tensor:
    """Emitter footprint: "parabolic" peaks at the centre like a jet; "flat" emits evenly, like a liquid surface."""
    if profile == "flat":
        return ((radius - distance) / cell_size + 0.5).clamp(0.0, 1.0)
    return (1.0 - (distance / radius) ** 2).clamp(min=0.0)


def _centre_to_faces(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    padded_x = torch.nn.functional.pad(weights, (1, 1))
    padded_z = torch.nn.functional.pad(weights, (0, 0, 1, 1))
    return 0.5 * (padded_x[:, :-1] + padded_x[:, 1:]), 0.5 * (padded_z[:-1, :] + padded_z[1:, :])


class EmitterSource:
    def __init__(self, emitter: EmitterConfig, grid: StaggeredGrid, base_dir: Path | None = None) -> None:
        self.emitter = emitter
        self.grid = grid
        self.world_x, self.world_z = grid.world_centre_positions()
        self.static_mask: torch.Tensor | None = None
        if emitter.kind == "mask":
            mask_path = Path(emitter.mask_path or "")
            if not mask_path.is_absolute() and base_dir is not None:
                mask_path = base_dir / mask_path
            mask = resample_nearest(read_first_channel(mask_path), grid.centre_shape)
            self.static_mask = torch.from_numpy(mask.copy()).to(grid.device).clamp(0.0, 1.0)

    def is_active(self, frame: float) -> bool:
        start, end = self.emitter.start_frame, self.emitter.end_frame
        return (start is None or frame >= start) and (end is None or frame <= end)

    def weights(self, position: tuple[float, float]) -> torch.Tensor:
        emitter = self.emitter
        if self.static_mask is not None:
            return self.static_mask
        if emitter.kind == "line":
            distance = _segment_distance(self.world_x, self.world_z, position, emitter.line_end or position)
        else:
            distance = torch.hypot(self.world_x - position[0], self.world_z - position[1])
        return radial_profile(distance, emitter.radius, emitter.profile, self.grid.cell_size)

    def apply(self, state: FogState, time_step: float, frame: float) -> float:
        """Add fog for one substep. Returns the volume added (m^3)."""
        if not self.is_active(frame):
            return 0.0
        position, flow_rate = _interpolate_keyframes(self.emitter, frame)
        weights = self.weights(position)
        weight_sum = float(weights.sum().item())
        if weight_sum <= 0.0 or flow_rate <= 0.0:
            return 0.0

        cell_area = self.grid.cell_size * self.grid.cell_size
        volume = flow_rate * time_step
        added_depth = weights * (volume / (weight_sum * cell_area))
        cold_content = state.depth * state.coldness + added_depth * self.emitter.coldness
        state.depth = state.depth + added_depth
        state.coldness = torch.where(
            state.depth > 0, (cold_content / state.depth.clamp(min=1e-12)).clamp(0.0, 1.0), state.coldness
        )

        velocity_x, velocity_z = self.emitter.velocity
        if velocity_x != 0.0 or velocity_z != 0.0:
            normalised = weights / weights.max()
            face_weight_x, face_weight_z = _centre_to_faces(normalised)
            response_x = 1.0 - torch.exp(-time_step * VELOCITY_RESPONSE_PER_SECOND * face_weight_x)
            response_z = 1.0 - torch.exp(-time_step * VELOCITY_RESPONSE_PER_SECOND * face_weight_z)
            state.velocity_x = state.velocity_x + (velocity_x - state.velocity_x) * response_x
            state.velocity_z = state.velocity_z + (velocity_z - state.velocity_z) * response_z
        return volume


def build_emitters(emitters: list[EmitterConfig], grid: StaggeredGrid, base_dir: Path | None = None) -> list[EmitterSource]:
    return [EmitterSource(emitter, grid, base_dir) for emitter in emitters]


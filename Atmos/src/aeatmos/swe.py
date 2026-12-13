from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from aeatmos.config import BoundaryConfig, PhysicsConfig
from aeatmos.grid import StaggeredGrid, face_x_to_centre, face_z_to_centre
from aeatmos.turbulence import TurbulenceForcing


def _slice(values: torch.Tensor, dim: int, start: int, stop: int | None = None) -> torch.Tensor:
    length = values.shape[dim]
    stop = length if stop is None else (stop if stop >= 0 else length + stop)
    return values.narrow(dim, start, stop - start)


def _pad_along(values: torch.Tensor, dim: int, mode: str) -> torch.Tensor:
    first = values.narrow(dim, 0, 1)
    last = values.narrow(dim, values.shape[dim] - 1, 1)
    if mode != "replicate":
        first, last = torch.zeros_like(first), torch.zeros_like(last)
    return torch.cat([first, values, last], dim=dim)


def _van_leer_slope(behind: torch.Tensor, ahead: torch.Tensor) -> torch.Tensor:
    product = behind * ahead
    return torch.where(product > 0, 2.0 * product / (behind + ahead), torch.zeros_like(product))


def _superbee_slope(behind: torch.Tensor, ahead: torch.Tensor) -> torch.Tensor:
    """Most compressive TVD limiter: keeps thin filaments sharp."""
    magnitude = torch.maximum(
        torch.minimum(2.0 * behind.abs(), ahead.abs()), torch.minimum(behind.abs(), 2.0 * ahead.abs())
    )
    return torch.where(behind * ahead > 0, torch.sign(behind) * magnitude, torch.zeros_like(behind))


_LIMITERS = {"van_leer": _van_leer_slope, "superbee": _superbee_slope}


def midpoint_states(
    values: torch.Tensor, dim: int, order: int, limiter: str = "van_leer"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Values reconstructed at the midpoints between consecutive nodes along `dim`: from the lower node and from the upper."""
    if order == 1:
        return _slice(values, dim, 0, -1), _slice(values, dim, 1)
    padded = _pad_along(values, dim, "replicate")
    slopes = _LIMITERS[limiter](_slice(padded, dim, 1, -1) - _slice(padded, dim, 0, -2), _slice(padded, dim, 2) - _slice(padded, dim, 1, -1))
    from_lower = _slice(values, dim, 0, -1) + 0.5 * _slice(slopes, dim, 0, -1)
    from_upper = _slice(values, dim, 1) - 0.5 * _slice(slopes, dim, 1)
    return from_lower, from_upper


def upwind_differences(values: torch.Tensor, dim: int, order: int, extend: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Differences across each node for flow from the lower side and from the upper side.
    With extend=False only interior nodes are returned; with extend=True every node (edges replicated)."""
    if extend:
        values = _pad_along(values, dim, "replicate")
    from_lower, from_upper = midpoint_states(values, dim, order)
    return _slice(from_lower, dim, 1) - _slice(from_lower, dim, 0, -1), _slice(from_upper, dim, 1) - _slice(from_upper, dim, 0, -1)


def face_states(
    cell_values: torch.Tensor, dim: int, order: int, limiter: str = "van_leer"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cell values reconstructed at every face along `dim` (domain edges see an empty outside cell)."""
    return midpoint_states(_pad_along(cell_values, dim, "zero"), dim, order, limiter)


@dataclass
class FogState:
    depth: torch.Tensor
    velocity_x: torch.Tensor
    velocity_z: torch.Tensor
    coldness: torch.Tensor
    terrain: torch.Tensor
    time: float = 0.0

    def volume(self, cell_size: float) -> float:
        return float(self.depth.sum().item()) * cell_size * cell_size

    def centre_velocity(self) -> tuple[torch.Tensor, torch.Tensor]:
        return face_x_to_centre(self.velocity_x), face_z_to_centre(self.velocity_z)

    def max_speed(self) -> float:
        return max(float(self.velocity_x.abs().max().item()), float(self.velocity_z.abs().max().item()))


class GravityCurrentSolver:
    """Depth-averaged dense-gas layer (shallow water with reduced gravity) on a staggered grid."""

    def __init__(self, grid: StaggeredGrid, physics: PhysicsConfig, boundaries: BoundaryConfig, seed: int = 0) -> None:
        self.grid = grid
        self.physics = physics
        self.boundaries = boundaries
        self.turbulence = TurbulenceForcing(grid, physics, seed)

    def new_state(self, terrain: torch.Tensor, depth: torch.Tensor | None = None,
                  coldness: torch.Tensor | None = None) -> FogState:
        grid = self.grid
        return FogState(
            depth=depth.clone() if depth is not None else grid.zeros(grid.centre_shape),
            velocity_x=grid.zeros(grid.face_x_shape),
            velocity_z=grid.zeros(grid.face_z_shape),
            coldness=coldness.clone() if coldness is not None else grid.zeros(grid.centre_shape),
            terrain=terrain.clone(),
        )

    def stable_time_step(self, state: FogState, max_time_step: float) -> float:
        wave_speed = math.sqrt(self.physics.reduced_gravity * max(float(state.depth.max().item()), 0.0))
        signal_speed = state.max_speed() + wave_speed
        if signal_speed <= 1e-9:
            return max_time_step
        return min(max_time_step, self.physics.cfl * self.grid.cell_size / signal_speed)

    def step(self, state: FogState, time_step: float) -> None:
        self._advect_velocity(state, time_step)
        self._apply_gravity(state, time_step)
        if self.turbulence.enabled:
            state.velocity_x, state.velocity_z = self.turbulence.apply(
                state.velocity_x, state.velocity_z, state.depth, state.time, time_step
            )
        self._apply_friction(state, time_step)
        self._apply_eddy_viscosity(state, time_step)
        self._apply_boundaries(state)
        self._block_invalid_faces(state)
        self._clamp_velocity(state, time_step)
        self._transport_depth(state, time_step)
        self._apply_warming_and_evaporation(state, time_step)
        state.time += time_step

    def _apply_warming_and_evaporation(self, state: FogState, time_step: float) -> None:
        physics = self.physics
        if physics.warming_rate > 0.0:
            state.coldness = state.coldness * math.exp(-physics.warming_rate * time_step)
        if physics.evaporation_rate <= 0.0 and physics.shear_evaporation_rate <= 0.0:
            return
        thinning_speed = physics.evaporation_rate * (1.0 - state.coldness)
        if physics.shear_evaporation_rate > 0.0:
            velocity_x, velocity_z = state.centre_velocity()
            thinning_speed = thinning_speed + physics.shear_evaporation_rate * torch.hypot(velocity_x, velocity_z)
        state.depth = (state.depth - thinning_speed * time_step).clamp(min=0.0)

    def _unit_fluxes(self, state: FogState) -> tuple[torch.Tensor, torch.Tensor]:
        order = self.physics.advection_order
        lower_x, upper_x = face_states(state.depth, 1, order)
        lower_z, upper_z = face_states(state.depth, 0, order)
        donor_depth_x = torch.where(state.velocity_x > 0, lower_x, upper_x)
        donor_depth_z = torch.where(state.velocity_z > 0, lower_z, upper_z)
        return state.velocity_x * donor_depth_x, state.velocity_z * donor_depth_z

    @staticmethod
    def _upwind_momentum_term(
        flux_behind: torch.Tensor, flux_ahead: torch.Tensor,
        difference_behind: torch.Tensor, difference_ahead: torch.Tensor,
    ) -> torch.Tensor:
        return flux_behind.clamp(min=0.0) * difference_behind + flux_ahead.clamp(max=0.0) * difference_ahead

    def _advect_velocity(self, state: FogState, time_step: float) -> None:
        """Momentum-conservative upwind advection on the staggered grid (Stelling and Duinmeijer 2003)."""
        flux_x, flux_z = self._unit_fluxes(state)
        depth = state.depth
        threshold = self.physics.dry_threshold
        scale = time_step / self.grid.cell_size
        velocity_x, velocity_z = state.velocity_x, state.velocity_z

        order = self.physics.advection_order

        centre_flux_x = 0.5 * (flux_x[:, :-1] + flux_x[:, 1:])
        face_depth_x = 0.5 * (depth[:, :-1] + depth[:, 1:])
        behind_x, ahead_x = upwind_differences(velocity_x, 1, order, extend=False)
        along_x = self._upwind_momentum_term(centre_flux_x[:, :-1], centre_flux_x[:, 1:], behind_x, ahead_x)
        behind_x, ahead_x = upwind_differences(velocity_x, 0, order, extend=True)
        across_x = self._upwind_momentum_term(
            0.5 * (flux_z[:-1, :-1] + flux_z[:-1, 1:]), 0.5 * (flux_z[1:, :-1] + flux_z[1:, 1:]),
            behind_x[:, 1:-1], ahead_x[:, 1:-1],
        )
        new_interior_x = velocity_x[:, 1:-1] - scale * (along_x + across_x) / face_depth_x.clamp(min=threshold)

        centre_flux_z = 0.5 * (flux_z[:-1, :] + flux_z[1:, :])
        face_depth_z = 0.5 * (depth[:-1, :] + depth[1:, :])
        behind_z, ahead_z = upwind_differences(velocity_z, 0, order, extend=False)
        along_z = self._upwind_momentum_term(centre_flux_z[:-1, :], centre_flux_z[1:, :], behind_z, ahead_z)
        behind_z, ahead_z = upwind_differences(velocity_z, 1, order, extend=True)
        across_z = self._upwind_momentum_term(
            0.5 * (flux_x[:-1, :-1] + flux_x[1:, :-1]), 0.5 * (flux_x[:-1, 1:] + flux_x[1:, 1:]),
            behind_z[1:-1, :], ahead_z[1:-1, :],
        )
        new_interior_z = velocity_z[1:-1, :] - scale * (along_z + across_z) / face_depth_z.clamp(min=threshold)

        wet_x = face_depth_x > threshold
        wet_z = face_depth_z > threshold
        state.velocity_x = velocity_x.clone()
        state.velocity_z = velocity_z.clone()
        state.velocity_x[:, 1:-1] = torch.where(wet_x, new_interior_x, torch.zeros_like(new_interior_x))
        state.velocity_z[1:-1, :] = torch.where(wet_z, new_interior_z, torch.zeros_like(new_interior_z))

    def _surface_gradient_step(self, depth_low: torch.Tensor, depth_high: torch.Tensor,
                               terrain_low: torch.Tensor, terrain_high: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        surface_difference = (terrain_high + depth_high) - (terrain_low + depth_low)
        source_depth = torch.where(surface_difference > 0, depth_high, depth_low)
        limited_difference = torch.sign(surface_difference) * torch.minimum(surface_difference.abs(), source_depth)
        threshold = self.physics.dry_threshold
        wet = (depth_low > threshold) | (depth_high > threshold)
        return limited_difference, wet

    def _apply_gravity(self, state: FogState, time_step: float) -> None:
        acceleration = self.physics.reduced_gravity * time_step / self.grid.cell_size
        depth, terrain = state.depth, state.terrain

        difference_x, wet_x = self._surface_gradient_step(depth[:, :-1], depth[:, 1:], terrain[:, :-1], terrain[:, 1:])
        state.velocity_x[:, 1:-1] -= torch.where(wet_x, acceleration * difference_x, torch.zeros_like(difference_x))

        difference_z, wet_z = self._surface_gradient_step(depth[:-1, :], depth[1:, :], terrain[:-1, :], terrain[1:, :])
        state.velocity_z[1:-1, :] -= torch.where(wet_z, acceleration * difference_z, torch.zeros_like(difference_z))

    def _apply_friction(self, state: FogState, time_step: float) -> None:
        if self.physics.friction <= 0.0:
            return
        threshold = self.physics.dry_threshold
        depth = state.depth
        face_depth_x = torch.zeros_like(state.velocity_x)
        face_depth_x[:, 1:-1] = 0.5 * (depth[:, :-1] + depth[:, 1:])
        face_depth_x[:, 0], face_depth_x[:, -1] = depth[:, 0], depth[:, -1]
        face_depth_z = torch.zeros_like(state.velocity_z)
        face_depth_z[1:-1, :] = 0.5 * (depth[:-1, :] + depth[1:, :])
        face_depth_z[0, :], face_depth_z[-1, :] = depth[0, :], depth[-1, :]
        speed_x, speed_z = self._face_speeds(state)
        for velocity, speed, face_depth in (
            (state.velocity_x, speed_x, face_depth_x),
            (state.velocity_z, speed_z, face_depth_z),
        ):
            damping = 1.0 + time_step * self.physics.friction * speed / face_depth.clamp(min=threshold)
            velocity /= damping

    def _apply_eddy_viscosity(self, state: FogState, time_step: float) -> None:
        viscosity = self.physics.eddy_viscosity
        if viscosity <= 0.0:
            return
        diffusion = min(viscosity * time_step / (self.grid.cell_size ** 2), 0.1)
        for name in ("velocity_x", "velocity_z"):
            velocity = getattr(state, name)
            padded = torch.nn.functional.pad(velocity[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            laplacian = padded[1:-1, :-2] + padded[1:-1, 2:] + padded[:-2, 1:-1] + padded[2:, 1:-1] - 4.0 * velocity
            setattr(state, name, velocity + diffusion * laplacian)

    @staticmethod
    def _face_speeds(state: FogState) -> tuple[torch.Tensor, torch.Tensor]:
        """Full |v| at x faces and z faces, interpolating the other component from its four nearest faces."""
        velocity_z_centre = face_z_to_centre(state.velocity_z)
        padded_z = torch.nn.functional.pad(velocity_z_centre, (1, 1))
        other_at_x = 0.5 * (padded_z[:, :-1] + padded_z[:, 1:])
        velocity_x_centre = face_x_to_centre(state.velocity_x)
        padded_x = torch.nn.functional.pad(velocity_x_centre, (0, 0, 1, 1))
        other_at_z = 0.5 * (padded_x[:-1, :] + padded_x[1:, :])
        return torch.hypot(state.velocity_x, other_at_x), torch.hypot(state.velocity_z, other_at_z)

    def _apply_boundaries(self, state: FogState) -> None:
        sides = self.boundaries
        if sides.x_min == "open":
            state.velocity_x[:, 0] = state.velocity_x[:, 1].clamp(max=0.0)
        else:
            state.velocity_x[:, 0] = 0.0
        if sides.x_max == "open":
            state.velocity_x[:, -1] = state.velocity_x[:, -2].clamp(min=0.0)
        else:
            state.velocity_x[:, -1] = 0.0
        if sides.z_min == "open":
            state.velocity_z[0, :] = state.velocity_z[1, :].clamp(max=0.0)
        else:
            state.velocity_z[0, :] = 0.0
        if sides.z_max == "open":
            state.velocity_z[-1, :] = state.velocity_z[-2, :].clamp(min=0.0)
        else:
            state.velocity_z[-1, :] = 0.0

    def _blocked(self, velocity: torch.Tensor, depth_low: torch.Tensor, depth_high: torch.Tensor,
                 terrain_low: torch.Tensor, terrain_high: torch.Tensor) -> torch.Tensor:
        towards_high = velocity > 0
        donor_surface = torch.where(towards_high, terrain_low + depth_low, terrain_high + depth_high)
        receiver_terrain = torch.where(towards_high, terrain_high, terrain_low)
        return receiver_terrain >= donor_surface

    def _block_invalid_faces(self, state: FogState) -> None:
        depth, terrain = state.depth, state.terrain
        interior_x = state.velocity_x[:, 1:-1]
        blocked_x = self._blocked(interior_x, depth[:, :-1], depth[:, 1:], terrain[:, :-1], terrain[:, 1:])
        state.velocity_x[:, 1:-1] = torch.where(blocked_x, torch.zeros_like(interior_x), interior_x)
        interior_z = state.velocity_z[1:-1, :]
        blocked_z = self._blocked(interior_z, depth[:-1, :], depth[1:, :], terrain[:-1, :], terrain[1:, :])
        state.velocity_z[1:-1, :] = torch.where(blocked_z, torch.zeros_like(interior_z), interior_z)

    def _clamp_velocity(self, state: FogState, time_step: float) -> None:
        limit = self.physics.velocity_clamp * self.grid.cell_size / time_step
        state.velocity_x.clamp_(-limit, limit)
        state.velocity_z.clamp_(-limit, limit)

    def _transport_depth(self, state: FogState, time_step: float) -> None:
        depth = state.depth
        flux_x, flux_z = self._unit_fluxes(state)
        flux_x = flux_x * (time_step / self.grid.cell_size)
        flux_z = flux_z * (time_step / self.grid.cell_size)

        outflow = (
            flux_x[:, 1:].clamp(min=0) + (-flux_x[:, :-1]).clamp(min=0)
            + flux_z[1:, :].clamp(min=0) + (-flux_z[:-1, :]).clamp(min=0)
        )
        donor_scale = torch.where(outflow > depth, depth / outflow.clamp(min=1e-12), torch.ones_like(depth))
        padded_scale_x = torch.nn.functional.pad(donor_scale, (1, 1), value=1.0)
        padded_scale_z = torch.nn.functional.pad(donor_scale, (0, 0, 1, 1), value=1.0)
        flux_x = flux_x * torch.where(flux_x > 0, padded_scale_x[:, :-1], padded_scale_x[:, 1:])
        flux_z = flux_z * torch.where(flux_z > 0, padded_scale_z[:-1, :], padded_scale_z[1:, :])

        order = self.physics.advection_order
        cold_lower_x, cold_upper_x = face_states(state.coldness, 1, order)
        cold_lower_z, cold_upper_z = face_states(state.coldness, 0, order)
        coldness_flux_x = flux_x * torch.where(flux_x > 0, cold_lower_x, cold_upper_x)
        coldness_flux_z = flux_z * torch.where(flux_z > 0, cold_lower_z, cold_upper_z)

        new_depth = depth - (flux_x[:, 1:] - flux_x[:, :-1]) - (flux_z[1:, :] - flux_z[:-1, :])
        new_depth = new_depth.clamp(min=0.0)
        cold_content = depth * state.coldness - (coldness_flux_x[:, 1:] - coldness_flux_x[:, :-1]) - (
            coldness_flux_z[1:, :] - coldness_flux_z[:-1, :]
        )
        state.coldness = torch.where(
            new_depth > self.physics.dry_threshold * 1e-3,
            (cold_content / new_depth.clamp(min=1e-12)).clamp(0.0, 1.0),
            torch.zeros_like(new_depth),
        )
        state.depth = new_depth

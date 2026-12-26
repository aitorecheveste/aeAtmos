from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch

from aeatmos.config import BoundaryConfig, DomainConfig, EmitterConfig, SlabConfig
from aeatmos.emitters import _interpolate_keyframes, _segment_distance, radial_profile
from aeatmos.multigrid import MultigridPreconditioner
from aeatmos.swe import face_states

DIVERGED_RESIDUAL = 1.0


def sample_trilinear(field: torch.Tensor, index_y: torch.Tensor, index_z: torch.Tensor, index_x: torch.Tensor,
                     bounds: bool = True):
    """Sample a (Y, Z, X) field at continuous array indices, clamped. Returns value, corner min, corner max
    (min and max are None when bounds=False, which skips stacking the eight corners)."""
    size_y, size_z, size_x = field.shape
    clamped = []
    lows = []
    for index, size in ((index_y, size_y), (index_z, size_z), (index_x, size_x)):
        value = index.clamp(0.0, size - 1.0)
        low = value.floor().long().clamp(max=max(size - 2, 0))
        clamped.append(value - low)
        lows.append(low)
    weight_y, weight_z, weight_x = clamped
    y0, z0, x0 = lows
    if field.device.type == "cpu" and all((index >= 0).all() for index in lows):
        # The eight corner offsets are constant, even at clamped positions.
        # A singleton axis must sample its only voxel at both ends.
        flat = field.reshape(-1)
        origin = (y0 * size_z + z0) * size_x + x0
        dy = size_x * size_z if size_y > 1 else 0
        dz = size_x if size_z > 1 else 0
        dx = 1 if size_x > 1 else 0
        corners = [flat[origin + offset] for offset in (0, dx, dz, dz + dx, dy, dy + dx, dy + dz, dy + dz + dx)]
    else:
        y1 = (y0 + 1).clamp(max=size_y - 1)
        z1 = (z0 + 1).clamp(max=size_z - 1)
        x1 = (x0 + 1).clamp(max=size_x - 1)
        corners = [field[a, b, c] for a in (y0, y1) for b in (z0, z1) for c in (x0, x1)]
    c000, c001, c010, c011, c100, c101, c110, c111 = corners
    lerp_x00 = c000 + (c001 - c000) * weight_x
    lerp_x01 = c010 + (c011 - c010) * weight_x
    lerp_x10 = c100 + (c101 - c100) * weight_x
    lerp_x11 = c110 + (c111 - c110) * weight_x
    lerp_z0 = lerp_x00 + (lerp_x01 - lerp_x00) * weight_z
    lerp_z1 = lerp_x10 + (lerp_x11 - lerp_x10) * weight_z
    value = lerp_z0 + (lerp_z1 - lerp_z0) * weight_y
    if not bounds:
        return value, None, None
    stacked = torch.stack(corners)
    return value, stacked.amin(dim=0), stacked.amax(dim=0)


def _sample_grid(field: torch.Tensor, y: torch.Tensor, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Trilinear sampling at a Cartesian product of coordinates, in X, Z, Y order."""
    for axis, coordinate in ((2, x), (1, z), (0, y)):
        size = field.shape[axis]
        value = coordinate.clamp(0, size - 1)
        low = value.floor().long().clamp(max=max(size - 2, 0))
        left = field.index_select(axis, low)
        right = field.index_select(axis, (low + 1).clamp(max=size - 1))
        shape = [1, 1, 1]
        shape[axis] = -1
        field = left + (right - left) * (value - low).view(shape)
    return field


@dataclass
class SlabState:
    density: torch.Tensor
    velocity_x: torch.Tensor
    velocity_y: torch.Tensor
    velocity_z: torch.Tensor
    pressure: torch.Tensor
    time: float = 0.0
    expansion: torch.Tensor | None = None
    coldness: torch.Tensor | None = None


@dataclass
class SolverHealth:
    """Safety-net counters: all zero in a healthy simulation."""
    clamped_faces: int = 0
    non_finite_faces: int = 0
    pressure_restarts: int = 0
    pressure_failures: int = 0
    last_pressure_residual: float = 0.0
    last_pressure_iterations: int = 0
    worst_pressure_residual: float = 0.0


class SlabSolver:
    """Incompressible cold-smoke solver on a MAC grid (Y up). Arrays are indexed (y, z, x)."""

    def __init__(self, domain: DomainConfig, slab: SlabConfig, boundaries: BoundaryConfig,
                 terrain: torch.Tensor, terrain_cell_size: float, device: torch.device) -> None:
        self.domain = domain
        self.slab = slab
        self.boundaries = boundaries
        self.device = device
        self.voxel = slab.voxel_size
        self.size_x = max(4, round(domain.size_x / self.voxel))
        self.size_z = max(4, round(domain.size_z / self.voxel))
        self.size_y = max(4, round(slab.height / self.voxel))
        self.static_solid = self._solid_mask(terrain, terrain_cell_size)
        self.solid = self.static_solid
        self.fluid = ~self.solid
        self.obstacle = torch.zeros_like(self.solid)
        self._sealed_cache = None
        self.obstacle_velocity = (0.0, 0.0, 0.0)
        self.health = SolverHealth()
        self._build_positions()
        self._build_face_masks()

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.size_y, self.size_z, self.size_x

    def _solid_mask(self, terrain: torch.Tensor, terrain_cell_size: float) -> torch.Tensor:
        rows = ((torch.arange(self.size_z, device=self.device) + 0.5) * self.voxel / terrain_cell_size).long()
        columns = ((torch.arange(self.size_x, device=self.device) + 0.5) * self.voxel / terrain_cell_size).long()
        rows = rows.clamp(max=terrain.shape[0] - 1)
        columns = columns.clamp(max=terrain.shape[1] - 1)
        heights = terrain[rows][:, columns]
        self.column_terrain = heights
        centre_y = (torch.arange(self.size_y, device=self.device, dtype=torch.float32) + 0.5) * self.voxel
        return centre_y[:, None, None] < heights[None, :, :]

    def _grid(self, counts: tuple[int, int, int], offsets: tuple[float, float, float]):
        axes = [torch.arange(count, device=self.device, dtype=torch.float32) + offset
                for count, offset in zip(counts, offsets)]
        return torch.meshgrid(*axes, indexing="ij")

    def _build_positions(self) -> None:
        ny, nz, nx = self.shape
        self.centre_positions = self._grid((ny, nz, nx), (0.5, 0.5, 0.5))
        self.face_x_positions = self._grid((ny, nz, nx + 1), (0.5, 0.5, 0.0))
        self.face_y_positions = self._grid((ny + 1, nz, nx), (0.0, 0.5, 0.5))
        self.face_z_positions = self._grid((ny, nz + 1, nx), (0.5, 0.0, 0.5))

    def _build_face_masks(self) -> None:
        """Faces that may carry velocity: both neighbours fluid, or one fluid and the other an open domain side."""
        fluid = self.fluid
        sides = self.boundaries

        def open_pad(mask: torch.Tensor, dim: int, low_open: bool, high_open: bool) -> torch.Tensor:
            shape = list(mask.shape)
            shape[dim] = 1
            low = torch.full(shape, low_open, dtype=torch.bool, device=self.device)
            high = torch.full(shape, high_open, dtype=torch.bool, device=self.device)
            return torch.cat([low, mask, high], dim=dim)

        padded_x = open_pad(fluid, 2, False, False)
        self.face_x_open = padded_x[:, :, :-1] & padded_x[:, :, 1:]
        padded_y = open_pad(fluid, 0, False, self.slab.top == "open")
        self.face_y_open = padded_y[:-1] & padded_y[1:]
        padded_z = open_pad(fluid, 1, False, False)
        self.face_z_open = padded_z[:, :-1] & padded_z[:, 1:]
        self.sponge = self._sponge_field()
        self._multigrid = None
        self.neighbour_count = (
            self.face_x_open[:, :, :-1].float() + self.face_x_open[:, :, 1:].float()
            + self.face_y_open[:-1].float() + self.face_y_open[1:].float()
            + self.face_z_open[:, :-1].float() + self.face_z_open[:, 1:].float()
        )

    def set_obstacles(self, obstacle_mask: torch.Tensor,
                      velocity: tuple[float, float, float] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
        """Moving solids for this substep: voxels in obstacle_mask become solid and push the fluid with `velocity`
        (x, y, z): one value for a sliding solid, or per-voxel fields for rotating or several solids."""
        obstacle_mask = obstacle_mask | self._sealed_pockets(obstacle_mask | self.static_solid)
        self.obstacle = obstacle_mask & ~self.static_solid
        self.obstacle_velocity = velocity
        self.solid = self.static_solid | self.obstacle
        self.fluid = ~self.solid
        self._build_face_masks()

    def _sealed_pockets(self, solid: torch.Tensor) -> torch.Tensor:
        """Fluid voxels with no path to an open side of the domain (the inside of a hollow shell). A source in there
        has nowhere to push the air, so the pressure solve has no solution: they count as solid."""
        if self._sealed_cache is not None and torch.equal(self._sealed_cache[0], solid):
            return self._sealed_cache[1]
        fluid = ~solid
        sides = self.boundaries
        reached = torch.zeros_like(fluid)
        if self.slab.top == "open":
            reached[-1] = True
        if sides.x_min == "open":
            reached[:, :, 0] = True
        if sides.x_max == "open":
            reached[:, :, -1] = True
        if sides.z_min == "open":
            reached[:, 0] = True
        if sides.z_max == "open":
            reached[:, -1] = True
        if not bool(reached.any()):
            sealed = torch.zeros_like(fluid)
        else:
            reached &= fluid
            count = -1
            for iteration in range(sum(fluid.shape)):
                grown = reached.clone()
                grown[1:] |= reached[:-1]
                grown[:-1] |= reached[1:]
                grown[:, 1:] |= reached[:, :-1]
                grown[:, :-1] |= reached[:, 1:]
                grown[:, :, 1:] |= reached[:, :, :-1]
                grown[:, :, :-1] |= reached[:, :, 1:]
                reached = grown & fluid
                if iteration % 8 == 7:
                    total = int(reached.sum())
                    if total == count:
                        break
                    count = total
            sealed = fluid & ~reached
        self._sealed_cache = (solid, sealed)
        return sealed

    def _sponge_field(self) -> torch.Tensor:
        """0 inside, rising to 1 at domain sides marked "open": those sides are absorbing walls (an open
        pressure boundary drains the heavy layer with unbounded speed)."""
        position_y, position_z, position_x = self.centre_positions
        width = max(self.slab.sponge_width / self.voxel, 1.0)
        sides = self.boundaries
        sponge = torch.zeros(self.shape, device=self.device)
        distances = []
        if sides.x_min == "open":
            distances.append(position_x)
        if sides.x_max == "open":
            distances.append(self.size_x - position_x)
        if sides.z_min == "open":
            distances.append(position_z)
        if sides.z_max == "open":
            distances.append(self.size_z - position_z)
        for distance in distances:
            sponge = torch.maximum(sponge, (1.0 - distance / width).clamp(0.0, 1.0) ** 2)
        return sponge

    def _apply_sponge(self, state: SlabState, time_step: float) -> None:
        if not bool((self.sponge > 0).any()):
            return
        damping = torch.exp(-self.slab.sponge_rate * time_step * self.sponge)
        state.density = state.density * damping
        if state.coldness is not None:
            state.coldness = state.coldness * damping
        face_x = torch.cat([damping[:, :, :1], 0.5 * (damping[:, :, 1:] + damping[:, :, :-1]), damping[:, :, -1:]], dim=2)
        face_y = torch.cat([damping[:1], 0.5 * (damping[1:] + damping[:-1]), damping[-1:]], dim=0)
        face_z = torch.cat([damping[:, :1], 0.5 * (damping[:, 1:] + damping[:, :-1]), damping[:, -1:]], dim=1)
        state.velocity_x = state.velocity_x * face_x
        state.velocity_y = state.velocity_y * face_y
        state.velocity_z = state.velocity_z * face_z

    def new_state(self) -> SlabState:
        ny, nz, nx = self.shape
        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=self.device, dtype=torch.float32)

        return SlabState(zeros(ny, nz, nx), zeros(ny, nz, nx + 1), zeros(ny + 1, nz, nx), zeros(ny, nz + 1, nx),
                         zeros(ny, nz, nx), coldness=zeros(ny, nz, nx) if self.slab.thermal else None)

    def _velocity_at(self, state: SlabState, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
        # Expanded meshgrid coordinates each vary along a single axis.
        if (x.ndim == 3 and x.shape == y.shape == z.shape and all(x.shape)
                and x.stride()[:2] == y.stride()[1:] == z.stride()[::2] == (0, 0)):
            xx, yy, zz = x[0, 0, :], y[:, 0, 0], z[0, :, 0]
            return (_sample_grid(state.velocity_x, yy - 0.5, zz - 0.5, xx),
                    _sample_grid(state.velocity_y, yy, zz - 0.5, xx - 0.5),
                    _sample_grid(state.velocity_z, yy - 0.5, zz, xx - 0.5))
        velocity_x = sample_trilinear(state.velocity_x, y - 0.5, z - 0.5, x, bounds=False)[0]
        velocity_y = sample_trilinear(state.velocity_y, y, z - 0.5, x - 0.5, bounds=False)[0]
        velocity_z = sample_trilinear(state.velocity_z, y - 0.5, z, x - 0.5, bounds=False)[0]
        return velocity_x, velocity_y, velocity_z

    def _advect(self, field: torch.Tensor, positions, offsets, state: SlabState, time_step: float,
                maccormack: bool) -> torch.Tensor:
        position_y, position_z, position_x = positions
        scale = time_step / self.voxel
        velocity_x, velocity_y, velocity_z = self._velocity_at(state, position_x, position_y, position_z)
        offset_y, offset_z, offset_x = offsets
        back_y = position_y - velocity_y * scale
        back_z = position_z - velocity_z * scale
        back_x = position_x - velocity_x * scale
        forward, low, high = sample_trilinear(field, back_y - offset_y, back_z - offset_z, back_x - offset_x, bounds=maccormack)
        if not maccormack:
            return forward
        return_y = position_y + velocity_y * scale
        return_z = position_z + velocity_z * scale
        return_x = position_x + velocity_x * scale
        returned = sample_trilinear(forward, return_y - offset_y, return_z - offset_z, return_x - offset_x, bounds=False)[0]
        corrected = torch.minimum(torch.maximum(forward + 0.5 * (field - returned), low), high)
        size_y, size_z, size_x = field.shape
        inside = torch.ones_like(corrected, dtype=torch.bool)
        for coordinate, offset, size in ((back_y, offset_y, size_y), (back_z, offset_z, size_z), (back_x, offset_x, size_x),
                                         (return_y, offset_y, size_y), (return_z, offset_z, size_z), (return_x, offset_x, size_x)):
            index = coordinate - offset
            inside &= (index >= 0.0) & (index <= size - 1.0)
        return torch.where(inside, corrected, forward)

    def stable_time_step(self, state: SlabState, max_time_step: float) -> float:
        speed = max(float(state.velocity_x.abs().max()), float(state.velocity_y.abs().max()),
                    float(state.velocity_z.abs().max()), 1e-6)
        return min(max_time_step, self.slab.cfl * self.voxel / speed)

    def step(self, state: SlabState, time_step: float) -> None:
        advected_x = self._advect(state.velocity_x, self.face_x_positions, (0.5, 0.5, 0.0), state, time_step, True)
        advected_y = self._advect(state.velocity_y, self.face_y_positions, (0.0, 0.5, 0.5), state, time_step, True)
        advected_z = self._advect(state.velocity_z, self.face_z_positions, (0.5, 0.0, 0.5), state, time_step, True)
        self._transport_density(state, time_step)
        state.velocity_x, state.velocity_y, state.velocity_z = advected_x, advected_y, advected_z

        self._apply_buoyancy(state, time_step)
        if self.slab.turbulence > 0.0:
            self._apply_turbulence(state, time_step)
        if self.slab.vorticity_confinement > 0.0:
            self._apply_vorticity_confinement(state, time_step)
        if self.slab.air_drag > 0.0:
            drag = math.exp(-self.slab.air_drag * time_step)
            state.velocity_x, state.velocity_y, state.velocity_z = (state.velocity_x * drag, state.velocity_y * drag,
                                                                    state.velocity_z * drag)
        if self.slab.viscosity > 0.0:
            state.velocity_x, state.velocity_y, state.velocity_z = (self._diffuse(state.velocity_x, time_step),
                                                                    self._diffuse(state.velocity_y, time_step),
                                                                    self._diffuse(state.velocity_z, time_step))
        self._enforce_solids(state)
        self._limit_velocity(state)
        self._project(state, time_step)
        state.expansion = None

        state.density = torch.where(self.solid, torch.zeros_like(state.density), state.density)
        self._apply_sponge(state, time_step)
        decay = math.exp(-self.slab.dissipation * time_step)
        if state.coldness is not None:
            state.coldness = torch.where(self.solid, torch.zeros_like(state.coldness), state.coldness)
            state.coldness = torch.nan_to_num(state.coldness * math.exp(-self.slab.warming_rate * time_step), nan=0.0).clamp(0.0, 1.0)
            warmth = (1.0 - state.coldness / max(self.slab.dew_point, 1e-3)).clamp(0.0, 1.0)
            decay = decay * torch.exp(-self.slab.evaporation_rate * warmth * time_step)
        state.density = torch.nan_to_num(state.density * decay - self.slab.thinning * time_step, nan=0.0).clamp(0.0, 1.0)
        state.time += time_step

    def _diffuse(self, velocity: torch.Tensor, time_step: float) -> torch.Tensor:
        """Explicit viscosity as a convex blend towards the 6-neighbour average, so it is stable at any time step.
        Grid-scale (odd-even) noise decays at twice the blend rate; flow features several voxels wide barely change."""
        blend = min(6.0 * self.slab.viscosity * time_step / self.voxel ** 2, 1.0)
        padded = torch.nn.functional.pad(velocity[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
        average = (padded[2:, 1:-1, 1:-1] + padded[:-2, 1:-1, 1:-1] + padded[1:-1, 2:, 1:-1] + padded[1:-1, :-2, 1:-1]
                   + padded[1:-1, 1:-1, 2:] + padded[1:-1, 1:-1, :-2]) / 6.0
        return velocity + blend * (average - velocity)

    def _transport_scalar(self, field: torch.Tensor, state: SlabState, time_step: float) -> torch.Tensor:
        """Conservative, monotone transport, split by axis (order alternates each step)."""
        scale = time_step / self.voxel
        axes = [(2, state.velocity_x), (0, state.velocity_y), (1, state.velocity_z)]
        if int(round(state.time / max(time_step, 1e-9))) % 2:
            axes.reverse()
        for dim, velocity in axes:
            from_lower, from_upper = face_states(field, dim, 2, self.slab.density_limiter)
            flux = velocity * torch.where(velocity > 0, from_lower, from_upper) * scale
            field = field - (flux.narrow(dim, 1, flux.shape[dim] - 1) - flux.narrow(dim, 0, flux.shape[dim] - 1))
        return field.clamp(min=0.0)

    def _transport_density(self, state: SlabState, time_step: float) -> None:
        state.density = self._transport_scalar(state.density, state, time_step)
        if state.coldness is not None:
            state.coldness = self._transport_scalar(state.coldness, state, time_step)

    def _turbulence_potential(self, time: float) -> torch.Tensor:
        """Vector potential (3, Y, Z, X) sampled from a tileable Perlin volume drifting in time (refreshed at 48 Hz)."""
        refresh = 1.0 / 48.0
        if getattr(self, "_potential_time", None) is not None and abs(time - self._potential_time) < refresh:
            return self._potential
        if getattr(self, "_potential_volume", None) is None:
            from aeatmos.noise_atlas import _tileable_perlin
            generator = torch.Generator().manual_seed(11)
            volumes = []
            for _ in range(3):
                field = _tileable_perlin(48, 2, generator) + 0.5 * _tileable_perlin(48, 4, generator)
                volumes.append(field / field.abs().max())
            tile = torch.stack(volumes)
            spacing = self.slab.turbulence_scale / tile.shape[-1]
            def periodic(field: torch.Tensor, dim: int) -> torch.Tensor:
                return (torch.roll(field, -1, dim) - torch.roll(field, 1, dim)) / (2.0 * spacing)
            curl = self._curl(tile, periodic)
            self._curl_rms = float(torch.sqrt((curl[0] ** 2 + curl[1] ** 2 + curl[2] ** 2).mean()))
            self._potential_volume = tile.to(self.device)
        size = self._potential_volume.shape[-1]
        position_y, position_z, position_x = self.centre_positions
        scale = size * self.voxel / self.slab.turbulence_scale
        drift = time * self.slab.turbulence_speed / self.slab.turbulence_scale * size
        coordinates = [
            (position_y * scale + drift * 0.37) % size,
            (position_z * scale + drift * 0.61) % size,
            (position_x * scale + drift) % size,
        ]
        potential = []
        for component in range(3):
            volume = self._potential_volume[component]
            padded = torch.cat([volume, volume[:1]], dim=0)
            padded = torch.cat([padded, padded[:, :1]], dim=1)
            padded = torch.cat([padded, padded[:, :, :1]], dim=2)
            potential.append(sample_trilinear(padded, coordinates[0], coordinates[1], coordinates[2], bounds=False)[0])
        self._potential = torch.stack(potential)
        self._potential_time = time
        return self._potential

    @staticmethod
    def _curl(potential: torch.Tensor, derivative) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Curl of a (x, y, z) vector potential stored on (y, z, x) arrays."""
        return (derivative(potential[2], 0) - derivative(potential[1], 1),
                derivative(potential[0], 1) - derivative(potential[2], 2),
                derivative(potential[1], 2) - derivative(potential[0], 0))

    def _apply_turbulence(self, state: SlabState, time_step: float) -> None:
        """Curl-noise stirring inside the fog: divergence-free acceleration with RMS `turbulence` (m/s^2), faded out
        where the local speed approaches `turbulence_max_speed`, so stirring alone can never pump energy without bound."""
        potential = self._turbulence_potential(state.time)
        curl_x, curl_y, curl_z = self._curl(potential, lambda field, dim: self._central_difference(field, dim, self.voxel))
        velocity_x, velocity_y, velocity_z = self._centre_velocity(state)
        speed_squared = velocity_x ** 2 + velocity_y ** 2 + velocity_z ** 2
        throttle = (1.0 - speed_squared / self.slab.turbulence_max_speed ** 2).clamp(0.0, 1.0)
        weight = (self.slab.turbulence / max(self._curl_rms, 1e-9)) * (state.density / 0.1).clamp(0.0, 1.0) * throttle * time_step
        state.velocity_x[:, :, 1:-1] += 0.5 * ((weight * curl_x)[:, :, :-1] + (weight * curl_x)[:, :, 1:])
        state.velocity_y[1:-1] += 0.5 * ((weight * curl_y)[:-1] + (weight * curl_y)[1:])
        state.velocity_z[:, 1:-1] += 0.5 * ((weight * curl_z)[:, :-1] + (weight * curl_z)[:, 1:])

    def _apply_buoyancy(self, state: SlabState, time_step: float) -> None:
        heavy = state.coldness if state.coldness is not None else state.density
        padded = torch.nn.functional.pad(heavy, (0, 0, 0, 0, 1, 1))
        face_density = 0.5 * (padded[:-1] + padded[1:])
        state.velocity_y = state.velocity_y - self.slab.buoyancy * time_step * face_density

    def _centre_velocity(self, state: SlabState):
        return (0.5 * (state.velocity_x[:, :, :-1] + state.velocity_x[:, :, 1:]),
                0.5 * (state.velocity_y[:-1] + state.velocity_y[1:]),
                0.5 * (state.velocity_z[:, :-1] + state.velocity_z[:, 1:]))

    @staticmethod
    def _central_difference(field: torch.Tensor, dim: int, spacing: float) -> torch.Tensor:
        padded = torch.nn.functional.pad(field[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
        slicer_high = [slice(1, -1)] * 3
        slicer_low = [slice(1, -1)] * 3
        slicer_high[dim] = slice(2, None)
        slicer_low[dim] = slice(None, -2)
        return (padded[tuple(slicer_high)] - padded[tuple(slicer_low)]) / (2.0 * spacing)

    def _apply_vorticity_confinement(self, state: SlabState, time_step: float) -> None:
        velocity_x, velocity_y, velocity_z = self._centre_velocity(state)
        spacing = self.voxel
        derivative = self._central_difference
        vorticity_x = derivative(velocity_z, 0, spacing) - derivative(velocity_y, 1, spacing)
        vorticity_y = derivative(velocity_x, 1, spacing) - derivative(velocity_z, 2, spacing)
        vorticity_z = derivative(velocity_y, 2, spacing) - derivative(velocity_x, 0, spacing)
        magnitude = torch.sqrt(vorticity_x ** 2 + vorticity_y ** 2 + vorticity_z ** 2)
        normal_x = derivative(magnitude, 2, spacing)
        normal_y = derivative(magnitude, 0, spacing)
        normal_z = derivative(magnitude, 1, spacing)
        norm = torch.sqrt(normal_x ** 2 + normal_y ** 2 + normal_z ** 2).clamp(min=1e-9)
        normal_x, normal_y, normal_z = normal_x / norm, normal_y / norm, normal_z / norm
        strength = self.slab.vorticity_confinement * spacing * (state.density / 0.05).clamp(0.0, 1.0)
        force_x = strength * (normal_y * vorticity_z - normal_z * vorticity_y)
        force_y = strength * (normal_z * vorticity_x - normal_x * vorticity_z)
        force_z = strength * (normal_x * vorticity_y - normal_y * vorticity_x)
        state.velocity_x[:, :, 1:-1] += time_step * 0.5 * (force_x[:, :, :-1] + force_x[:, :, 1:])
        state.velocity_y[1:-1] += time_step * 0.5 * (force_y[:-1] + force_y[1:])
        state.velocity_z[:, 1:-1] += time_step * 0.5 * (force_z[:, :-1] + force_z[:, 1:])

    def _obstacle_faces(self, dim: int) -> torch.Tensor:
        obstacle = self.obstacle
        shape = list(obstacle.shape)
        shape[dim] = 1
        edge = torch.zeros(shape, dtype=torch.bool, device=self.device)
        padded = torch.cat([edge, obstacle, edge], dim=dim)
        return padded.narrow(dim, 0, padded.shape[dim] - 1) | padded.narrow(dim, 1, padded.shape[dim] - 1)

    def _obstacle_face_velocity(self, dim: int, component: int, like: torch.Tensor) -> torch.Tensor:
        value = self.obstacle_velocity[component]
        if not isinstance(value, torch.Tensor):
            return torch.full_like(like, value)
        shape = list(value.shape)
        shape[dim] = 1
        zero = torch.zeros(shape, device=self.device)
        padded = torch.cat([zero, value * self.obstacle, zero], dim=dim)
        weight = torch.cat([zero, self.obstacle.float(), zero], dim=dim)
        total = padded.narrow(dim, 0, padded.shape[dim] - 1) + padded.narrow(dim, 1, padded.shape[dim] - 1)
        count = weight.narrow(dim, 0, weight.shape[dim] - 1) + weight.narrow(dim, 1, weight.shape[dim] - 1)
        return total / count.clamp(min=1.0)

    def _enforce_solids(self, state: SlabState) -> None:
        moving = bool(self.obstacle.any())
        for name, open_mask, dim, component in (
            ("velocity_x", self.face_x_open, 2, 0), ("velocity_y", self.face_y_open, 0, 1), ("velocity_z", self.face_z_open, 1, 2),
        ):
            velocity = getattr(state, name)
            wall = torch.zeros_like(velocity)
            value = self.obstacle_velocity[component]
            if moving and (isinstance(value, torch.Tensor) or value != 0.0):
                wall = torch.where(self._obstacle_faces(dim), self._obstacle_face_velocity(dim, component, velocity), wall)
            setattr(state, name, torch.where(open_mask, velocity, wall))

    def _limit_velocity(self, state: SlabState) -> None:
        """Safety net before the projection: non-finite faces are zeroed, components clamped to max_speed."""
        limit = self.slab.max_speed
        counts = []
        for name in ("velocity_x", "velocity_y", "velocity_z"):
            velocity = getattr(state, name)
            finite = torch.isfinite(velocity)
            counts.append(torch.stack([(~finite).sum(), (finite & (velocity.abs() > limit)).sum()]))
            setattr(state, name, torch.where(finite, velocity, torch.zeros_like(velocity)).clamp(-limit, limit))
        non_finite, clamped = torch.stack(counts).sum(dim=0).tolist()
        self.health.non_finite_faces += int(non_finite)
        self.health.clamped_faces += int(clamped)

    def _project(self, state: SlabState, time_step: float) -> None:
        divergence = (
            (state.velocity_x[:, :, 1:] - state.velocity_x[:, :, :-1])
            + (state.velocity_y[1:] - state.velocity_y[:-1])
            + (state.velocity_z[:, 1:] - state.velocity_z[:, :-1])
        ) / self.voxel
        if state.expansion is not None:
            divergence = divergence - state.expansion
        right_hand = torch.where(self.fluid, divergence * (self.voxel * self.voxel / time_step),
                                 torch.zeros_like(divergence))
        pressure, residual = self._solve_pressure(-right_hand, state.pressure)
        if not residual <= DIVERGED_RESIDUAL:
            self.health.pressure_restarts += 1
            pressure, residual = self._solve_pressure(-right_hand, torch.zeros_like(state.pressure))
        if not residual <= DIVERGED_RESIDUAL:
            self.health.pressure_failures += 1
            state.pressure = torch.zeros_like(state.pressure)
            return
        self.health.last_pressure_residual = residual
        self.health.worst_pressure_residual = max(self.health.worst_pressure_residual, residual)
        state.pressure = pressure
        scale = time_step / self.voxel
        padded = torch.nn.functional.pad(pressure, (1, 1, 1, 1, 1, 1))
        centre = padded[1:-1, 1:-1, 1:-1]
        gradient_x = torch.cat([centre[:, :, :1] - 0.0, centre[:, :, 1:] - centre[:, :, :-1], 0.0 - centre[:, :, -1:]], dim=2)
        gradient_y = torch.cat([centre[:1] - 0.0, centre[1:] - centre[:-1], 0.0 - centre[-1:]], dim=0)
        gradient_z = torch.cat([centre[:, :1] - 0.0, centre[:, 1:] - centre[:, :-1], 0.0 - centre[:, -1:]], dim=1)
        state.velocity_x = torch.where(self.face_x_open, state.velocity_x - scale * gradient_x, state.velocity_x)
        state.velocity_y = torch.where(self.face_y_open, state.velocity_y - scale * gradient_y, state.velocity_y)
        state.velocity_z = torch.where(self.face_z_open, state.velocity_z - scale * gradient_z, state.velocity_z)

    def _apply_laplacian(self, pressure: torch.Tensor) -> torch.Tensor:
        padded = torch.nn.functional.pad(pressure, (1, 1, 1, 1, 1, 1))
        neighbours = (
            padded[1:-1, 1:-1, :-2] * self.face_x_open[:, :, :-1] + padded[1:-1, 1:-1, 2:] * self.face_x_open[:, :, 1:]
            + padded[:-2, 1:-1, 1:-1] * self.face_y_open[:-1] + padded[2:, 1:-1, 1:-1] * self.face_y_open[1:]
            + padded[1:-1, :-2, 1:-1] * self.face_z_open[:, :-1] + padded[1:-1, 2:, 1:-1] * self.face_z_open[:, 1:]
        )
        return torch.where(self.fluid, self.neighbour_count * pressure - neighbours, torch.zeros_like(pressure))

    def _solve_pressure(self, target: torch.Tensor, initial: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Conjugate gradient on the fluid cells (multigrid or Jacobi preconditioner), warm-started from the previous pressure.
        Returns the pressure and the final residual relative to the right-hand side (NaN if the solve blew up)."""
        if self.slab.pressure_solver == "mgpcg":
            if self._multigrid is None:
                self._multigrid = MultigridPreconditioner(self.fluid, self.slab.top == "open")
            precondition, check_every = self._multigrid, 2
        else:
            inverse_diagonal = torch.where(self.fluid, 1.0 / self.neighbour_count.clamp(min=1.0), torch.zeros_like(initial))
            precondition, check_every = (lambda vector: vector * inverse_diagonal), 10
        pressure = torch.where(self.fluid, initial, torch.zeros_like(initial))
        residual = target - self._apply_laplacian(pressure)
        target_norm = float(target.norm())
        if not math.isfinite(target_norm):
            return torch.zeros_like(initial), math.nan
        if target_norm < 1e-12:
            return torch.zeros_like(initial), 0.0
        preconditioned = precondition(residual)
        direction = preconditioned.clone()
        residual_dot = (residual * preconditioned).sum()
        iteration = 0
        for iteration in range(self.slab.pressure_iterations):
            applied = self._apply_laplacian(direction)
            alpha = residual_dot / (direction * applied).sum().clamp(min=1e-30)
            pressure = pressure + alpha * direction
            residual = residual - alpha * applied
            if iteration % check_every == check_every - 1 and float(residual.norm()) < self.slab.pressure_tolerance * target_norm:
                break
            preconditioned = precondition(residual)
            new_residual_dot = (residual * preconditioned).sum()
            direction = preconditioned + (new_residual_dot / residual_dot.clamp(min=1e-30)) * direction
            residual_dot = new_residual_dot
        relative = float(residual.norm()) / target_norm
        self.health.last_pressure_iterations = iteration + 1
        return pressure, relative if math.isfinite(relative) else math.nan

    def divergence_norm(self, state: SlabState) -> float:
        divergence = (
            (state.velocity_x[:, :, 1:] - state.velocity_x[:, :, :-1])
            + (state.velocity_y[1:] - state.velocity_y[:-1])
            + (state.velocity_z[:, 1:] - state.velocity_z[:, :-1])
        ) / self.voxel
        return float(divergence[self.fluid].abs().mean())

    def world_centre_positions(self):
        position_y, position_z, position_x = self.centre_positions
        return (self.domain.origin_x + position_x * self.voxel, position_y * self.voxel,
                self.domain.origin_z + position_z * self.voxel)


class SlabEmitter:
    def __init__(self, emitter: EmitterConfig, solver: SlabSolver, seed: int = 0) -> None:
        self.emitter = emitter
        self.solver = solver
        self.seed = seed
        self.world_x, self.world_y, self.world_z = solver.world_centre_positions()
        self.terrain_heights = solver.column_terrain

    def _bubbling(self, footprint: torch.Tensor, position: tuple[float, float], time: float) -> torch.Tensor:
        """Dry ice bubbling in water: a `bubbling` fraction of the flow comes out as puffs at random spots of the
        source, each swelling and fading over `bubble_life` (deterministic per seed and puff index)."""
        emitter = self.emitter
        puffs = torch.zeros_like(footprint)
        first = math.floor((time - emitter.bubble_life) * emitter.bubble_rate) - 1
        for index in range(first, math.floor(time * emitter.bubble_rate) + 1):
            generator = random.Random(self.seed * 1_000_003 + index)
            age = time - (index + generator.random()) / emitter.bubble_rate
            if not 0.0 <= age < emitter.bubble_life:
                continue
            reach = max(emitter.radius - emitter.bubble_size, 0.0) * math.sqrt(generator.random())
            angle = 2.0 * math.pi * generator.random()
            centre_x = position[0] + reach * math.cos(angle)
            centre_z = position[1] + reach * math.sin(angle)
            distance_squared = (self.world_x - centre_x) ** 2 + (self.world_z - centre_z) ** 2
            puffs = puffs + math.sin(math.pi * age / emitter.bubble_life) * torch.exp(-distance_squared / emitter.bubble_size ** 2)
        puffs = puffs * (footprint > 0)
        base_total, puff_total = float(footprint.sum()), float(puffs.sum())
        if puff_total <= 0.0 or base_total <= 0.0:
            return footprint
        return (1.0 - emitter.bubbling) * footprint / base_total + emitter.bubbling * puffs / puff_total

    def _pulse(self, time: float, depth: float | None = None) -> float:
        """Multiplier of a sputtering source: one smooth puff per period, each with its own strength (deterministic
        per seed and puff index); `depth` (default `pulse_depth`) is how far it drops between puffs."""
        emitter = self.emitter
        depth = emitter.pulse_depth if depth is None else depth
        if emitter.pulse_rate <= 0.0 or depth <= 0.0:
            return 1.0
        cycles = time * emitter.pulse_rate
        index = math.floor(cycles)
        strength = 0.6 + 0.4 * random.Random(self.seed * 7_919 + index).random()
        puff = strength * math.sin(math.pi * (cycles - index)) ** 2
        return 1.0 - depth + depth * puff

    def apply(self, state: SlabState, time_step: float, frame: float) -> float:
        emitter = self.emitter
        if (emitter.start_frame is not None and frame < emitter.start_frame) or (
                emitter.end_frame is not None and frame > emitter.end_frame):
            return 0.0
        position, flow_rate = _interpolate_keyframes(emitter, frame)
        pulse = self._pulse(state.time)
        flow_rate *= pulse
        if flow_rate <= 0.0:
            return 0.0
        if emitter.kind == "line":
            horizontal = _segment_distance(self.world_x, self.world_z, position, emitter.line_end or position)
        else:
            horizontal = torch.hypot(self.world_x - position[0], self.world_z - position[1])
        radius = max(emitter.radius, self.solver.voxel)
        if emitter.elevation is not None:
            distance = torch.sqrt(horizontal ** 2 + (self.world_y - emitter.elevation) ** 2)
            footprint = radial_profile(distance, radius, emitter.profile, self.solver.voxel)
            vertical = 1.0
        else:
            base = self.terrain_heights if emitter.base_height is None else self.terrain_heights.clamp(min=emitter.base_height)
            height_above = self.world_y - base[None]
            vertical_gate = (height_above >= -0.5 * self.solver.voxel).float()
            vertical = (1.0 - height_above / max(self.solver.slab.emitter_height, 1e-3)).clamp(0.0, 1.0) * vertical_gate
            footprint = radial_profile(horizontal, radius, emitter.profile, self.solver.voxel)
        if emitter.bubbling > 0.0:
            footprint = self._bubbling(footprint, position, state.time)
        weights = footprint * vertical * self.solver.fluid
        total = float(weights.sum())
        if total <= 0.0:
            return 0.0
        voxel_volume = self.solver.voxel ** 3
        expansion = weights * (flow_rate / (total * voxel_volume))
        state.expansion = expansion if state.expansion is None else state.expansion + expansion
        source = weights / weights.max()
        state.density = (state.density + expansion * time_step).clamp(max=1.0)
        if state.coldness is not None:
            state.coldness = (state.coldness + expansion * time_step).clamp(max=1.0)
        jet = self._pulse(state.time, emitter.pulse_velocity_depth)
        velocity_x, velocity_z = emitter.velocity[0] * jet, emitter.velocity[1] * jet
        if velocity_x != 0.0 or velocity_z != 0.0:
            response = 1.0 - torch.exp(-time_step * emitter.velocity_response * source)
            padded = torch.nn.functional.pad(response, (1, 1))
            face_response_x = torch.maximum(padded[:, :, :-1], padded[:, :, 1:])
            padded = torch.nn.functional.pad(response, (0, 0, 1, 1))
            face_response_z = torch.maximum(padded[:, :-1], padded[:, 1:])
            state.velocity_x = state.velocity_x + (velocity_x - state.velocity_x) * face_response_x
            state.velocity_z = state.velocity_z + (velocity_z - state.velocity_z) * face_response_z
        return flow_rate * time_step

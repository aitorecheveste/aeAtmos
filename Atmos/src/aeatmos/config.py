from __future__ import annotations

import json
import math
import types
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

BoundaryKind = Literal["closed", "open"]
Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]


class ConfigError(ValueError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass
class DomainConfig:
    origin_x: float
    origin_z: float
    size_x: float
    size_z: float
    resolution_x: int

    def __post_init__(self) -> None:
        _require(self.size_x > 0 and self.size_z > 0, "domain size_x and size_z must be > 0")
        _require(self.resolution_x >= 8, "domain resolution_x must be >= 8")
        cells_z = self.size_z / self.cell_size
        _require(
            abs(cells_z - round(cells_z)) < 1e-6 and round(cells_z) >= 1,
            f"domain size_z ({self.size_z}) must be a whole number of cells of size {self.cell_size}",
        )

    @property
    def cell_size(self) -> float:
        return self.size_x / self.resolution_x

    @property
    def resolution_z(self) -> int:
        return round(self.size_z / self.cell_size)

    @property
    def grid_shape(self) -> tuple[int, int]:
        return self.resolution_z, self.resolution_x


@dataclass
class BoundaryConfig:
    x_min: BoundaryKind = "closed"
    x_max: BoundaryKind = "closed"
    z_min: BoundaryKind = "closed"
    z_max: BoundaryKind = "closed"


@dataclass
class PhysicsConfig:
    reduced_gravity: float = 0.5
    friction: float = 0.02
    eddy_viscosity: float = 0.003
    dry_threshold: float = 1e-4
    cfl: float = 0.4
    advection_order: Literal[1, 2] = 2
    velocity_clamp: float = 0.5
    vorticity_confinement: float = 0.05
    noise_forcing: float = 0.05
    noise_scale: float = 0.25
    warming_rate: float = 0.1
    evaporation_rate: float = 0.002
    shear_evaporation_rate: float = 0.0005

    def __post_init__(self) -> None:
        _require(self.reduced_gravity > 0, "physics reduced_gravity must be > 0")
        _require(0 < self.cfl <= 1, "physics cfl must be in (0, 1]")
        _require(0 < self.velocity_clamp <= 1, "physics velocity_clamp must be in (0, 1]")
        _require(self.dry_threshold > 0, "physics dry_threshold must be > 0")
        _require(self.noise_scale > 0, "physics noise_scale must be > 0")
        for name in ("friction", "eddy_viscosity", "vorticity_confinement", "noise_forcing", "warming_rate",
                     "evaporation_rate", "shear_evaporation_rate"):
            _require(getattr(self, name) >= 0, f"physics {name} must be >= 0")


@dataclass
class BoxTerrain:
    center: Vec2
    size: Vec2
    height: float
    kind: Literal["box"] = "box"

    def __post_init__(self) -> None:
        _require(self.size[0] > 0 and self.size[1] > 0, "box terrain size must be > 0")


@dataclass
class StepTerrain:
    axis: Literal["x", "z"]
    position: float
    height_min_side: float
    height_max_side: float
    kind: Literal["step"] = "step"


@dataclass
class ExrTerrain:
    path: str
    kind: Literal["exr"] = "exr"


@dataclass
class CylinderTerrain:
    """Solid cylinder, or a bowl when inner_radius > 0 (wall from inner_radius to radius, floor at inner_height)."""
    center: Vec2
    radius: float
    height: float
    inner_radius: float = 0.0
    inner_height: float = 0.0
    kind: Literal["cylinder"] = "cylinder"

    def __post_init__(self) -> None:
        _require(self.radius > 0 and self.height > 0, "cylinder radius and height must be > 0")
        _require(0 <= self.inner_radius < self.radius, "cylinder inner_radius must be in [0, radius)")
        _require(0 <= self.inner_height <= self.height, "cylinder inner_height must be in [0, height]")


TerrainFeature = Union[BoxTerrain, StepTerrain, ExrTerrain, CylinderTerrain]


@dataclass
class EmitterKeyframe:
    frame: float
    position: Vec2
    flow_rate: float

    def __post_init__(self) -> None:
        _require(self.flow_rate >= 0, "emitter keyframe flow_rate must be >= 0")


@dataclass
class EmitterConfig:
    kind: Literal["disc", "line", "mask"]
    flow_rate: float
    position: Vec2 = (0.0, 0.0)
    radius: float = 0.1
    line_end: Vec2 | None = None
    mask_path: str | None = None
    velocity: Vec2 = (0.0, 0.0)
    coldness: float = 1.0
    profile: Literal["parabolic", "flat"] = "parabolic"
    bubbling: float = 0.0
    bubble_rate: float = 6.0
    bubble_size: float = 0.05
    bubble_life: float = 0.4
    start_frame: float | None = None
    end_frame: float | None = None
    keyframes: list[EmitterKeyframe] = field(default_factory=list)
    elevation: float | None = None
    base_height: float | None = None
    pulse_rate: float = 0.0
    pulse_depth: float = 0.0
    pulse_velocity_depth: float = 0.0
    velocity_response: float = 10.0

    def __post_init__(self) -> None:
        _require(self.flow_rate >= 0, "emitter flow_rate (m^3/s) must be >= 0")
        _require(self.elevation is None or self.elevation >= 0, "emitter elevation must be >= 0")
        _require(self.base_height is None or self.base_height >= 0, "emitter base_height must be >= 0")
        _require(self.pulse_rate >= 0 and 0 <= self.pulse_depth <= 1 and 0 <= self.pulse_velocity_depth <= 1,
                 "emitter pulse_rate must be >= 0 and pulse_depth, pulse_velocity_depth in [0, 1]")
        _require(self.velocity_response > 0, "emitter velocity_response (1/s) must be > 0")
        _require(self.radius > 0, "emitter radius must be > 0")
        _require(0 <= self.bubbling <= 1, "emitter bubbling must be in [0, 1]")
        _require(self.bubble_rate > 0 and self.bubble_size > 0 and self.bubble_life > 0,
                 "emitter bubble_rate, bubble_size and bubble_life must be > 0")
        _require(0 <= self.coldness <= 1, "emitter coldness must be in [0, 1]")
        if self.kind == "line":
            _require(self.line_end is not None, "line emitter needs line_end")
        if self.kind == "mask":
            _require(bool(self.mask_path), "mask emitter needs mask_path")
        if self.start_frame is not None and self.end_frame is not None:
            _require(self.end_frame >= self.start_frame, "emitter end_frame must be >= start_frame")
        frames = [keyframe.frame for keyframe in self.keyframes]
        _require(frames == sorted(frames), "emitter keyframes must be sorted by frame")


@dataclass
class ObstacleKeyframe:
    frame: float
    position: Vec2
    elevation: float = 0.0
    rotation: Vec3 = (0.0, 0.0, 0.0)


@dataclass
class ObstacleConfig:
    size: Vec2
    height: float
    keyframes: list[ObstacleKeyframe]
    kind: Literal["box", "cylinder", "sphere", "capsule"] = "box"
    pivot: Vec3 = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        _require(self.size[0] > 0 and self.size[1] > 0, "obstacle size must be > 0")
        _require(self.height > 0, "obstacle height must be > 0")
        if self.kind == "capsule":
            _require(self.height >= self.size[0], "capsule height must be >= its diameter (size[0])")
        _require(len(self.keyframes) >= 1, "obstacle needs at least one keyframe")
        frames = [keyframe.frame for keyframe in self.keyframes]
        _require(frames == sorted(frames), "obstacle keyframes must be sorted by frame")


IDENTITY_MATRIX = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


@dataclass
class MeshObstacleConfig:
    """Closed triangle mesh as a solid: one OBJ (static) or an OBJ sequence with #### or %04d (animated, e.g. from
    Nuke's WriteGeo). A point p of the file lands in the sim at transform @ (scale * p) (4x4 row-major), so `scale`
    converts scene units to metres and `transform` places the scene in the sim frame. The file for sim frame f is
    f + frame_offset (held outside the available range). An animated mesh with the same vertex count in every file
    also pushes the fog with its vertex velocities. `fill`: "solid" fills the inside (needs a closed mesh), "shell"
    makes a surface a few voxels thick (open meshes: a character with holes, a floor card), "auto" picks solid when
    the mesh is closed."""
    path: str
    scale: float = 1.0
    transform: list[float] = field(default_factory=lambda: list(IDENTITY_MATRIX))
    frame_offset: float = 0.0
    static: bool = False
    samples_per_frame: int = 4
    fill: Literal["auto", "solid", "shell"] = "auto"

    def __post_init__(self) -> None:
        _require(bool(self.path), "mesh obstacle needs a path")
        _require(self.scale > 0, "mesh obstacle scale must be > 0")
        _require(len(self.transform) == 16, "mesh obstacle transform must have 16 numbers (4x4 row-major)")
        _require(self.samples_per_frame >= 1, "mesh obstacle samples_per_frame must be >= 1")


@dataclass
class FanConfig:
    """Air jet that drags the fog: speed decays along the axis as the jet widens (momentum conservation)."""
    position: Vec3
    direction: Vec3
    radius: float
    speed: float
    length: float = 1.5
    spread: float = 0.15
    start_frame: float | None = None
    end_frame: float | None = None

    def __post_init__(self) -> None:
        _require(self.radius > 0 and self.length > 0 and self.speed >= 0 and self.spread >= 0,
                 "fan radius and length must be > 0, speed and spread >= 0")
        _require(any(abs(component) > 0 for component in self.direction), "fan direction must not be zero")


@dataclass
class InitialFogRegion:
    x_range: Vec2
    z_range: Vec2
    depth: float
    coldness: float = 1.0
    depth_noise: float = 0.0
    noise_scale: float = 0.3
    edge: float = 0.0
    density: float = 1.0
    density_noise: float = 0.0

    def __post_init__(self) -> None:
        _require(0 <= self.depth_noise <= 1, "initial fog depth_noise must be in [0, 1]")
        _require(0 < self.density <= 1 and 0 <= self.density_noise <= 1,
                 "initial fog density must be in (0, 1] and density_noise in [0, 1]")
        _require(self.noise_scale > 0 and self.edge >= 0, "initial fog noise_scale must be > 0 and edge >= 0")
        _require(self.x_range[1] > self.x_range[0], "initial fog x_range must be increasing")
        _require(self.z_range[1] > self.z_range[0], "initial fog z_range must be increasing")
        _require(self.depth > 0, "initial fog depth must be > 0")
        _require(0 <= self.coldness <= 1, "initial fog coldness must be in [0, 1]")


@dataclass
class SlabConfig:
    """Local 3D cold-smoke simulation over the floor (hero mode). A negative buoyancy makes the carried field rise
    (hot steam or smoke); with thermal on, that field is then the excess heat rather than the coldness."""
    voxel_size: float = 0.025
    height: float = 0.6
    buoyancy: float = 0.5
    vorticity_confinement: float = 0.15
    pressure_iterations: int = 200
    pressure_tolerance: float = 1e-3
    pressure_solver: Literal["mgpcg", "pcg"] = "mgpcg"
    dissipation: float = 0.02
    thinning: float = 0.01
    emitter_height: float = 0.12
    cfl: float = 0.5
    top: Literal["open", "closed"] = "open"
    density_limiter: Literal["van_leer", "superbee"] = "van_leer"
    turbulence: float = 0.0
    turbulence_scale: float = 0.3
    turbulence_speed: float = 0.4
    turbulence_max_speed: float = 0.2
    sponge_width: float = 0.15
    sponge_rate: float = 6.0
    thermal: bool = False
    warming_rate: float = 0.12
    dew_point: float = 0.35
    evaporation_rate: float = 2.0
    max_speed: float = 3.0
    upres: int = 1
    upres_height: float = 0.25
    upres_turbulence: float = 1.0
    upres_scale: float = 0.15
    air_drag: float = 0.0
    viscosity: float = 0.0

    def __post_init__(self) -> None:
        _require(0.005 <= self.voxel_size <= 0.2, "slab voxel_size must be in [0.005, 0.2] m")
        _require(self.turbulence >= 0 and self.turbulence_scale > 0, "slab turbulence must be >= 0 and turbulence_scale > 0")
        _require(self.turbulence_max_speed > 0, "slab turbulence_max_speed must be > 0")
        _require(self.height >= 4 * self.voxel_size, "slab height must span at least 4 voxels")
        _require(self.pressure_iterations >= 1, "slab pressure_iterations must be >= 1")
        _require(0 < self.pressure_tolerance < 1, "slab pressure_tolerance must be in (0, 1)")
        _require(self.viscosity >= 0, "slab viscosity (m^2/s) must be >= 0")
        _require(0 < self.cfl <= 3, "slab cfl must be in (0, 3]")
        _require(self.max_speed > 0, "slab max_speed must be > 0")
        _require(self.upres in (1, 2), "slab upres must be 1 (off) or 2")
        _require(self.upres_height > 0 and self.upres_turbulence >= 0 and self.upres_scale > 0,
                 "slab upres_height and upres_scale must be > 0, upres_turbulence >= 0")
        for name in ("vorticity_confinement", "dissipation", "thinning", "emitter_height", "air_drag"):
            _require(getattr(self, name) >= 0, f"slab {name} must be >= 0")


@dataclass
class OutputConfig:
    frames: int = 100
    start_frame: int = 1
    fps: float = 24.0
    precision: Literal["half", "float"] = "half"
    advect_period: int = 24
    seed: int = 0
    vdb: bool = False
    vdb_transform: list[float] = field(default_factory=lambda: list(IDENTITY_MATRIX))

    def __post_init__(self) -> None:
        _require(self.frames >= 1, "output frames must be >= 1")
        _require(len(self.vdb_transform) == 16, "output vdb_transform must have 16 numbers (sim to scene, 4x4 row-major)")
        _require(self.fps > 0, "output fps must be > 0")
        _require(self.advect_period >= 2, "output advect_period must be >= 2")


@dataclass
class SimConfig:
    name: str
    domain: DomainConfig
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    boundaries: BoundaryConfig = field(default_factory=BoundaryConfig)
    terrain: list[TerrainFeature] = field(default_factory=list)
    emitters: list[EmitterConfig] = field(default_factory=list)
    obstacles: list[ObstacleConfig] = field(default_factory=list)
    meshes: list[MeshObstacleConfig] = field(default_factory=list)
    fans: list[FanConfig] = field(default_factory=list)
    initial_fog: list[InitialFogRegion] = field(default_factory=list)
    output: OutputConfig = field(default_factory=OutputConfig)
    slab: SlabConfig | None = None
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    description: str = ""

    def __post_init__(self) -> None:
        _require(bool(self.name.strip()), "config name must not be empty")
        _require(
            bool(self.emitters) or bool(self.initial_fog),
            "config needs at least one emitter or initial_fog region",
        )

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))

    def resolve_paths(self, base_dir: str | Path) -> SimConfig:
        """Make every file path absolute (relative ones are relative to `base_dir`), so the config can be saved
        into a cache version and re-run from there, e.g. on a farm."""
        base = Path(base_dir).resolve()

        def absolute(path: str) -> str:
            return str(path if Path(path).is_absolute() else base / path)

        for feature in self.terrain:
            if isinstance(feature, ExrTerrain):
                feature.path = absolute(feature.path)
        for emitter in self.emitters:
            if emitter.mask_path:
                emitter.mask_path = absolute(emitter.mask_path)
        for mesh in self.meshes:
            mesh.path = absolute(mesh.path)
        return self

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return output_path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimConfig:
        return _build(cls, data, "config")

    @classmethod
    def load(cls, path: str | Path) -> SimConfig:
        config_path = Path(path)
        try:
            data = json.loads(config_path.read_text())
        except json.JSONDecodeError as error:
            raise ConfigError(f"{config_path}: invalid JSON ({error})") from error
        try:
            return cls.from_dict(data)
        except ConfigError as error:
            raise ConfigError(f"{config_path}: {error}") from error


_TERRAIN_KINDS: dict[str, type] = {
    "box": BoxTerrain, "step": StepTerrain, "exr": ExrTerrain, "cylinder": CylinderTerrain,
}


def _to_plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    return value


def _convert(annotation: Any, value: Any, location: str) -> Any:
    origin = get_origin(annotation)
    arguments = get_args(annotation)

    if annotation is TerrainFeature:
        _require(isinstance(value, dict), f"{location} must be an object")
        kind = value.get("kind")
        _require(kind in _TERRAIN_KINDS, f"{location}.kind must be one of {sorted(_TERRAIN_KINDS)}, got {kind!r}")
        return _build(_TERRAIN_KINDS[kind], value, location)
    if origin in (Union, types.UnionType):
        if value is None:
            _require(type(None) in arguments, f"{location} must not be null")
            return None
        non_null = [argument for argument in arguments if argument is not type(None)]
        return _convert(non_null[0], value, location)
    if origin is Literal:
        _require(value in arguments, f"{location} must be one of {list(arguments)}, got {value!r}")
        return value
    if origin is list:
        _require(isinstance(value, list), f"{location} must be a list")
        return [_convert(arguments[0], item, f"{location}[{index}]") for index, item in enumerate(value)]
    if origin is tuple:
        _require(isinstance(value, (list, tuple)) and len(value) == len(arguments),
                 f"{location} must be a list of {len(arguments)} numbers")
        return tuple(_convert(argument, item, location) for argument, item in zip(arguments, value))
    if is_dataclass(annotation):
        return _build(annotation, value, location)
    if annotation is float:
        _require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
                 f"{location} must be a finite number")
        return float(value)
    if annotation is int:
        _require(isinstance(value, int) and not isinstance(value, bool), f"{location} must be an integer")
        return value
    if annotation is str:
        _require(isinstance(value, str), f"{location} must be a string")
        return value
    return value


def _build(cls: type, data: Any, location: str) -> Any:
    _require(isinstance(data, dict), f"{location} must be an object")
    hints = get_type_hints(cls)
    known_names = {config_field.name for config_field in fields(cls)}
    unknown = sorted(set(data) - known_names)
    _require(not unknown, f"{location} has unknown keys {unknown}; allowed: {sorted(known_names)}")
    kwargs = {
        name: _convert(hints[name], value, f"{location}.{name}")
        for name, value in data.items()
    }
    try:
        return cls(**kwargs)
    except TypeError as error:
        raise ConfigError(f"{location}: {error}") from error
    except ConfigError as error:
        raise ConfigError(f"{location}: {error}") from error

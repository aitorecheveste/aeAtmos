"""Plug & play: a preset, six physical controls and the Nuke set turned into a full sim config and render look.

Standard library only (the gizmo imports it inside Nuke). The presets in presets/*.json are drawn on the 2.4 m
showcase set; here they are re-placed on the artist's fog zone (the sim frame of aeatmos.scene_input, in metres):
- positions (emitters without a source, fans, initial fog, the window) keep their place as fractions of the zone;
- with a source (an Axis), the first emitter sits on it, its jet points along the Axis forward (-Z) and the other
  emitters (and a line source's length) keep their layout, turned with it and scaled with the zone; elevated
  sources take the Axis height;
- the showcase's own props and terrain are left out (the artist's geometry replaces them); a dropped box becomes a
  dust burst on the source at `impact_frame`.
Controls (docs/simple-controls.md): amount, height (m), speed, agitation (0-1), lifetime (s), wind and quality.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRESETS_DIR = PROJECT_ROOT / "presets"
BASE_LOOK = PROJECT_ROOT / "nuke" / "lookdev" / "smoke_look.json"
SHOWCASE_DOMAIN = {"origin_x": -1.2, "origin_z": -1.2, "size_x": 2.4, "size_z": 2.4}
QUALITY_CELLS = {"preview": 80, "medium": 140, "final": 220}
BURST_VOLUME = 0.006
BURST_FRAMES = 4.0
DEFAULT_IMPACT_FRAME = 86.0


@dataclass
class Controls:
    amount: float = 1.0
    height: float | None = None
    speed: float = 1.0
    agitation: float = 0.5
    lifetime: float | None = None
    wind_direction: float = 0.0
    wind_speed: float = 0.0
    quality: str = "preview"
    brightness: float = 1.0
    opacity: float = 1.0
    wispiness: float = 1.0
    impact_frame: float = DEFAULT_IMPACT_FRAME


@dataclass
class SceneInput:
    """The set in the sim frame (metres): zone size, an optional source (position and forward direction), meshes
    and tracked obstacles in config form, an optional key light direction and HDRI lighting."""
    size_x: float = 2.4
    size_z: float = 2.4
    source_position: list | None = None
    source_forward: list | None = None
    meshes: list = field(default_factory=list)
    obstacles: list = field(default_factory=list)
    light_direction: list | None = None
    hdri_lighting: dict | None = None
    frames: int = 100
    start_frame: int = 1
    fps: float = 24.0
    vdb: bool = False
    sim_to_world: list | None = None


def preset_names() -> list[str]:
    return sorted(path.stem for path in PRESETS_DIR.glob("*.json") if "label" in json.loads(path.read_text()))


def load_preset(name: str) -> dict:
    return json.loads((PRESETS_DIR / f"{name}.json").read_text())


def preset_labels() -> dict[str, str]:
    return {name: load_preset(name)["label"] for name in preset_names()}


def reference_height(preset: dict) -> float:
    """The preset's characteristic fog thickness (the 'height' control's default)."""
    depths = [region["depth"] for region in preset.get("initial_fog", [])]
    elevations = [emitter["elevation"] for emitter in preset.get("emitters", []) if emitter.get("elevation") is not None]
    if depths:
        return max(depths)
    if elevations:
        return max(elevations)
    return float(preset["slab"].get("emitter_height", 0.1))


def reference_lifetime(preset: dict) -> float | None:
    """Seconds the fog lasts before warming up / thinning (the 'lifetime' control's default); None if it never does."""
    slab = preset["slab"]
    rate = slab.get("warming_rate") if slab.get("thermal", False) else None
    rate = rate if rate else slab.get("dissipation")
    return 1.0 / rate if rate else None


def _rotate(vector: list, angle: float) -> list:
    """Rotate (x, z) about +Y by `angle` radians, counter-clockwise seen from above (x towards -z)."""
    cosine, sine = math.cos(angle), math.sin(angle)
    return [cosine * vector[0] + sine * vector[1], -sine * vector[0] + cosine * vector[1]]


def _heading(vector: list) -> float:
    return math.atan2(-vector[1], vector[0])


class _Placement:
    def __init__(self, preset: dict, scene: SceneInput) -> None:
        self.source = preset.get("domain", SHOWCASE_DOMAIN)
        self.scene = scene

    def fraction_point(self, x: float, z: float) -> list:
        u = (x - self.source["origin_x"]) / self.source["size_x"]
        v = (z - self.source["origin_z"]) / self.source["size_z"]
        return [(u - 0.5) * self.scene.size_x, (v - 0.5) * self.scene.size_z]

    def scale(self) -> tuple[float, float]:
        return self.scene.size_x / self.source["size_x"], self.scene.size_z / self.source["size_z"]


def _burst_emitter(position: list, fps: float, impact_frame: float, amount: float) -> dict:
    return {"kind": "disc", "position": [round(value, 5) for value in position], "radius": 0.26, "profile": "flat",
            "flow_rate": round(BURST_VOLUME * amount / (BURST_FRAMES / fps), 6),
            "start_frame": impact_frame - 1.0, "end_frame": impact_frame - 1.0 + BURST_FRAMES}


def build_sim(name: str, preset_name: str, controls: Controls, scene: SceneInput) -> dict:
    preset = load_preset(preset_name)
    place = _Placement(preset, scene)
    slab = copy.deepcopy(preset["slab"])
    height_factor = (controls.height / reference_height(preset)) if controls.height else 1.0
    lifetime_reference = reference_lifetime(preset)
    lifetime_factor = (lifetime_reference / controls.lifetime) if (controls.lifetime and lifetime_reference) else 1.0
    agitation_factor = 2.0 * min(max(controls.agitation, 0.0), 1.0)
    speed = max(controls.speed, 0.0)

    longer = max(scene.size_x, scene.size_z)
    cells_x = max(8, round(scene.size_x / (longer / QUALITY_CELLS.get(controls.quality, QUALITY_CELLS["preview"]))))
    voxel = scene.size_x / cells_x
    size_z = max(8, round(scene.size_z / voxel)) * voxel
    slab_height = max(slab.get("height", 0.6) * height_factor, 4 * voxel)
    slab.update(voxel_size=voxel, height=round(slab_height, 5))
    if controls.quality != "final":
        slab["upres"] = 1
    elif int(slab.get("upres", 1)) < 2:
        slab["upres"] = 2
    for key in ("emitter_height", "upres_height"):
        if key in slab:
            slab[key] = slab[key] * height_factor
    if "buoyancy" in slab:
        slab["buoyancy"] = slab["buoyancy"] * speed * speed
    slab["max_speed"] = max(slab.get("max_speed", 2.0), 2.0) * max(speed, 1.0)
    if "turbulence_max_speed" in slab:
        slab["turbulence_max_speed"] = slab["turbulence_max_speed"] * max(speed, 1e-3)
    for key in ("turbulence", "vorticity_confinement"):
        if key in slab:
            slab[key] = slab[key] * agitation_factor
    for key in ("warming_rate", "evaporation_rate", "dissipation", "thinning", "shear_evaporation_rate"):
        if key in slab:
            slab[key] = slab[key] * lifetime_factor

    emitters = copy.deepcopy(preset.get("emitters", []))
    if any(prop.get("type") == "falling_box" for prop in preset.get("props", [])):
        anchor = scene.source_position or [0.0, 0.0, 0.0]
        emitters = [_burst_emitter([anchor[0], anchor[2]], scene.fps, controls.impact_frame, controls.amount)]
    else:
        reference = next((emitter["velocity"] for emitter in emitters if any(emitter.get("velocity", [0, 0]))), [1.0, 0.0])
        turn = 0.0
        if scene.source_position is not None and scene.source_forward is not None and emitters:
            forward = [scene.source_forward[0], scene.source_forward[2]]
            if math.hypot(*forward) > 1e-6:
                turn = _heading(forward) - _heading(reference)
        anchor_original = emitters[0]["position"] if emitters else [0.0, 0.0]
        spread = min(place.scale())
        for index, emitter in enumerate(emitters):
            if scene.source_position is not None:
                offset = _rotate([spread * (emitter["position"][0] - anchor_original[0]),
                                  spread * (emitter["position"][1] - anchor_original[1])], turn)
                emitter["position"] = [scene.source_position[0] + offset[0], scene.source_position[2] + offset[1]]
                if emitter.get("line_end"):
                    end = _rotate([spread * (emitter["line_end"][0] - anchor_original[0]),
                                   spread * (emitter["line_end"][1] - anchor_original[1])], turn)
                    emitter["line_end"] = [scene.source_position[0] + end[0], scene.source_position[2] + end[1]]
                if emitter.get("elevation") is not None and index == 0:
                    emitter["elevation"] = max(scene.source_position[1], 0.0)
                elif emitter.get("elevation") is None and index == 0 and scene.source_position[1] > 0.0:
                    emitter["base_height"] = scene.source_position[1]
            else:
                emitter["position"] = place.fraction_point(*emitter["position"])
                if emitter.get("line_end"):
                    emitter["line_end"] = place.fraction_point(*emitter["line_end"])
                if emitter.get("elevation") is not None:
                    emitter["elevation"] = emitter["elevation"] * height_factor
            if emitter.get("velocity"):
                emitter["velocity"] = [value * speed for value in _rotate(emitter["velocity"], turn)]
            emitter["flow_rate"] = emitter["flow_rate"] * controls.amount
            if "bubbling" in emitter:
                emitter["bubbling"] = min(emitter["bubbling"] * agitation_factor, 1.0)
            if emitter.get("kind") == "disc" and scene.source_position is None and emitter.get("radius", 0) > 1.0:
                emitter["radius"] = emitter["radius"] * max(place.scale())

    initial_fog = []
    for region in copy.deepcopy(preset.get("initial_fog", [])):
        low = place.fraction_point(region["x_range"][0], region["z_range"][0])
        high = place.fraction_point(region["x_range"][1], region["z_range"][1])
        region.update(x_range=[low[0], high[0]], z_range=[low[1], high[1]])
        region["depth"] = region["depth"] * height_factor * controls.amount
        region["depth"] = min(region["depth"], slab["height"])
        initial_fog.append(region)

    fans = []
    for fan in copy.deepcopy(preset.get("fans", [])):
        point = place.fraction_point(fan["position"][0], fan["position"][2])
        fan["position"] = [point[0], fan["position"][1] * height_factor, point[1]]
        fan["speed"] = fan["speed"] * speed
        fan["radius"] = fan["radius"] * max(place.scale())
        fan["length"] = fan["length"] * max(place.scale())
        fans.append(fan)
    if controls.wind_speed > 0.0:
        angle = math.radians(controls.wind_direction)
        direction = [math.cos(angle), 0.0, -math.sin(angle)]
        diagonal = math.hypot(scene.size_x, scene.size_z)
        fans.append({"position": [-0.5 * diagonal * direction[0], 0.5 * slab["height"], -0.5 * diagonal * direction[2]],
                     "direction": direction, "radius": 0.6 * diagonal, "speed": controls.wind_speed,
                     "length": 1.3 * diagonal, "spread": 0.0})

    if not emitters and not initial_fog:
        raise ValueError(f"preset {preset_name} has no source of fog")
    config = {
        "name": name,
        "description": f"{preset['label']} (plug & play): {preset.get('description', '')}",
        "domain": {"origin_x": -0.5 * scene.size_x, "origin_z": -0.5 * size_z, "size_x": scene.size_x,
                   "size_z": size_z, "resolution_x": cells_x},
        "boundaries": preset.get("boundaries", {"x_min": "open", "x_max": "open", "z_min": "open", "z_max": "open"}),
        "slab": slab,
        "emitters": emitters,
        "initial_fog": initial_fog,
        "fans": fans,
        "obstacles": list(scene.obstacles),
        "meshes": list(scene.meshes),
        "output": {"frames": int(scene.frames), "start_frame": int(scene.start_frame), "fps": float(scene.fps),
                   "vdb": bool(scene.vdb), **({"vdb_transform": list(scene.sim_to_world)} if scene.sim_to_world else {})},
    }
    return config


def build_look(preset_name: str, controls: Controls, scene: SceneInput, voxel: float | None = None) -> dict:
    """Flat dict of render kernel parameters for the preset, the look controls and the scene's light."""
    base = json.loads(BASE_LOOK.read_text())
    preset = load_preset(preset_name)
    place = _Placement(preset, scene)
    look = dict(base.get("kernel", {}))
    look.update(base.get("slabKernel", {}))
    look["lightDir"] = preset.get("look_scene", {}).get("lightDir", base.get("lightDir", [-0.65, 0.7, -0.3]))
    look.update(copy.deepcopy(preset.get("look", {})))
    if "windowCentre" in look:
        point = place.fraction_point(look["windowCentre"][0], look["windowCentre"][2])
        look["windowCentre"] = [point[0], look["windowCentre"][1], point[1]]
    if scene.light_direction is not None:
        look["lightDir"] = list(scene.light_direction)
    if scene.hdri_lighting:
        look.update(normalised_hdri(scene.hdri_lighting, look.get("lightIntensity", 9.0)))
    look["lightIntensity"] = look.get("lightIntensity", 9.0) * controls.brightness
    look["ambientIntensity"] = look.get("ambientIntensity", 0.35) * controls.brightness
    look["density"] = look.get("density", 50.0) * controls.opacity
    look["smokeAmount"] = look.get("smokeAmount", 1.0) * controls.wispiness
    agitation_factor = 2.0 * min(max(controls.agitation, 0.0), 1.0)
    look["smokeCalm"] = min(max(look.get("smokeCalm", 0.0) * (2.0 - agitation_factor), 0.0), 1.0)
    if voxel is not None:
        preset_voxel = preset["slab"].get("voxel_size", 0.0125)
        look["stepSize"] = look.get("stepSize", 0.006) * min(max(voxel / preset_voxel, 0.5), 3.0)
    return look


def normalised_hdri(lighting: dict, key_intensity: float) -> dict:
    """HDRI lighting at the look's exposure: an HDRI's absolute values can be orders of magnitude off the look's
    units, so everything is scaled by one factor that gives its sun the preset's key intensity (the HDRI's colours
    and sun/sky balance are kept; `brightness` still acts on top)."""
    factor = key_intensity / max(float(lighting.get("lightIntensity", 0.0)), 1e-9)
    result = {key: lighting[key] for key in ("lightDir", "lightColour") if key in lighting}
    result["lightIntensity"] = key_intensity
    for key in ("skyColour", "groundColour"):
        if key in lighting:
            result[key] = [value * factor for value in lighting[key]]
    result["ambientIntensity"] = float(lighting.get("ambientIntensity", 1.0))
    return result


def build(name: str, preset_name: str, controls: Controls, scene: SceneInput) -> tuple[dict, dict]:
    sim = build_sim(name, preset_name, controls, scene)
    return sim, build_look(preset_name, controls, scene, sim["slab"]["voxel_size"])

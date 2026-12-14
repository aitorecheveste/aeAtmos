"""Plug & play side of the aeAtmos gizmo: the Nuke set (camera, fog zone Card, source Axis, collision geometry, plate
matte, lights) and the main controls become a sim config and a look (aeatmos.plugplay), and the camera and lights
are linked live into the sim frame.

Group inputs: 0 depth (image with depth.Z), 1 camera, 2 zone (a Card on the floor), 3 source (Axis), 4 geometry
(collision, static or animated), 5 matte (plate matte of something walking through), 6 lights (DirectLight and up
to two Spotlights, or a Scene of them).
"""
import json
import os
import subprocess
import sys

import nuke

_SOURCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SOURCE not in sys.path:
    sys.path.insert(0, _SOURCE)
from aeatmos import artist_settings, plugplay  # noqa: E402
from aeatmos.scene_input import UNITS, Zone, track_matte, zone_from_card, zone_from_size  # noqa: E402
from scene_export import camera_samples, export_geometry, measure_matte, node_world_matrix  # noqa: E402

INPUTS = ("depth", "camera", "zone", "source", "geometry", "matte", "lights")
QUALITIES = ("preview", "medium", "final")
UNIT_NAMES = ("m", "dm", "cm", "mm", "in", "ft", "custom")
KERNEL = "aeAtmosRender"
SPOT_GAIN = 8.0
LIVE_LOOK = {"lightIntensity": "brightness", "ambientIntensity": "brightness", "density": "opacity",
             "smokeAmount": "wispiness"}


def _script(call):
    return "import plugplay_nuke; plugplay_nuke.%s(nuke.thisNode())" % call


def add_artist_controls(group, tab):
    defaults = plugplay.Controls()
    for control in artist_settings.CONTROLS:
        if control.tab != tab:
            continue
        if control.name == "quality":
            knob = nuke.Enumeration_Knob(control.name, control.label, list(QUALITIES))
        else:
            knob = nuke.Double_Knob(control.name, control.label)
            if control.bounds:
                knob.setRange(*control.bounds)
        knob.setTooltip(control.tooltip)
        knob.setValue(getattr(defaults, control.name) or 0)
        group.addKnob(knob)


def add_main_knobs(group):
    labels = plugplay.preset_labels()
    group.addKnob(nuke.Tab_Knob("aeatmos_tab", "Main"))
    preset = nuke.Enumeration_Knob("preset", "Preset", sorted(labels.values()))
    preset.setValue(labels["dry_ice_burst"])
    preset.setTooltip(artist_settings.PRESET_TOOLTIP)
    group.addKnob(preset)
    summary = nuke.Text_Knob("preset_summary", "Preset base", "")
    summary.setFlag(nuke.STARTLINE)
    group.addKnob(summary)
    add_artist_controls(group, "Main")


def add_motion_knobs(group):
    group.addKnob(nuke.Tab_Knob("motion_tab", "Motion"))
    add_artist_controls(group, "Motion")
    apply_preset_defaults(group)


def add_setup_knobs(group):
    group.addKnob(nuke.Tab_Knob("setup_tab", "Setup"))
    add_artist_controls(group, "Setup")
    group.addKnob(nuke.Enumeration_Knob("units", "scene units", list(UNIT_NAMES)))
    group.addKnob(nuke.Double_Knob("custom_units", "metres per unit"))
    group["custom_units"].setValue(1.0)
    group["custom_units"].setVisible(False)
    group.addKnob(nuke.Array_Knob("zone_size", "zone size (no Card)", 2))
    group["zone_size"].setValue([2.4, 2.4])
    group["zone_size"].setTooltip("Width and depth of the fog zone, in scene units, when no Card is connected")
    group.addKnob(nuke.Double_Knob("matte_height", "matte obstacle height (m)"))
    group["matte_height"].setValue(1.7)
    group.addKnob(nuke.Boolean_Knob("animated_geometry", "animated geometry"))
    group["animated_geometry"].setValue(True)
    group.addKnob(nuke.Boolean_Knob("write_vdb", "write VDB"))
    group.addKnob(nuke.Int_Knob("first_frame", "frame range"))
    group.addKnob(nuke.Int_Knob("last_frame", ""))
    group["last_frame"].clearFlag(nuke.STARTLINE)
    group["first_frame"].setValue(int(nuke.root()["first_frame"].value()))
    group["last_frame"].setValue(int(nuke.root()["last_frame"].value()))


def add_look_knobs(group):
    group.addKnob(nuke.Tab_Knob("look_main_tab", "Look"))
    add_artist_controls(group, "Look")
    group.addKnob(nuke.File_Knob("hdri", "HDRI (lat-long)"))
    group.addKnob(nuke.Double_Knob("hdri_yaw", "HDRI rotation"))
    group["hdri_yaw"].setRange(-180.0, 180.0)
    group.addKnob(nuke.PyScript_Knob("light_from_hdri", "Light from HDRI", _script("light_from_hdri")))
    group.addKnob(nuke.Double_Knob("spot_gain", "spotlight gain"))
    group["spot_gain"].setRange(0.0, 50.0)
    group["spot_gain"].setValue(SPOT_GAIN)
    group.addKnob(nuke.PyScript_Knob("update_scene", "Update camera and lights", _script("link_scene")))
    group.addKnob(nuke.String_Knob("hdri_lighting", "hdri lighting"))
    group["hdri_lighting"].setVisible(False)


def add_inputs(group):
    """Input nodes 1-6 (0, depth, is wired to the kernel by the gizmo)."""
    with group:
        for name in INPUTS[1:]:
            nuke.nodes.Input(name=name)


def apply_preset_defaults(group):
    """Height and lifetime take the chosen preset's own values; lifetime is greyed out when it never evaporates."""
    name = preset_name(group)
    preset = plugplay.load_preset(name)
    height = round(plugplay.reference_height(preset), 4)
    lifetime = plugplay.reference_lifetime(preset)
    group["height"].setValue(height)
    summary = group.knob("preset_summary")
    if summary is not None:
        duration = f"{lifetime:.2f}".rstrip("0").rstrip(".") + " s" if lifetime is not None else "preset has no lifetime"
        summary.setValue(f"Height {height:g} m  /  Lifetime: {duration}" if lifetime is not None else
                         f"Height {height:g} m  /  No lifetime control")
        summary.setTooltip(preset["description"])
    group["lifetime"].setEnabled(lifetime is not None)
    if lifetime is not None:
        group["lifetime"].setValue(round(lifetime, 2))
    group["impact_frame"].setVisible(name == "impact_puff")


def preset_name(group):
    labels = plugplay.preset_labels()
    chosen = group["preset"].value()
    return next(name for name, label in labels.items() if label == chosen)


def units(group):
    name = group["units"].value()
    return group["custom_units"].value() if name == "custom" else UNITS[name]


def _input(group, name):
    return group.input(INPUTS.index(name))


def zone(group, frame=None):
    """The fog zone: the Card on input 2 (lying on the floor), or `zone size` around the world origin."""
    frame = group["first_frame"].value() if frame is None else frame
    card = _input(group, "zone")
    factor = units(group)
    if card is not None and ("world_matrix" in card.knobs() or "translate" in card.knobs()):
        matrix = node_world_matrix(card, frame)
        aspect = 1.0
        if "image_aspect" in card.knobs() and card["image_aspect"].value():
            fmt = nuke.root().format()
            aspect = fmt.height() / float(fmt.width()) / fmt.pixelAspect()
        return zone_from_card(matrix, aspect, factor)
    size = group["zone_size"].value()
    return zone_from_size([0.0, 0.0, 0.0], size[0], size[1], factor)


def _zone_to_dict(sim_zone):
    return {"centre": sim_zone.centre, "axes": sim_zone.axes, "units": sim_zone.units,
            "size_x": sim_zone.size_x, "size_z": sim_zone.size_z}


def _zone_from_dict(data):
    return Zone(centre=data["centre"], axes=data["axes"], units=data["units"], size_x=data["size_x"], size_z=data["size_z"])


def controls(group):
    """The sim controls. The look controls (brightness, opacity, wispiness) stay neutral here: they act live on the
    render through expressions (see apply_version_look), not baked into the version."""
    preset = plugplay.load_preset(preset_name(group))
    lifetime = group["lifetime"].value() if plugplay.reference_lifetime(preset) is not None else None
    return plugplay.Controls(
        amount=group["amount"].value(), height=group["height"].value(), speed=group["speed"].value(),
        agitation=group["agitation"].value(), lifetime=lifetime, wind_direction=group["wind_direction"].value(),
        wind_speed=group["wind_speed"].value(), quality=group["quality"].value(), impact_frame=group["impact_frame"].value())


def _lights(group):
    """Light nodes upstream of the lights input: (direct lights, spotlights)."""
    root = _input(group, "lights")
    found, stack, seen = [], [root] if root is not None else [], set()
    while stack:
        node = stack.pop()
        if node is None or node.fullName() in seen:
            continue
        seen.add(node.fullName())
        found.append(node)
        stack.extend(node.input(index) for index in range(node.inputs()))
    direct = [node for node in found if node.Class() in ("DirectLight", "DirectLight1", "Light2", "Light3") and
              ("light_type" not in node.knobs() or node["light_type"].value() == "directional")]
    spots = [node for node in found if node.Class() == "Spotlight" or
             ("light_type" in node.knobs() and node["light_type"].value() == "spot")]
    return direct, spots[:2]


def build_scene(group, version_dir, report=None):
    """SceneInput for plugplay from the inputs; exports geometry into the version folder and tracks the matte."""
    sim_zone = zone(group)
    first, last = int(group["first_frame"].value()), int(group["last_frame"].value())
    scene = plugplay.SceneInput(size_x=sim_zone.size_x, size_z=sim_zone.size_z, frames=last - first + 1,
                                start_frame=first, fps=nuke.root()["fps"].value(), vdb=bool(group["write_vdb"].value()),
                                sim_to_world=sim_zone.sim_to_world_matrix())
    source = _input(group, "source")
    if source is not None and ("world_matrix" in source.knobs() or "translate" in source.knobs()):
        matrix = node_world_matrix(source, first)
        scene.source_position = sim_zone.to_sim([matrix[3], matrix[7], matrix[11]])
        scene.source_forward = sim_zone.direction_to_sim([-matrix[2], -matrix[6], -matrix[10]])
    geometry = _input(group, "geometry")
    if geometry is not None:
        if report:
            report("Exporting collision geometry…")
        animated = bool(group["animated_geometry"].value())
        path = export_geometry(geometry, os.path.join(version_dir, "geo", "geometry.####.obj"), first, last, animated)
        scene.meshes.append({"path": path, "transform": sim_zone.world_to_sim_matrix(), "static": not animated})
    matte = _input(group, "matte")
    camera = _input(group, "camera")
    if matte is not None and camera is not None:
        if report:
            report("Analysing the obstacle matte…")
        bboxes, contacts = measure_matte(matte, first, last)
        fmt = matte.format()
        obstacle = track_matte(bboxes, camera_samples(camera, first, last), fmt.width(), fmt.height(), sim_zone,
                               obstacle_height=group["matte_height"].value(), contacts=contacts)
        if obstacle is not None:
            scene.obstacles.append(obstacle)
    direct, _ = _lights(group)
    if direct:
        matrix = [direct[0]["world_matrix"].valueAt(first, index) for index in range(16)]
        scene.light_direction = sim_zone.direction_to_sim([matrix[2], matrix[6], matrix[10]])
    if group["hdri_lighting"].value():
        lighting = json.loads(group["hdri_lighting"].value())
        lighting["lightDir"] = sim_zone.direction_to_sim(lighting["lightDir"])
        scene.hdri_lighting = lighting
    return scene, sim_zone


def prepare_version(group, version_dir, report=None):
    """Write sim.json, look.json and scene.json of a plug & play version; returns the sim config path."""
    scene, sim_zone = build_scene(group, version_dir, report)
    name = group["cache_name"].value() or group.name()
    sim, look = plugplay.build(name, preset_name(group), controls(group), scene)
    with open(os.path.join(version_dir, "sim.json"), "w") as sim_file:
        json.dump(sim, sim_file, indent=2)
    with open(os.path.join(version_dir, "look.json"), "w") as look_file:
        json.dump(look, look_file, indent=2)
    with open(os.path.join(version_dir, "scene.json"), "w") as scene_file:
        json.dump({"zone": _zone_to_dict(sim_zone), "preset": preset_name(group)}, scene_file, indent=2)
    return os.path.join(version_dir, "sim.json")


def link_look_control(fog, key, value):
    fog[f"{KERNEL}_{key}"].setExpression("%r * parent.%s" % (float(value), LIVE_LOOK[key]))


def apply_version_look(group, version_dir):
    """Kernel parameters from the version's look.json, and the camera and lights linked through its zone."""
    look_path = os.path.join(version_dir, "look.json")
    if os.path.isfile(look_path):
        with open(look_path) as look_file:
            look = json.load(look_file)
        fog = group.node(KERNEL)
        for key, value in look.items():
            knob = fog.knobs().get("%s_%s" % (KERNEL, key))
            if knob is None:
                continue
            if key in LIVE_LOOK:
                link_look_control(fog, key, value)
            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    knob.clearAnimated(index)
                    knob.setValue(item, index)
            else:
                knob.clearAnimated()
                knob.setValue(value)
    link_scene(group, version_dir)


def _linear_expressions(rows, source, offsets=(0.0, 0.0, 0.0)):
    """Expressions for rows r of (rows @ source columns) + offsets, `source(i)` naming knob element i."""
    expressions = []
    for row, offset in zip(rows, offsets):
        terms = ["(%r * %s)" % (coefficient, element) for coefficient, element in zip(row, source) if coefficient]
        if offset:
            terms.append("(%r)" % offset)
        expressions.append(" + ".join(terms) or "0")
    return expressions


def link_scene(group, version_dir=None):
    """Camera, key light and spotlights linked by expression into the sim frame of the loaded version (live)."""
    version_dir = version_dir or group["cache_dir"].value()
    scene_path = os.path.join(version_dir or "", "scene.json")
    if version_dir and os.path.isfile(scene_path):
        with open(scene_path) as scene_file:
            sim_zone = _zone_from_dict(json.load(scene_file)["zone"])
    else:
        sim_zone = zone(group)
    fog = group.node(KERNEL)
    fog["%s_depthScale" % KERNEL].setValue(sim_zone.units)
    fog["%s_depthMode" % KERNEL].setValue(1 if group.input(0) is not None else 0)
    camera = _input(group, "camera")
    if camera is not None:
        name = "root." + camera.fullName()
        matrix = fog["%s_camMatrix" % KERNEL]
        for column in range(3):
            elements = ["%s.world_matrix.%d" % (name, 4 * row + column) for row in range(3)]
            for row, expression in enumerate(_linear_expressions(sim_zone.axes, elements)):
                matrix.setExpression(expression, 4 * row + column)
        translation = ["%s.world_matrix.%d" % (name, 4 * row + 3) for row in range(3)]
        rows = [[sim_zone.units * value for value in axis] for axis in sim_zone.axes]
        offsets = [-sim_zone.units * sum(a * c for a, c in zip(axis, sim_zone.centre)) for axis in sim_zone.axes]
        for row, expression in enumerate(_linear_expressions(rows, translation, offsets)):
            matrix.setExpression(expression, 4 * row + 3)
        for index, value in zip((12, 13, 14, 15), (0.0, 0.0, 0.0, 1.0)):
            matrix.clearAnimated(index)
            matrix.setValue(value, index)
        fog["%s_camFocal" % KERNEL].setExpression("%s.focal" % name)
        fog["%s_camHaperture" % KERNEL].setExpression("%s.haperture" % name)
    direct, spots = _lights(group)
    if direct and not group["hdri_lighting"].value():
        name = "root." + direct[0].fullName()
        elements = ["%s.world_matrix.%d" % (name, 4 * row + 2) for row in range(3)]
        for row, expression in enumerate(_linear_expressions(sim_zone.axes, elements)):
            fog["%s_lightDir" % KERNEL].setExpression(expression, row)
    fog["%s_spotCount" % KERNEL].setValue(len(spots))
    for number, spot in enumerate(spots, start=1):
        name = "root." + spot.fullName()
        prefix = "%s_spot%d" % (KERNEL, number)
        translation = ["%s.world_matrix.%d" % (name, 4 * row + 3) for row in range(3)]
        rows = [[sim_zone.units * value for value in axis] for axis in sim_zone.axes]
        offsets = [-sim_zone.units * sum(a * c for a, c in zip(axis, sim_zone.centre)) for axis in sim_zone.axes]
        for row, expression in enumerate(_linear_expressions(rows, translation, offsets)):
            fog[prefix + "Position"].setExpression(expression, row)
        forward = ["-%s.world_matrix.%d" % (name, 4 * row + 2) for row in range(3)]
        for row, expression in enumerate(_linear_expressions(sim_zone.axes, forward)):
            fog[prefix + "Direction"].setExpression(expression, row)
        if "cone_angle" in spot.knobs():
            fog[prefix + "Angle"].setExpression("%s.cone_angle / 2" % name)
            if "cone_penumbra_angle" in spot.knobs():
                fog[prefix + "Softness"].setExpression("clamp(abs(%s.cone_penumbra_angle) / max(%s.cone_angle / 2, 0.01), 0, 1)" % (name, name))
        for index in range(3):
            fog[prefix + "Colour"].setExpression("%s.color.%d" % (name, index) if spot["color"].arraySize() > 1 else "%s.color" % name, index)
        fog[prefix + "Intensity"].setExpression("%s.intensity * parent.spot_gain" % name)


def light_from_hdri(group):
    """Analyse the HDRI (aeatmos hdri) into sun, sky and ground; kept on the node and applied to the render."""
    import aeatmos_nuke
    path = aeatmos_nuke.path_value(group["hdri"])
    if not path or not os.path.isfile(path):
        group["hdri_lighting"].setValue("")
        return None
    command = aeatmos_nuke.simulator_command(group) + ["hdri", path, "--yaw", str(group["hdri_yaw"].value()), "--json"]
    environment = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    result = subprocess.run(command, cwd=aeatmos_nuke.PROJECT_ROOT, capture_output=True, text=True, env=environment,
                            creationflags=aeatmos_nuke.NO_CONSOLE)
    if result.returncode != 0:
        raise RuntimeError("aeAtmos: HDRI analysis failed: %s" % (result.stderr or result.stdout))
    lighting = json.loads(result.stdout.strip().splitlines()[-1])
    group["hdri_lighting"].setValue(json.dumps(lighting))
    sim_zone = zone(group)
    fog = group.node(KERNEL)
    key_intensity = plugplay.build_look(preset_name(group), plugplay.Controls(), plugplay.SceneInput())["lightIntensity"]
    lighting = dict(lighting, **plugplay.normalised_hdri(lighting, key_intensity))
    for key in ("lightColour", "skyColour", "groundColour"):
        for index, value in enumerate(lighting[key]):
            fog["%s_%s" % (KERNEL, key)].setValue(value, index)
    for index, value in enumerate(sim_zone.direction_to_sim(lighting["lightDir"])):
        fog["%s_lightDir" % KERNEL].clearAnimated(index)
        fog["%s_lightDir" % KERNEL].setValue(value, index)
    for key in ("lightIntensity", "ambientIntensity"):
        fog["%s_%s" % (KERNEL, key)].setExpression("%r * parent.%s" % (float(lighting[key]), LIVE_LOOK[key]))
    return lighting

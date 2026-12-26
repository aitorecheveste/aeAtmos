"""aeAtmos for Nuke: builds the aeAtmos group, simulates (plug & play or from a JSON), versions and loads caches.

Add this folder to the Nuke plugin path (see menu.py) and use Nodes > aeAtmos.
Inputs: 0 depth (image with depth.Z, e.g. the ScanlineRender of the set), 1 camera, 2 fog zone (Card on the floor),
3 source (Axis), 4 collision geometry, 5 plate matte, 6 lights (see plugplay_nuke). With only a camera and a preset
it works; everything else is optional.
"""
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

import nuke

from blink_node import GPU_REQUIRED, create_blink_node
from simulation_progress import SimulationProgress

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(PROJECT_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from aeatmos import artist_settings, cache  # noqa: E402
import plugplay_nuke  # noqa: E402

DISPLAY_NAME = "aeAtmos"
DISPLAY_VERSION = "1.0.4-beta"
AUTHOR = "Aitor Echeveste"
COPYRIGHT = f"{AUTHOR} © 2026"
NO_VERSIONS = "(no versions)"
DEFAULT_SIMULATOR = "uv run aeatmos"
NO_CONSOLE = getattr(subprocess, "CREATE_NO_WINDOW", 0)
INSTALLATION = Path(PROJECT_ROOT, "installation.json")
_RUNNING = {}
_PROGRESS = {}
_ACTIVE_SIMULATIONS = []
_REFRESHING = []
KERNEL_PATH = os.path.join(PROJECT_ROOT, "blink", "aeAtmos_render_v3.blink")
LIGHT_VOLUME_PATH = os.path.join(PROJECT_ROOT, "blink", "aeAtmos_lightvolume.blink")
LIGHT_KERNEL = "aeAtmosLightVolume"
NOISE_PATH = os.path.join(PROJECT_ROOT, "nuke", "resources", "aeatmos_noise_atlas.exr")
NOISE_FILE = "[python __import__('aeatmos_nuke').NOISE_PATH]"
KERNEL = "aeAtmosRender"
NO_HANDLES = 0x8000
CACHE_LAYERS = ("state", "advect", "scene", "curtain")
EXPOSED_PARAMS = (
    ("density", "Density", "Optical density before the artist opacity control. Higher values block more background light."),
    ("lightDir", "Light direction", "Direction towards the key light in the fog zone's coordinates. A connected key light can drive this vector."),
    ("lightColour", "Light colour", "Colour of the main light scattered by the fog."),
    ("lightIntensity", "Light intensity", "Intensity of the main light scattered by the fog."),
    ("skyColour", "Sky colour", "Colour of the ambient contribution from above."),
    ("groundColour", "Ground colour", "Colour of the ambient contribution from below."),
    ("ambientIntensity", "Ambient intensity", "Strength of ambient light scattered by the fog."),
    ("heightScale", "Height scale", "Scale the rendered height reconstructed from a 2.5D cache. Slab caches have an explicit 3D height."),
    ("slabErosion", "Slab erosion", "Increase how much fine noise eats away the volume's density."),
    ("slabWarp", "Slab warp", "Increase the distortion of volume sampling for more irregular detail."),
    ("filamentAmount", "Filaments", "Increase the strength of fine, thread-like density detail."),
    ("floorShadow", "Floor shadow", "Increase how much the fog and scene attenuate light near the floor."),
    ("floorBounce", "Floor bounce", "Increase the contribution of light bounced from the floor."),
    ("stepSize", "Step size", "Raymarch step in metres. A smaller step increases sampling and generally costs more to render."),
    ("depthMode", "Depth mode", "Set interpretation of the depth input. 0 ignores depth, 1 reads 1/Z, 2 reads Z."),
    ("aovMode", "AOV", "Choose output. 0 beauty, 1 key, 2 ambient, 3 alpha, 4 top-down, 5 first hit, 6 motion vectors, 7 spotlights."),
    ("phaseModel", "Phase model", "Use 0 for the dual Henyey–Greenstein phase function or 1 for the Mie droplet approximation."),
    ("dropletDiameter", "Droplet diameter (µm)", "Set the droplet size in micrometres for the Mie phase model."),
    ("smokeAmount", "Smoke detail", "Strength of fine smoke detail in the raymarcher."),
    ("smokeScale", "Smoke scale", "Set the spatial scale of the render's smoke noise."),
)
TOOLTIPS = {
    "simulate": "Run the selected preset and motion settings in the background, then load the resulting cache.",
    "status": "Current simulation or loaded cache status.",
    "settings_status": "Explains whether the current changes require a new preview simulation.",
    "units": "Scene units per coordinate in Nuke. The solver converts positions and distances to metres.",
    "custom_units": "Metres per scene unit when Scene Units is set to custom.",
    "zone_size": "Width and depth in scene units when there is no zone Card connected.",
    "matte_height": "Height in metres of the collision proxy inferred from the plate matte.",
    "animated_geometry": "Export collision geometry on each frame. Turn off for a static obstacle.",
    "write_vdb": "Write OpenVDB files alongside the simulation EXR cache.",
    "first_frame": "First frame to simulate, inclusive.",
    "last_frame": "Last frame to simulate, inclusive.",
    "cache_root": "Parent folder for simulation scenes and their versioned caches.",
    "cache_name": "Name of the scene folder inside the cache root.",
    "version": "Choose a saved cache version to load into the Viewer.",
    "refresh_versions": "Scan the cache root again for available versions.",
    "open_folder": "Open the loaded cache folder in the file browser.",
    "export_farm": "Prepare the simulation files and command for an external render worker.",
    "cache_dir": "Folder containing sim.json and the EXR sequence to load.",
    "load_cache": "Load the EXR sequences and metadata from the selected folder.",
    "hdri": "Select a latitude-longitude HDR or EXR map for lighting the fog.",
    "hdri_yaw": "Rotate the HDRI around the vertical axis in degrees.",
    "light_from_hdri": "Read the selected HDRI and update the key, sky and ground lighting.",
    "spot_gain": "Increase the brightness of the connected spotlights in the fog.",
    "update_scene": "Refresh lighting and camera links using the connected nodes.",
    "artist_settings_json": "Paste the JSON object from the aeAtmos settings guide. This field accepts data only.",
    "apply_artist_settings": "Validate and apply the pasted controls. Simulation changes wait for you to click Simulate.",
    "sim_config": "Use a full solver JSON instead of the preset controls. This gives direct access to domain, emitters, turbulence and other solver settings.",
    "python": "Optional command override. The default uses the Python environment configured by the installer.",
    "camera_name": "Name of the camera node to link when a camera input is unavailable.",
    "link_camera": "Link the renderer to the camera named above.",
    "render_format": "Pixel dimensions and aspect ratio of the fog render.",
}
DEFAULT_LOOK = {
    "lightDir": [-0.55, 0.3, -0.75], "lightColour": [1.0, 0.9, 0.78], "lightIntensity": 3.8,
    "skyColour": [0.45, 0.56, 0.78], "ambientIntensity": 2.6, "phaseForward": 0.75, "density": 12.0,
    "stepSize": 0.006, "maxSteps": 1400, "slabTop": 1.5, "depthMode": 1,
}
DEFAULT_SLAB_LOOK = {"density": 50.0, "slabWarp": 0.03, "smokeAmount": 1.0, "smokeScale": 1.2, "smokeThreshold": 0.35,
                     "smokeSharpness": 2.0, "smokeCoreLow": 0.6, "smokeCoreHigh": 1.0, "smokeCoreSolidity": 0.35,
                     "floorShadow": 0.6, "floorBounce": 0.15, "depthSoftness": 0.02, "shadowSoftness": 0.05,
                     "smokeFlatten": 3.5, "smokeCalm": 0.6, "smokeCalmSpeed": 0.35}


PATH_KNOBS = ("cache_root", "cache_dir", "sim_config", "hdri")


def path_value(knob):
    """A path knob's value. Plain paths are read raw: Nuke's TCL evaluation turns Windows backslashes into
    escapes (\\a becomes BEL). Only values holding a TCL expression ([...]) are evaluated."""
    raw = knob.value().strip()
    if "[" in raw:
        return knob.evaluate() or ""
    return raw


def posix(path):
    """Store paths in knobs with forward slashes, which Nuke and every OS accept."""
    return str(path).replace("\\", "/")


def _register_layers():
    for layer in CACHE_LAYERS + ("noise", "slab", "fine"):
        nuke.Layer(layer, ["%s.red" % layer, "%s.green" % layer, "%s.blue" % layer, "%s.alpha" % layer])


def _shuffle(source, layer, mappings=None):
    shuffle = nuke.nodes.Shuffle2(inputs=[source])
    shuffle["in1"].setValue(layer)
    if mappings:
        shuffle["mappings"].setValue(mappings)
    return shuffle


def _blink(group):
    return group.node(KERNEL)


def _knob_name(param):
    return "%s_%s" % (KERNEL, param)


def add_about_knobs(group):
    group.addKnob(nuke.Tab_Knob("atmos_about_tab", "About"))
    title = (f'<font color="#ffffff"><font size="6">{DISPLAY_NAME}</font> '
             f'<font size="2">v{DISPLAY_VERSION}</font></font>')
    website = ('<b><a href="https://www.aitorecheveste.com">'
               '<span style="color:#C8C8C8;">www.aitorecheveste.com</span></a></b>')
    for name, value in (
        ("atmos_about_top_1", "   "),
        ("atmos_about_top_2", "   "),
        ("atmos_about_title", title),
        ("atmos_about_author", f"by {COPYRIGHT}"),
        ("atmos_about_before_rule", "   "),
        ("atmos_about_rule", None),
        ("atmos_about_after_rule", "   "),
        ("atmos_about_website", website),
        ("atmos_about_before_info", "   "),
        ("atmos_about_info", "Simulate and render dry ice, ground fog, haze and smoke in Nuke."),
        ("atmos_about_help", "Connect a camera, choose a preset in Main and click Simulate.<br/>"
         "Use Look to adjust the loaded cache. Setup manages caches and OpenVDB export."),
    ):
        knob = nuke.Text_Knob(name, "") if value is None else nuke.Text_Knob(name, "", value)
        knob.setFlag(nuke.STARTLINE)
        group.addKnob(knob)


def repair_noise_paths():
    for group in nuke.allNodes("Group", recurseGroups=True):
        if "atmos_signature" not in group.knobs():
            continue
        noise = group.node("noise")
        if noise is not None and noise["file"].value() != NOISE_FILE:
            noise["file"].setValue(NOISE_FILE)


def refuse_script_without_gpu():
    if any("atmos_signature" in group.knobs() for group in nuke.allNodes("Group", recurseGroups=True)):
        raise RuntimeError(f"{GPU_REQUIRED}\nThis script contains aeAtmos nodes: not loaded.")


def create_aeatmos():
    _register_layers()
    group = nuke.nodes.Group(name=f"{DISPLAY_NAME}1")
    plugplay_nuke.add_main_knobs(group)
    group.addKnob(nuke.PyScript_Knob("simulate", "Simulate", "import aeatmos_nuke; aeatmos_nuke.simulate(nuke.thisNode())"))
    group["simulate"].setFlag(nuke.STARTLINE)
    group.addKnob(nuke.Text_Knob("status", "status", "no cache loaded"))
    group.addKnob(nuke.Text_Knob("settings_status", "", ""))
    footer = nuke.Text_Knob(
        "atmos_signature", "",
        f'<span style="color:#666"><br/><b>{DISPLAY_NAME} v{DISPLAY_VERSION}</b> - {COPYRIGHT}</span>',
    )
    footer.setFlag(nuke.STARTLINE)
    group.addKnob(footer)
    plugplay_nuke.add_motion_knobs(group)
    plugplay_nuke.add_look_knobs(group)
    plugplay_nuke.add_setup_knobs(group)
    group.addKnob(nuke.Text_Knob("cache_divider", "Cache"))
    group.addKnob(nuke.File_Knob("cache_root", "cache root"))
    group["cache_root"].setValue(posix(default_cache_root()))
    group.addKnob(nuke.String_Knob("cache_name", "scene name"))
    group.addKnob(nuke.Enumeration_Knob("version", "version", [NO_VERSIONS]))
    group.addKnob(nuke.PyScript_Knob("refresh_versions", "Refresh", "import aeatmos_nuke; aeatmos_nuke.refresh_versions(nuke.thisNode())"))
    group.addKnob(nuke.PyScript_Knob("open_folder", "Open folder", "import aeatmos_nuke; aeatmos_nuke.open_folder(nuke.thisNode())"))
    group.addKnob(nuke.PyScript_Knob("export_farm", "Export for farm", "import aeatmos_nuke; aeatmos_nuke.export_for_farm(nuke.thisNode())"))
    group.addKnob(nuke.File_Knob("cache_dir", "loaded folder"))
    group.addKnob(nuke.PyScript_Knob("load_cache", "Load folder", "import aeatmos_nuke; aeatmos_nuke.load_cache(nuke.thisNode())"))
    group.addKnob(nuke.Multiline_Eval_String_Knob("artist_settings_json", "Settings JSON"))
    group.addKnob(nuke.PyScript_Knob("apply_artist_settings", "Apply Settings",
                                    "import aeatmos_nuke; aeatmos_nuke.apply_artist_settings_from_panel(nuke.thisNode())"))
    group["apply_artist_settings"].setFlag(nuke.STARTLINE)
    group.addKnob(nuke.Tab_Knob("advanced_tab", "Advanced"))
    group.addKnob(nuke.File_Knob("sim_config", "sim config override (.json)"))
    group["sim_config"].setTooltip("Simulate this JSON instead of the preset and controls (expert path)")
    group.addKnob(nuke.String_Knob("python", "aeAtmos command override"))
    group["python"].setValue(os.environ.get("AEATMOS_COMMAND", ""))
    group.addKnob(nuke.String_Knob("camera_name", "camera node (no input)"))
    group.addKnob(nuke.PyScript_Knob("link_camera", "Link camera", "import aeatmos_nuke; aeatmos_nuke.link_camera(nuke.thisNode())"))
    group.addKnob(nuke.Format_Knob("render_format", "output format"))
    comp_format = nuke.root().format()
    format_name = comp_format.name()
    if format_name and any(fmt.name() == format_name for fmt in nuke.formats()):
        group["render_format"].setValue(format_name)
    else:
        group["render_format"].setValue(nuke.addFormat(
            f"{comp_format.width()} {comp_format.height()} {comp_format.pixelAspect()} aeAtmos_Output").name())
    group["knobChanged"].setValue("import aeatmos_nuke; aeatmos_nuke.knob_changed(nuke.thisNode(), nuke.thisKnob())")

    with group:
        depth_input = nuke.nodes.Input(name="depth")
        depth = _shuffle(depth_input, "depth", [(0, "depth.Z", channel) for channel in ("rgba.red", "rgba.green", "rgba.blue", "rgba.alpha")])
        cache_read = nuke.nodes.Read(name="cache")
        slab = nuke.nodes.Read(name="slab")
        fine = nuke.nodes.Read(name="fine")
        noise = nuke.nodes.Read(name="noise", file=NOISE_FILE)
        params = dict(DEFAULT_LOOK)
        params.update(DEFAULT_SLAB_LOOK)
        params.pop("density")
        fog = create_blink_node(KERNEL_PATH, KERNEL, params)
        slab_rgba = _shuffle(slab, "slab")
        scene_rgba = _shuffle(cache_read, "scene")
        light = create_blink_node(LIGHT_VOLUME_PATH, LIGHT_KERNEL, {})
        light.setInput(0, slab_rgba)
        light.setInput(1, scene_rgba)
        light["specifiedFormat"].setValue(True)
        light["%s_density" % LIGHT_KERNEL].setExpression("%s.%s" % (KERNEL, _knob_name("density")))
        for index in range(3):
            light["%s_lightDir" % LIGHT_KERNEL].setExpression("%s.%s.%d" % (KERNEL, _knob_name("lightDir"), index), index)
        for param in ("domainOrigin", "slabVoxel", "slabSizeY", "slabSizeZ", "slabSizeX", "slabColumns", "shadowSoftness"):
            knob = light["%s_%s" % (LIGHT_KERNEL, param)]
            for index in range(knob.arraySize()):
                knob.setExpression("%s.%s.%d" % (KERNEL, _knob_name(param), index) if knob.arraySize() > 1 else
                                   "%s.%s" % (KERNEL, _knob_name(param)), index)
        sources = [depth] + [_shuffle(cache_read, layer) if layer != "scene" else scene_rgba for layer in CACHE_LAYERS] + [
            slab_rgba, _shuffle(noise, "noise"), light, _shuffle(fine, "fine")]
        for index, source in enumerate(sources):
            fog.setInput(index, source)
        fog["specifiedFormat"].setValue(True)
        fog[_knob_name("time")].setExpression("(frame - parent.start_frame + 1) / parent.fps")
        fog[_knob_name("frame")].setExpression("frame")
        nuke.nodes.Output(inputs=[fog])
    plugplay_nuke.add_inputs(group)

    fog["format"].setValue(group["render_format"].value())
    group.addKnob(nuke.Text_Knob("kernel_divider", "render kernel"))
    for param, label, tooltip in EXPOSED_PARAMS:
        link = nuke.Link_Knob(param + "_link", label)
        link.makeLink(fog.name(), _knob_name(param))
        link.setTooltip(tooltip + " Updates the render. Loading a different look can replace this value.")
        group.addKnob(link)
    group.addKnob(nuke.Double_Knob("start_frame", "cache start frame"))
    group.addKnob(nuke.Double_Knob("fps", "cache fps"))
    group["start_frame"].setValue(1)
    group["fps"].setValue(24)
    for knob in ("start_frame", "fps"):
        group[knob].setVisible(False)
    for name, tooltip in TOOLTIPS.items():
        group[name].setTooltip(tooltip)
    add_about_knobs(group)
    hide_viewer_handles(group)
    return group


def mark_simulation_changed(group):
    note = group.knob("settings_status")
    if note is not None:
        message = ("Simulation settings changed. Current cache is still displayed. Click Simulate to update."
                   if group.node("cache")["file"].value() else
                   "Simulation settings changed. Click Simulate to create a preview.")
        note.setValue(message)


def apply_artist_settings(group, text):
    previous_preset = plugplay_nuke.preset_name(group)
    preset, values = artist_settings.parse(text, previous_preset)
    changed = {name: value for name, value in values.items() if group[name].value() != value}
    preset_changed = preset != previous_preset
    # Preset selection initializes these knobs, even when the explicit override matched the old value.
    if preset_changed:
        changed.update({name: values[name] for name in ("height", "lifetime") if name in values})
    simulation_changed = preset_changed or any(artist_settings.BY_NAME[name].section == "simulation" for name in changed)
    if simulation_changed and group["sim_config"].value():
        raise ValueError("Clear the Advanced simulation config override before applying simulation settings.")
    edited = changed.keys() | ({"height", "lifetime"} if preset_changed else set())
    for name in edited:
        if group[name].isAnimated():
            raise ValueError(f"{name} is animated or expression-driven. Remove its animation before applying settings.")
    if not changed and not preset_changed:
        return "These settings already match the selected node."
    undo = nuke.Undo()
    undo.begin("Apply aeAtmos settings")
    _REFRESHING.append(True)
    try:
        if preset_changed:
            group["preset"].setValue(plugplay_nuke.plugplay.preset_labels()[preset])
            plugplay_nuke.apply_preset_defaults(group)
        for name, value in changed.items():
            group[name].setValue(value)
        if simulation_changed:
            mark_simulation_changed(group)
    finally:
        _REFRESHING.pop()
        undo.end()
    if simulation_changed:
        return group["settings_status"].value()
    return "Look updated. The current simulation cache is unchanged."


def apply_selected_settings(settings):
    """Apply an artist settings dictionary to the one aeAtmos node selected in Nuke."""
    selection = nuke.selectedNodes()
    if len(selection) != 1:
        raise ValueError("Select exactly one aeAtmos node in the Node Graph.")
    group = selection[0]
    if group.Class() != "Group" or group.knob("preset") is None or group.node(KERNEL) is None:
        raise ValueError("The selected node is not an aeAtmos gizmo.")
    if group.knob("artist_settings_json") is None:
        raise ValueError("The selected aeAtmos node predates Apply Settings. Create a new aeAtmos node with the updated plugin.")
    if not isinstance(settings, dict):
        raise ValueError("Pass an aeAtmos settings dictionary.")
    summary = apply_artist_settings(group, json.dumps(settings, allow_nan=False))
    print(f"{group.fullName()}: {summary}")
    return summary


def apply_artist_settings_from_panel(group):
    try:
        apply_artist_settings(group, group["artist_settings_json"].value())
    except ValueError as error:
        nuke.message(str(error))


def hide_viewer_handles(group):
    """The kernels' vector parameters would draw their internal names in the Viewer; only the gizmo's own controls should."""
    for name in (KERNEL, LIGHT_KERNEL):
        blink = group.node(name)
        if blink is None:
            continue
        for knob in blink.knobs().values():
            if knob.Class() in ("XY_Knob", "XYZ_Knob") and not knob.getFlag(NO_HANDLES):
                knob.setFlag(NO_HANDLES)


def knob_changed(group, knob):
    if knob.name() == "showPanel":
        hide_viewer_handles(group)
        return
    if _REFRESHING:
        return
    if knob.name() == "render_format":
        _blink(group)["format"].setValue(knob.value())
    elif knob.name() == "preset":
        plugplay_nuke.apply_preset_defaults(group)
        mark_simulation_changed(group)
    elif knob.name() in artist_settings.BY_NAME and artist_settings.BY_NAME[knob.name()].section == "simulation":
        mark_simulation_changed(group)
    elif knob.name() == "units":
        group["custom_units"].setVisible(knob.value() == "custom")
    elif knob.name() in PATH_KNOBS and "\\" in knob.value() and "[" not in knob.value():
        _REFRESHING.append(True)
        try:
            knob.setValue(posix(knob.value()))
        finally:
            _REFRESHING.pop()
        if knob.name() == "cache_root":
            refresh_versions(group)
    elif knob.name() in ("cache_root", "cache_name"):
        refresh_versions(group)
    elif knob.name() == "version" and knob.value() != NO_VERSIONS:
        version_dir = _scene_dir(group) / knob.value().split(" ")[0]
        if (version_dir / "sim.json").is_file():
            load_cache(group, str(version_dir))


def default_cache_root():
    if not INSTALLATION.is_file() or os.environ.get(cache.CACHE_ROOT_VARIABLE):
        return cache.cache_root()
    script = Path(nuke.root().name())
    if script.is_absolute():
        return script.parent / "aeAtmos_cache"
    return Path.home() / "Documents" / "aeAtmos" / "cache"


def _scene_dir(group):
    return cache.cache_root(path_value(group["cache_root"]) or default_cache_root()) / group["cache_name"].value()


def refresh_versions(group, select=None):
    """Fill the version menu from the cache root; keeps the current choice unless `select` names another."""
    scene_dir = _scene_dir(group)
    labels = []
    for version_dir in cache.version_dirs(scene_dir):
        process = _RUNNING.get(str(version_dir))
        info = cache.version_info(version_dir, None if process is None else process.poll() is None)
        labels.append(info.label())
    knob = group["version"]
    current = select or knob.value().split(" ")[0]
    _REFRESHING.append(True)
    try:
        knob.setValues(labels or [NO_VERSIONS])
        match = [label for label in labels if label.split(" ")[0] == current]
        if match:
            knob.setValue(match[0])
    finally:
        _REFRESHING.pop()
    return labels


def open_folder(group):
    folder = path_value(group["cache_dir"]) or str(_scene_dir(group))
    if not os.path.isdir(folder):
        folder = str(cache.cache_root(path_value(group["cache_root"]) or default_cache_root()))
    os.makedirs(folder, exist_ok=True)
    if sys.platform == "darwin":
        subprocess.Popen(["open", folder])
    elif sys.platform.startswith("win"):
        os.startfile(folder)
    else:
        subprocess.Popen(["xdg-open", folder])
    return folder


def _config_name(config_path):
    with open(config_path) as config_file:
        return json.load(config_file)["name"]


def simulator_command(group):
    override = group["python"].value().strip()
    if override and override != DEFAULT_SIMULATOR:
        return shlex.split(override) if os.name != "nt" else override.split()
    if INSTALLATION.is_file():
        python = Path(json.loads(INSTALLATION.read_text(encoding="utf-8"))["python"])
        if not python.is_file():
            raise RuntimeError(f"aeAtmos Python was not found at {python}. Reconnect its disk or run the installer again.")
        return [str(python), str(Path(PROJECT_ROOT, "run_simulator.py"))]
    return DEFAULT_SIMULATOR.split()


def export_for_farm(group):
    """Reserve the next version with sim.json and a farm script (simulate.sh, or simulate.bat on Windows; no Nuke needed)."""
    simulator = simulator_command(group)
    config_path = path_value(group["sim_config"])
    if not config_path:
        if not group["cache_name"].value():
            group["cache_name"].setValue(group.name())
        version_dir = cache.next_version_dir(_scene_dir(group))
        os.makedirs(str(version_dir))
        plugplay_nuke.prepare_version(group, str(version_dir))
        script = str(cache.write_farm_script(version_dir, simulator, Path(PROJECT_ROOT)))
        refresh_versions(group, select=version_dir.name)
        group["status"].setValue("farm job ready: %s" % script)
        return script
    if not os.path.isfile(config_path):
        raise RuntimeError("aeAtmos: sim config override %s not found" % config_path)
    group["cache_name"].setValue(_config_name(config_path))
    command = simulator + ["prepare", "--config", config_path,
                           "--cache-root", str(cache.cache_root(path_value(group["cache_root"]) or default_cache_root())),
                           "--command", json.dumps(simulator)]
    environment = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, env=environment,
                            creationflags=NO_CONSOLE)
    if result.returncode != 0:
        raise RuntimeError("aeAtmos: prepare failed: %s" % (result.stderr or result.stdout))
    script = result.stdout.strip().rsplit("run: ", 1)[-1]
    refresh_versions(group, select=Path(script).parent.name)
    group["status"].setValue("farm job ready: %s" % script)
    return script


def _cache_location(group, cache_dir):
    """How to write `cache_dir` into knobs: relative to an expression-driven cache root when it lives under it
    (keeps scripts like the Showcase portable), otherwise as an absolute path with forward slashes."""
    version_dir = Path(cache_dir)
    root_raw = group["cache_root"].value().strip()
    if "[" in root_raw and cache.version_number(version_dir) is not None:
        try:
            same_root = os.path.normcase(os.path.abspath(path_value(group["cache_root"]))) == \
                os.path.normcase(os.path.abspath(str(version_dir.parent.parent)))
        except (OSError, ValueError):
            same_root = False
        if same_root:
            return "%s/%s/%s" % (root_raw.rstrip("/"), version_dir.parent.name, version_dir.name), True
    return posix(cache_dir), False


def load_cache(group, cache_dir=None):
    cache_dir = cache_dir or path_value(group["cache_dir"])
    location, relative = _cache_location(group, cache_dir)
    sim_path = os.path.join(cache_dir, "sim.json")
    if not os.path.isfile(sim_path):
        raise RuntimeError("aeAtmos: no sim.json in %s" % cache_dir)
    with open(sim_path) as sim_file:
        sim = json.load(sim_file)
    output = sim.get("output", {})
    first = int(output.get("start_frame", 1))
    last = first + int(output.get("frames", 100)) - 1
    domain = sim["domain"]
    fog = _blink(group)
    with group:
        for name, pattern in (("cache", "aeatmos.####.exr"), ("slab", "aeatmos_slab.####.exr")):
            read = group.node(name)
            read["file"].setValue("%s/%s" % (location, pattern))
            read["first"].setValue(first)
            read["last"].setValue(last)
    slab_config = sim.get("slab") or {}
    fine_file = os.path.join(cache_dir, "aeatmos_fine.%04d.exr" % first)
    use_fine = int(slab_config.get("upres", 1)) > 1 and os.path.isfile(fine_file)
    fog[_knob_name("useFine")].setValue(1 if use_fine else 0)
    group.node("fine")["disable"].setValue(not use_fine)
    if use_fine:
        with group:
            fine = group.node("fine")
            fine["file"].setValue("%s/aeatmos_fine.####.exr" % location)
            fine["first"].setValue(first)
            fine["last"].setValue(last)
        factor = int(slab_config["upres"])
        voxel = slab_config.get("voxel_size", 0.025)
        size_y = max(4, round(slab_config.get("height", 0.6) / voxel))
        coarse_slices = max(2, min(size_y, int(math.ceil(slab_config.get("upres_height", 0.25) / voxel))))
        fog[_knob_name("fineVoxel")].setValue(voxel / factor)
        fog[_knob_name("fineSizeY")].setValue(coarse_slices * factor)
        fog[_knob_name("fineSizeZ")].setValue(max(4, round(domain["size_z"] / voxel)) * factor)
        fog[_knob_name("fineSizeX")].setValue(max(4, round(domain["size_x"] / voxel)) * factor)
    fog[_knob_name("domainOrigin")].setValue([domain["origin_x"], domain["origin_z"]])
    fog[_knob_name("domainSize")].setValue([domain["size_x"], domain["size_z"]])
    is_slab = sim.get("slab") is not None
    fog[_knob_name("volumeMode")].setValue(1 if is_slab else 0)
    fog[_knob_name("useLightVolume")].setValue(0)
    default_render = (DEFAULT_LOOK | DEFAULT_SLAB_LOOK) if is_slab else DEFAULT_LOOK
    for key in plugplay_nuke.LIVE_LOOK:
        plugplay_nuke.link_look_control(fog, key, default_render.get(key, 0.0))
    if is_slab:
        voxel = sim["slab"].get("voxel_size", 0.025)
        fog[_knob_name("slabVoxel")].setValue(voxel)
        fog[_knob_name("slabSizeY")].setValue(max(4, round(sim["slab"].get("height", 0.6) / voxel)))
        fog[_knob_name("slabSizeZ")].setValue(max(4, round(domain["size_z"] / voxel)))
        fog[_knob_name("slabSizeX")].setValue(max(4, round(domain["size_x"] / voxel)))
        fog[_knob_name("slabColumns")].setValue(8)
        size_y = max(4, round(sim["slab"].get("height", 0.6) / voxel))
        rows = -(-size_y // 8)
        width, height = int(8 * fog[_knob_name("slabSizeX")].value()), int(rows * fog[_knob_name("slabSizeZ")].value())
        format_name = "aeatmos_light_atlas_%dx%d" % (width, height)
        atlas = next((fmt for fmt in nuke.formats() if fmt.name() == format_name), None) or \
            nuke.addFormat("%d %d 1 %s" % (width, height, format_name))
        group.node(LIGHT_KERNEL)["format"].setValue(atlas)
        fog[_knob_name("useLightVolume")].setValue(1)
        fog[_knob_name("detailedLightSteps")].setValue(1)
    if os.path.isfile(os.path.join(cache_dir, "look.json")) or os.path.isfile(os.path.join(cache_dir, "scene.json")):
        plugplay_nuke.apply_version_look(group, cache_dir)
    skip_block = group.node("cache").metadata("exr/aeatmos/skip_block", first) if is_slab else None
    fog[_knob_name("skipEmpty")].setValue(1 if skip_block else 0)
    if skip_block:
        fog[_knob_name("skipBlock")].setValue(int(skip_block))
    group["start_frame"].setValue(first)
    group["fps"].setValue(float(output.get("fps", 24.0)))
    _REFRESHING.append(True)
    try:
        group["cache_dir"].setValue(location)
    finally:
        _REFRESHING.pop()
    version_dir = Path(cache_dir)
    if cache.version_number(version_dir) is not None:
        _REFRESHING.append(True)
        try:
            if not relative:
                group["cache_root"].setValue(posix(version_dir.parent.parent))
            group["cache_name"].setValue(version_dir.parent.name)
        finally:
            _REFRESHING.pop()
        refresh_versions(group, select=version_dir.name)
    group["status"].setValue("%s: %s, frames %d-%d" % (sim.get("name", "cache"), "slab 3D" if is_slab else "2.5D", first, last))
    settings_note = group.knob("settings_status")
    if settings_note is not None:
        settings_note.setValue("")


def link_camera(group, camera_name=None):
    camera_name = camera_name or group["camera_name"].value()
    camera = nuke.toNode("root.%s" % camera_name) or nuke.toNode(camera_name)
    if camera is None:
        raise RuntimeError("aeAtmos: camera '%s' not found" % camera_name)
    fog = _blink(group)
    matrix = fog[_knob_name("camMatrix")]
    for index in range(16):
        matrix.setExpression("root.%s.world_matrix.%d" % (camera_name, index), index)
    fog[_knob_name("camFocal")].setExpression("root.%s.focal" % camera_name)
    fog[_knob_name("camHaperture")].setExpression("root.%s.haperture" % camera_name)
    group["camera_name"].setValue(camera_name)


def gpu_fallback_warning(log_path):
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    for line in text.splitlines():
        if "GPU fallback:" in line:
            return line.split("GPU fallback:", 1)[1].strip()
    return ""


def solver_failure_summary(code, details):
    if "no kernel image is available" in details or "CUDA cannot be used" in details:
        return ("Your NVIDIA GPU is not supported by the installed PyTorch build. Run the aeAtmos installer again: "
                "it installs the PyTorch build for older GPUs (Maxwell, Pascal, Volta).")
    return f"Solver exited with code {code}."


def simulate(group, wait=False):
    """Simulate into the next free version under the cache root, in the background; the version loads when done.
    Plug & play (preset, controls and inputs) unless `sim config override` names a JSON."""
    if group in _ACTIVE_SIMULATIONS:
        return None
    _ACTIVE_SIMULATIONS.append(group)
    progress = None
    output_dir = None
    running_in_gui = nuke.GUI and not wait
    watched = False

    def exists():
        try:
            name = group.fullName()
            return (nuke.toNode(f"root.{name}") or nuke.toNode(name)) == group
        except (ValueError, RuntimeError):
            return False

    def status(message):
        if exists():
            group["status"].setValue(message)

    def finish(code, cancelled=False):
        try:
            if not exists():
                return
            if cancelled:
                refresh_versions(group)
                status(f"Simulation cancelled · {version_dir.name}")
            elif code == 0:
                if progress:
                    progress.update(99, "Loading cache…")
                refresh_versions(group, select=version_dir.name)
                load_cache(group, output_dir)
                if progress:
                    progress.task.setProgress(100)
                fallback = gpu_fallback_warning(log_path)
                if fallback:
                    status(f"Simulated on the CPU · {version_dir.name}")
                    if running_in_gui:
                        nuke.message(f"{DISPLAY_NAME} simulated on the CPU.\n{fallback}")
            else:
                with log_path.open("rb") as log:
                    log.seek(max(0, log_path.stat().st_size - 2000))
                    details = log.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"{solver_failure_summary(code, details)}\n{details}\nLog: {log_path}")
        except Exception as error:
            refresh_versions(group)
            status(f"Simulation failed · {version_dir.name}")
            if not running_in_gui:
                raise
            nuke.message(f"{DISPLAY_NAME} simulation failed.\n{error}")
        finally:
            _RUNNING.pop(output_dir, None)
            _PROGRESS.pop(output_dir, None)
            _ACTIVE_SIMULATIONS.remove(group)

    try:
        if running_in_gui:
            progress = SimulationProgress(f"{DISPLAY_NAME} · Simulate", status)
        else:
            status("Preparing scene…")
        simulator = simulator_command(group)
        config_path = path_value(group["sim_config"])
        if config_path:
            if not os.path.isfile(config_path):
                raise RuntimeError(f"Simulation config not found: {config_path}")
            group["cache_name"].setValue(_config_name(config_path))
        elif not group["cache_name"].value():
            group["cache_name"].setValue(group.name())
        version_dir = cache.next_version_dir(_scene_dir(group))
        version_dir.mkdir(parents=True)
        output_dir = str(version_dir)
        if not config_path:
            config_path = plugplay_nuke.prepare_version(group, output_dir, report=status if not progress else progress.preparing)
        if progress and progress.task.isCancelled():
            status("Simulation cancelled during setup.")
            refresh_versions(group)
            return None

        command = simulator + ["simulate", "--config", config_path, "--out", output_dir]
        environment = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
        log_path = version_dir / "simulation.log"
        if progress:
            progress.update(0, "Starting the simulator…")
        with log_path.open("wb") as log:
            process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       env=environment, start_new_session=running_in_gui and os.name == "posix",
                                       creationflags=NO_CONSOLE)
        _RUNNING[output_dir] = process
        if progress:
            try:
                progress.attach(process, log_path, finish)
                _PROGRESS[output_dir] = progress
            except Exception:
                progress.stop_process(force=True)
                process.wait()
                _RUNNING.pop(output_dir, None)
                raise
            watched = True
            refresh_versions(group)
        else:
            watched = True
            finish(process.wait())
        return output_dir
    except Exception as error:
        status("Simulation failed.")
        if not running_in_gui:
            raise
        nuke.message(f"{DISPLAY_NAME} simulation failed.\n{error}")
        return None
    finally:
        if not watched:
            _ACTIVE_SIMULATIONS.remove(group)
            if progress:
                progress.close()

"""Shared artist control metadata, JSON validation and portable documentation."""

from dataclasses import dataclass
import json
import math

from aeatmos import plugplay


@dataclass(frozen=True)
class Control:
    name: str
    label: str
    tab: str
    units: str
    description: str
    bounds: tuple | None = None

    @property
    def section(self):
        return "look" if self.name in ("opacity", "brightness", "wispiness") else "simulation"

    @property
    def tooltip(self):
        timing = "Updates the render live." if self.section == "look" else "Requires a new simulation."
        return f"{self.description} {timing}"


CONTROLS = (
    Control("amount", "Amount", "Main", "× preset", "Increase the emission rate or the thickness of the preset's initial fog. 1 keeps the preset amount.", (0, 2)),
    Control("height", "Height (m)", "Main", "metres", "Raise the characteristic height of the layer or source, depending on the preset.", (0.01, 2)),
    Control("speed", "Speed", "Main", "× preset", "Increase how fast the fog moves and spreads by raising buoyancy and scaling the preset's source velocity and wind. 1 keeps the preset speed.", (0, 2)),
    Control("opacity", "Opacity", "Main", "× preset", "Increase optical density so already-simulated fog hides more of the background. 1 keeps the preset density.", (0, 3)),
    Control("agitation", "Agitation", "Motion", "fraction", "Increase turbulence and curling. 0.5 keeps the preset agitation.", (0, 1)),
    Control("lifetime", "Lifetime (s)", "Motion", "seconds", "Increase how long the fog persists by slowing its warming or dissipation. This is a characteristic time, not a hard cutoff. Available only for presets that dissipate.", (0.5, 120)),
    Control("wind_direction", "Wind direction (°)", "Motion", "degrees", "Turn the added wind in the fog zone. 0 points along the zone's +X axis and 90 along its −Z axis.", (-180, 180)),
    Control("wind_speed", "Wind speed (m/s)", "Motion", "metres per second", "Increase the added wind across the fog zone. 0 adds no wind and retains the preset's own air motion.", (0, 2)),
    Control("impact_frame", "Impact frame", "Motion", "frames", "Move the start of the Impact Puff burst to a later frame. Available only for Impact Puff."),
    Control("brightness", "Brightness", "Look", "× preset", "Increase the fog's key and ambient lighting together. 1 keeps the base lighting.", (0, 4)),
    Control("wispiness", "Wispiness", "Look", "× preset", "Increase the strength of the renderer's fine smoke detail. 1 keeps the preset detail.", (0, 2)),
    Control("quality", "Quality", "Setup", "mode", "Increase simulation grid resolution and render sampling quality. Final also enables fine-density upres."),
)
BY_NAME = {control.name: control for control in CONTROLS}
PRESET_TOOLTIP = "Choose the base emission, motion and lighting. Height and lifetime update to the new preset. Requires a new simulation."
SCHEMA_VERSION = 1

EXAMPLES = (
    ("Thin, translucent lake mist that barely moves", {
        "schema_version": 1, "preset": "lake_mist",
        "simulation": {"height": 0.025, "speed": 0.65, "agitation": 0.15},
        "look": {"opacity": 0.65, "wispiness": 0.75},
    }),
    ("Even stage fog with slightly more coverage", {
        "schema_version": 1, "preset": "stage_fog",
        "simulation": {"amount": 1.2}, "look": {"wispiness": 0.8},
    }),
    ("Make the current effect more translucent using the loaded cache", {
        "schema_version": 1, "look": {"opacity": 0.65},
    }),
)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}.")
        result[key] = value
    return result


def parse(text, current_preset):
    """Validate the entire update before the caller changes any Nuke knob."""
    try:
        data = json.loads(text, object_pairs_hook=_unique_keys)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON at line {error.lineno}, column {error.colno}: {error.msg}.") from error
    if not isinstance(data, dict):
        raise ValueError("Settings must be a JSON object.")
    unknown = data.keys() - {"schema_version", "preset", "simulation", "look"}
    if unknown:
        raise ValueError(f"Unknown settings key: {', '.join(sorted(unknown))}.")
    version = data.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}.")
    preset_name = data.get("preset", current_preset)
    if preset_name not in plugplay.preset_names():
        raise ValueError(f"Unknown preset: {preset_name!r}. Use a preset ID from the guide.")
    preset = plugplay.load_preset(preset_name)

    values = {}
    for section in ("simulation", "look"):
        patch = data.get(section, {})
        if not isinstance(patch, dict):
            raise ValueError(f"{section} must be a JSON object.")
        for name, value in patch.items():
            control = BY_NAME.get(name)
            if control is None or control.section != section:
                raise ValueError(f"Unknown {section} setting: {name}.")
            if name == "quality":
                if not isinstance(value, str) or value not in plugplay.QUALITY_CELLS:
                    raise ValueError("quality must be preview, medium or final.")
            else:
                try:
                    valid_number = type(value) in (int, float) and math.isfinite(value)
                except OverflowError:
                    valid_number = False
                if not valid_number:
                    raise ValueError(f"{name} must be a finite number.")
                if control.bounds and not control.bounds[0] <= value <= control.bounds[1]:
                    low, high = control.bounds
                    raise ValueError(f"{name} must be between {low} and {high}.")
            if name == "impact_frame" and preset_name != "impact_puff":
                raise ValueError("impact_frame requires the impact_puff preset.")
            if name == "lifetime" and plugplay.reference_lifetime(preset) is None:
                raise ValueError(f"{preset_name} has no lifetime control.")
            values[name] = value
    return preset_name, values


def guide_markdown():
    """Generate the LLM guide from the installed preset definitions and knob metadata."""
    lines = [
        "# aeAtmos artist settings for Nuke", "",
        "Translate the artist's shot description into one Python code block for the Nuke Script Editor. "
        "The artist selects exactly one aeAtmos node and runs the block with the updated aeAtmos plugin installed.", "",
        "## Instructions for the language model", "",
        "- Begin with `from aeatmos_nuke import apply_selected_settings`.",
        "- Then call `apply_selected_settings({...})` with a literal Python dictionary using the fields below.",
        "- Keep the import and call as the entire script. Put every change inside the dictionary.",
        "- Use the preset ID and parameter names exactly as listed. If the request only changes the look of the current effect, omit the preset and simulation sections.",
        "- Return the code block only. Ask for clarification instead if a required choice cannot be inferred from the description.", "",
        "**Required key** `schema_version: 1`. **Optional keys** `preset`, `simulation` and `look`. "
        "Omit keys the request leaves unspecified. If you change the preset, its reference height and lifetime replace the existing values before explicit overrides are applied. "
        "Other omitted controls retain their current values. The tool validates all the settings before changing the selected node.", "",
        "Pick one preset based on how the effect forms and moves. Tune the controls for the requested look. "
        "Use look-only changes for opacity, brightness or smoke detail when reusing an existing cache. "
        "Simulation changes require a new preview. Use the plate's camera, scene units, zone, source, collision geometry, depth and lights to establish the shot. "
        "These scene connections are configured by the artist. For a small local emitter or a close-up, check framing and scene scale before changing density.", "",
        "## Presets", "",
        "| Preset ID | Nuke label | Behaviour | Reference height (m) | Reference lifetime (s) |",
        "|---|---|---|---:|---:|",
    ]
    for name in plugplay.preset_names():
        preset = plugplay.load_preset(name)
        height = plugplay.reference_height(preset)
        lifetime = plugplay.reference_lifetime(preset)
        duration = f"{lifetime:.2f}" if lifetime is not None else "Unavailable"
        description = preset["description"]
        if name == "steam_leak":
            description = "Pulsed steam jet. Experimental. The current solve can look laminar."
        lines.append(f"| `{name}` | {preset['label']} | {description} | {height:g} | {duration} |")

    lines.extend(["", "## Fields accepted by apply_selected_settings", "",
                  "| Section | ID | Tab | Units | Range | Starting value | Effect |",
                  "|---|---|---|---|---|---|---|"])
    defaults = plugplay.Controls()
    for control in CONTROLS:
        current = getattr(defaults, control.name)
        default = "Preset reference" if current is None else str(current)
        values = " to ".join(str(limit) for limit in control.bounds) if control.bounds else "Numeric frame"
        if control.name == "quality":
            values = " / ".join(plugplay.QUALITY_CELLS)
        label = control.description.replace("|", "\\|")
        lines.append(f"| {control.section} | `{control.name}` | {control.tab} | {control.units} | {values} | {default} | {label} |")

    lines.extend(["", "## Examples", ""])
    for title, example in EXAMPLES:
        lines.extend([f"### {title}", "", "```python", "from aeatmos_nuke import apply_selected_settings", "",
                      f"apply_selected_settings({json.dumps(example, indent=4)})", "```", ""])
    lines.extend([
        "## Checking the first result", "",
        "- The Script Editor prints which aeAtmos node was updated. Click Simulate when it reports new simulation settings. Look-only changes use the loaded cache.",
        "- Judge shape, coverage and movement in Preview before choosing Final.",
        "- To use Setup → Apply Settings instead, paste only the JSON object (without the import or function call).",
        "- If the fog spreads too quickly, lower speed. For directional drift, adjust wind speed and direction.",
        "- If the shape is right but the fog hides too much of the plate, lower opacity.",
        "- If the layer is too thick in space, lower height and simulate again.",
        "- When the brief needs manual lighting, paths, frame ranges or solver overrides, tell the artist what to change in Nuke. Those fields are set up in Nuke separately.",
        "",
    ])
    return "\n".join(lines)

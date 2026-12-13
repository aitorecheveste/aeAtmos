# aeAtmos artist settings for Nuke

Translate the artist's shot description into one Python code block for the Nuke Script Editor. The artist selects exactly one aeAtmos node and runs the block with the updated aeAtmos plugin installed.

## Instructions for the language model

- Begin with `from aeatmos_nuke import apply_selected_settings`.
- Then call `apply_selected_settings({...})` with a literal Python dictionary using the fields below.
- Keep the import and call as the entire script. Put every change inside the dictionary.
- Use the preset ID and parameter names exactly as listed. If the request only changes the look of the current effect, omit the preset and simulation sections.
- Return the code block only. Ask for clarification instead if a required choice cannot be inferred from the description.

**Required key** `schema_version: 1`. **Optional keys** `preset`, `simulation` and `look`. Omit keys the request leaves unspecified. If you change the preset, its reference height and lifetime replace the existing values before explicit overrides are applied. Other omitted controls retain their current values. The tool validates all the settings before changing the selected node.

Pick one preset based on how the effect forms and moves. Tune the controls for the requested look. Use look-only changes for opacity, brightness or smoke detail when reusing an existing cache. Simulation changes require a new preview. Use the plate's camera, scene units, zone, source, collision geometry, depth and lights to establish the shot. These scene connections are configured by the artist. For a small local emitter or a close-up, check framing and scene scale before changing density.

## Presets

| Preset ID | Nuke label | Behaviour | Reference height (m) | Reference lifetime (s) |
|---|---|---|---:|---:|
| `cigarette_smoke` | Cigarette Smoke | A thin continuous thread rising almost straight from a cigarette, then meandering into translucent curls; a passing draught bends it and fresh smoke rises straight again once it has gone. | 0.312 | 1.25 |
| `creeping_smoke` | Creeping Smoke | Thin tendrils from two side jets, carried by a breeze and evaporating fast: sparse, curly, full of gaps. | 0.1 | 8.33 |
| `dry_ice_burst` | Dry Ice Burst | Thick, energetic dry ice pouring out of a bubbling bowl: billowing, dense, wispy edges. | 0.12 | 12.50 |
| `dry_ice_low` | Low Dry Ice | Dense dry ice tongues with soft edges hugging the floor: they creep, spread sideways and pour down the steps of a low stage; a walker's boots open a channel that closes behind them. | 0.1 | 20.00 |
| `fog_bank` | Fog Bank | A thick, slow wall of fog 30-40 cm high rolling in from one side, with big soft billows. | 0.35 | 50.00 |
| `impact_puff` | Impact Puff | A compact cloud born where a dropped box hits the floor: it bursts out from underneath, opens into a low ragged front, slows down and leaves a hanging tail. | 0.04 | 33.33 |
| `lake_mist` | Lake Mist | A thin, translucent sheet of mist forming over the whole surface and drifting slowly in a light breeze. | 0.03 | 100.00 |
| `stage_fog` | Stage Low Fog | A low-fog machine along the back pushes a creamy, even layer about 10 cm deep across the floor. | 0.08 | 33.33 |
| `steam_leak` | Steam Leak | Pulsed steam jet. Experimental. The current solve can look laminar. | 0.22 | 1.25 |
| `window_haze` | Window Haze | A faint room haze that softens the background and reveals a shaft of light from a high window; it drifts slowly, and a walker crossing the shaft leaves a wake that fades away. | 0.8 | Unavailable |

## Fields accepted by apply_selected_settings

| Section | ID | Tab | Units | Range | Starting value | Effect |
|---|---|---|---|---|---|---|
| simulation | `amount` | Main | × preset | 0 to 2 | 1.0 | Increase the emission rate or the thickness of the preset's initial fog. 1 keeps the preset amount. |
| simulation | `height` | Main | metres | 0.01 to 2 | Preset reference | Raise the characteristic height of the layer or source, depending on the preset. |
| simulation | `speed` | Main | × preset | 0 to 2 | 1.0 | Increase how fast the fog moves and spreads by raising buoyancy and scaling the preset's source velocity and wind. 1 keeps the preset speed. |
| look | `opacity` | Main | × preset | 0 to 3 | 1.0 | Increase optical density so already-simulated fog hides more of the background. 1 keeps the preset density. |
| simulation | `agitation` | Motion | fraction | 0 to 1 | 0.5 | Increase turbulence and curling. 0.5 keeps the preset agitation. |
| simulation | `lifetime` | Motion | seconds | 0.5 to 120 | Preset reference | Increase how long the fog persists by slowing its warming or dissipation. This is a characteristic time, not a hard cutoff. Available only for presets that dissipate. |
| simulation | `wind_direction` | Motion | degrees | -180 to 180 | 0.0 | Turn the added wind in the fog zone. 0 points along the zone's +X axis and 90 along its −Z axis. |
| simulation | `wind_speed` | Motion | metres per second | 0 to 2 | 0.0 | Increase the added wind across the fog zone. 0 adds no wind and retains the preset's own air motion. |
| simulation | `impact_frame` | Motion | frames | Numeric frame | 86.0 | Move the start of the Impact Puff burst to a later frame. Available only for Impact Puff. |
| look | `brightness` | Look | × preset | 0 to 4 | 1.0 | Increase the fog's key and ambient lighting together. 1 keeps the base lighting. |
| look | `wispiness` | Look | × preset | 0 to 2 | 1.0 | Increase the strength of the renderer's fine smoke detail. 1 keeps the preset detail. |
| simulation | `quality` | Setup | mode | preview / medium / final | preview | Increase simulation grid resolution and render sampling quality. Final also enables fine-density upres. |

## Examples

### Thin, translucent lake mist that barely moves

```python
from aeatmos_nuke import apply_selected_settings

apply_selected_settings({
    "schema_version": 1,
    "preset": "lake_mist",
    "simulation": {
        "height": 0.025,
        "speed": 0.65,
        "agitation": 0.15
    },
    "look": {
        "opacity": 0.65,
        "wispiness": 0.75
    }
})
```

### Even stage fog with slightly more coverage

```python
from aeatmos_nuke import apply_selected_settings

apply_selected_settings({
    "schema_version": 1,
    "preset": "stage_fog",
    "simulation": {
        "amount": 1.2
    },
    "look": {
        "wispiness": 0.8
    }
})
```

### Make the current effect more translucent using the loaded cache

```python
from aeatmos_nuke import apply_selected_settings

apply_selected_settings({
    "schema_version": 1,
    "look": {
        "opacity": 0.65
    }
})
```

## Checking the first result

- The Script Editor prints which aeAtmos node was updated. Click Simulate when it reports new simulation settings. Look-only changes use the loaded cache.
- Judge shape, coverage and movement in Preview before choosing Final.
- To use Setup → Apply Settings instead, paste only the JSON object (without the import or function call).
- If the fog spreads too quickly, lower speed. For directional drift, adjust wind speed and direction.
- If the shape is right but the fog hides too much of the plate, lower opacity.
- If the layer is too thick in space, lower height and simulate again.
- When the brief needs manual lighting, paths, frame ranges or solver overrides, tell the artist what to change in Nuke. Those fields are set up in Nuke separately.

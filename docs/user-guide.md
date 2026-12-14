# aeAtmos user guide

## The node

Create the node from **Nodes → Aitor Echeveste → aeAtmos** and connect what your shot has. Everything is optional except the camera.

| Input | What it is |
|---|---|
| `depth` | An image with `depth.Z` of the set (for example the ScanlineRender of the shot), so the fog sits behind what covers it |
| `camera` | The shot camera. **Required** |
| `zone` | A Card lying on the floor. It marks where the fog lives and its size is the simulation size. Without a Card, **zone size** around the origin is used |
| `source` | An Axis: the bowl, the fog machine or the leak. Jets come out along its −Z; sources in the air take its height |
| `geometry` | Collision geometry (ReadGeo, Scene…), static or animated. It is exported and voxelised, and animated geometry pushes the fog |
| `matte` | A matte of something walking through the plate. Its lower edge, projected through the camera onto the floor, becomes an obstacle that follows it |
| `lights` | A DirectLight (the main light direction) and up to two Spotlights (volumetric beams), loose or in a Scene |

**Depth hides, geometry collides.** Depth only hides the fog behind things; geometry is what the fog hits and gets pushed by.

## Setup first

Before the first simulation, check **Setup**:

- **Scene units:** what one Nuke unit means in your scene (metres, centimetres, inches or custom). The simulation works in metres; 10 cm and 10 m of fog behave very differently.
- **Quality:** Preview (default, fast) while you iterate, Final for delivery. Medium sits in between.
- **Zone size (no Card):** the simulation area when no Card is connected. Keep the zone a bit bigger than the frame: a bigger zone at the same quality means bigger cells and less detail.
- **Cache:** cache root, scene name and version (see below).

## Main controls

Pick a **preset** and click **Simulate**. Every control starts at the preset's values and has a physical meaning:

- **amount:** source flow or thickness of the initial layer.
- **height (m):** thickness of the layer.
- **speed:** how fast it runs and spreads.
- **agitation:** from calm (0) to turbulent (1); 0.5 is the preset.
- **lifetime (s):** how long it lasts before evaporating. To fade the fog out, lower the lifetime, not the amount. Greyed out for presets that do not evaporate.
- **wind direction / wind speed:** a global breeze over the zone (0° blows along the Card's X).
- **impact frame** (Impact Puff only): the frame of the impact at the Axis.

All of these change the movement, so they need a new simulation. The live controls update without simulating:

- **opacity** in **Main**;
- **brightness** and **wispiness** (creamy to filaments) in **Look**;
- **HDRI** + **Light from HDRI** in **Look**: sun, sky and ground lighting from an HDRI, brought to the preset's exposure; **spotlight gain** for the beams; **Update camera and lights** if you change those nodes.

If it looks too subtle, raise opacity or brightness before simulating again.

## Comp

`aeAtmos over plate`. The output is premultiplied.

AOVs in **Advanced → AOV**: 0 beauty, 1 key, 2 ambient, 3 alpha, 5 first hit, 6 motion vectors, 7 spotlights (beauty = key + ambient + spotlights). For motion blur, use AOV 6 (pixels per frame) with VectorBlur2.

For clean edges against CG, render at double resolution and scale down, or use a format with overscan.

## Cache and versions

Each simulation writes a new version under `<cache root>/<scene name>/v###/`. The **version** menu lists every version with its state (complete, simulating, partial or stopped), frames, simulation time and size; choosing one loads it. **Refresh** rereads the folder and **Open folder** opens it. To load a loose folder, use **loaded folder → Load folder**.

Each version stores `sim.json` (the simulation), `look.json` (the look), `scene.json` (zone and preset) and `geo/` (exported geometry), so it can be reopened or sent to a farm exactly as it was.

- **Export for farm** reserves the next version with its `sim.json` and a `simulate.sh` (`simulate.bat` on Windows) that runs the simulation without Nuke on any machine with aeAtmos installed. The same `sim.json` on the same device produces the same cache.
- **write VDB** writes `aeatmos.####.vdb` (grids `density`, `temperature`, `vel`) next to the cache, in the zone's frame, in metres.

## Cost of Final quality

Reference: Dry Ice Burst, 48 frames, MacBook Pro M1 Pro. A 3 m zone gives a 1.4 cm voxel and about 5 s per frame, around 0.5 GB of memory and 2 MB of cache per frame. A 6 m zone gives a 2.7 cm voxel and about 1.2 s per frame. Preview is roughly ten times faster. Memory grows with the number of cells, not with the size in metres: Final always uses 220 cells on the long side.

## Advanced

The **Advanced** tab keeps the expert path: a custom simulation JSON instead of the preset, the `aeatmos` command, the camera by name and every render kernel parameter. The simulation runs on the GPU when one is available.

## Settings from a description

[aeAtmos_LLM_Settings.md](aeAtmos_LLM_Settings.md) lists every preset and control for an AI assistant. Give it to the assistant with a description of the shot, select one aeAtmos node and run the returned Python block in Nuke's Script Editor. If the settings change the simulation, the node keeps the current cache until you click **Simulate**. To paste the settings as JSON, use **Setup → Apply Settings**.

## Rendering in terminal mode

The render is a GPU BlinkScript kernel: start Nuke with `--gpu` in terminal or render mode (`Nuke -t --gpu script.py`, `Nuke -x --gpu script.nk`). Without it, scripts that contain aeAtmos nodes are not loaded and `-x` exits with an error instead of hanging on a CPU compile. Simulations for the farm are exported from **Setup → Cache → Export for farm**.

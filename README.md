# aeAtmos

**Fog and smoke simulation for Foundry Nuke.**

aeAtmos simulates low-lying fog, dry ice, haze and smoke for your shot and renders it inside Nuke. The fog follows the floor, pours down steps, flows around your geometry and opens up when something walks through it.

Version 1.0.4-beta · by Aitor Echeveste

**Test build.** For production, use [aeAtmos 1.0.3](https://github.com/aitorecheveste/aeAtmos/releases/tag/v1.0.3). This beta speeds up the simulator. The node controls and EXR cache format are unchanged. See the [changelog](CHANGELOG.md) for measurements and test coverage.

---

## How it works

aeAtmos has two parts:

1. **Simulation, outside Nuke.** A GPU solver (PyTorch) runs in the background while Nuke stays responsive. It writes a versioned EXR cache to disk.
2. **Render, inside Nuke.** A BlinkScript kernel reads the cache, rebuilds the volume, adds detail and lights it with your scene's lights.

Everything that only changes the look (opacity, brightness, wispiness) is live. Anything that changes the movement needs a new simulation.

## Presets

Ten starting points, each with physically meaningful controls:

| Preset | Behaviour |
|---|---|
| Dry Ice Burst | Thick dry ice pouring out of a bubbling bowl |
| Low Dry Ice | Dense tongues hugging the floor and pouring down steps |
| Stage Low Fog | A creamy, even layer pushed across the floor by a low-fog machine |
| Creeping Smoke | Thin tendrils carried by a breeze |
| Fog Bank | A thick, slow wall of fog rolling in |
| Lake Mist | A thin, translucent sheet drifting over a surface |
| Window Haze | Faint room haze revealing a shaft of light from a window |
| Steam Leak | A pulsed steam jet (experimental) |
| Cigarette Smoke | A thin rising thread breaking into curls |
| Impact Puff | A low cloud bursting out where an object hits the floor |

## Requirements

- **Nuke** with BlinkScript. This beta passed terminal tests on macOS with Nuke 15.1v10 and 17.1v3. The Windows test with Nuke 16.0 was on an earlier release. In terminal or render mode start Nuke with `--gpu`.
- **Mac** with Apple Silicon, **Windows** x64 or **Linux** x64/ARM64. Linux, Nuke 16 on macOS and Nuke 15 on Windows have not been tested yet.
- **GPU:** Metal on Apple Silicon; CUDA on Windows and Linux with an NVIDIA card and an up-to-date driver. Turing (RTX 20, Quadro RTX) or newer gets PyTorch 2.15 with CUDA 13.2. Older cards (Maxwell, Pascal, Volta: GTX 900/1000, Quadro M/P, Titan V) are detected by the installer, which installs PyTorch 2.7.1 with CUDA 12.6 instead. Kepler and older, or no NVIDIA GPU: the simulation runs on the CPU, much more slowly. 8 GB of VRAM or more is recommended.
- An internet connection for the first installation (the installer downloads Python 3.11, PyTorch, NumPy and OpenEXR into a private environment). Several GB of disk space for that environment.

## Installation

1. Download [aeAtmos-1.0.4-beta.zip](https://github.com/aitorecheveste/aeAtmos/releases/download/v1.0.4-beta/aeAtmos-1.0.4-beta.zip) from this beta release and extract the whole archive.
2. Open the installer for your system:
   - Mac: `Install aeAtmos (Mac).command`
   - Windows: `Install aeAtmos (Windows).bat`
   - Linux: `Install aeAtmos (Linux).sh`
3. Confirm your Nuke plug-in folder (normally `.nuke` in your home folder) and where to keep the Python environment, then click **Install**.
4. Restart Nuke and open **Nodes → Aitor Echeveste → aeAtmos**.

Full details, including unattended installation: [docs/INSTALL.md](docs/INSTALL.md).

> The release ZIP is the supported way to install. The repository source does not include the 10 MB noise atlas (`Atmos/nuke/resources/aeatmos_noise_atlas.exr`); the installer generates it when it is missing.
>
> To uninstall, run the installer with `--uninstall` (see [docs/INSTALL.md](docs/INSTALL.md)).

## Quick start

1. Create an **aeAtmos** node and connect your shot's **camera** (the only required input).
2. Optionally connect a **Card** on the floor as the zone, an **Axis** as the source, your collision **geometry**, a **depth** image, a **matte** of anything walking through the plate and your **lights**.
3. In **Main**, pick a preset and click **Simulate**. Nuke keeps working while it runs; the new cache version loads when it finishes.
4. Tune amount, height, speed, agitation and lifetime, then simulate again. Opacity, brightness and wispiness update live.
5. Comp `aeAtmos over plate`. The output is premultiplied.

Work in **Preview** quality and switch to **Final** in **Setup** for delivery. More in the [user guide](docs/user-guide.md).

## Describe the shot in words

[docs/aeAtmos_LLM_Settings.md](docs/aeAtmos_LLM_Settings.md) describes every preset and control for an AI assistant. Give it to your assistant together with a description of the shot; it returns a few lines of Python that set the controls on the selected aeAtmos node. The AI sets the controls, not the smoke: aeAtmos still simulates it.

## Repository layout

| Path | Contents |
|---|---|
| `Atmos/src/aeatmos/` | Simulator (Python, PyTorch) |
| `Atmos/blink/` | BlinkScript render kernels |
| `Atmos/nuke/` | Nuke node, scene export and progress modules |
| `Atmos/presets/` | Preset definitions |
| `installer/` and the three launchers | Cross-platform installer |
| `docs/` | Installation, user guide and AI settings |
| `examples/showcase/` | The ten presets set up in one Nuke script (reference videos only in the release ZIP) |
| `hooks/` | Publication guard for this repository |

## Licence

MIT. See [LICENSE.md](LICENSE.md).


---

## For maintainers

This repository is a selected publication copy of the private development project, assembled by its `tools/export_github.py`. Activate the publication guard in every clone before pushing:

```sh
brew install gitleaks
git config core.hooksPath hooks
```

The guard blocks unapproved paths, binary files, personal absolute paths and possible credentials anywhere in the outgoing history. Do not bypass it. The noise atlas and the installer ZIP are attached to the GitHub release instead of being committed.

Made by [Aitor Echeveste](https://aitorecheveste.com).

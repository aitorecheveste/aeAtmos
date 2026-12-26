# Changelog

## 1.0.4-beta · December 2026

The simulator spends less time solving pressure, sampling velocities and calculating density limits. Nuke controls, presets, render kernels and the EXR cache format are unchanged.

On an Apple M6, the same 240-frame moving-obstacle scene at 2.5 cm took 64.0 seconds on the GPU with Metal, down from 79.1 seconds. On the CPU it took 103.9 seconds, down from 206.8 seconds. These are medians of five runs per version, including simulation and cache writes. Nuke render time is excluded.

At 1.25 cm on the same Mac GPU, all 720 EXR files matched 1.0.3 byte for byte.

In terminal tests on macOS, Nuke 15.1v10 and 17.1v3 both opened the 1.0.3 showcase with all ten aeAtmos nodes. In each version of Nuke, rendering the test frame from a 1.0.3 cache and a beta cache produced identical PNGs. Windows, CUDA and Linux still need testing with this beta.

## 1.0.3 — December 2026

Support for older NVIDIA GPUs, reported by a user with a Quadro M4000 (Windows).

- **Older NVIDIA GPUs work.** PyTorch 2.15 with CUDA 13.2 only runs on Turing (compute capability 7.5) and newer, so
  Maxwell, Pascal and Volta cards failed with "no kernel image is available" and "Solver exited with code 1". The
  installer now runs a small operation on the GPU and, on those cards, installs PyTorch 2.7.1 with CUDA 12.6.
- **Real GPU check before simulating.** `torch.cuda.is_available()` returned True even when PyTorch had no kernels
  for the card. The simulator now runs a tiny operation on the GPU first; if it fails it simulates on the CPU and
  Nuke says why, instead of failing.
- **Clear error in Nuke** when the GPU is not supported, with what to do.
- GPU requirements and a compatibility table in `docs/INSTALL.md` and the README.

## 1.0.2 — December 2026

- **Render mode without `--gpu` no longer hangs.** `Nuke -x script.nk` (or a `-t` script that opens a script) with
  aeAtmos nodes and without `--gpu` waited forever on the CPU compile of the render kernel. Such scripts now fail to
  load with the `--gpu` message, so a farm job ends with an error instead of hanging.
- The simulation progress shows the last frame (`24/24`) while the cache is finished.
- Linux, Nuke 16 on macOS and Nuke 15 on Windows are marked as not tested yet.
- aeAtmos is now released under the MIT licence (`LICENSE.md`, also in the installer ZIP).

## 1.0.1 — December 2026

Fixes from the first Windows/CUDA test (Nuke 16.0v6, RTX A6000) and the macOS retest (Nuke 15.1, M1 Pro). Nuke 15
and 16, Mac and Windows.

- **Simulate from the node could stop updating.** Python's garbage collector could discard the progress monitor
  while the simulator kept running: the status stayed on "Simulating first frame", the cache never loaded and the
  version stayed marked as simulating. The monitor is now kept alive until the simulation ends. Affects 1.0 on all
  platforms.

- **Windows: Simulate failed with `WinError 123`.** Paths in the cache knobs were stored with backslashes and
  Nuke's TCL evaluation turned `\a` into a control character. Path knobs are now stored with forward slashes and
  plain paths are read without TCL evaluation; paths typed with backslashes are normalised.
- **Showcase stays portable after Simulate.** When the cache root is an expression such as
  `[file dirname [value root.name]]/aeAtmos_cache`, the loaded version is written relative to it instead of as an
  absolute path, so the script can be moved with its caches.
- **Terminal mode without `--gpu` no longer hangs.** The render kernel's CPU compile does not
  finish in a reasonable time; aeAtmos now stops with a clear message (Nuke must be started with `--gpu` for
  `-t`/`-x`). Set `AEATMOS_ALLOW_CPU_BLINK=1` to try the CPU anyway.
- **Windows installer works from PowerShell 7 terminals** (it failed with "Get-FileHash is not recognized") and
  returns a non-zero exit code on failure (it used to exit 0 after the pause).
- **The installer generates the noise atlas** when it is missing (installs from source work), after the Python
  environment is ready and before Nuke files are touched.
- **Uninstall:** run the launcher with `--uninstall` (add `--remove-data` to delete the Python environment). It
  removes the aeAtmos blocks and the plug-in folder; the startup files are restored byte for byte.
- Installing no longer rewrites line endings or trailing blank lines of existing `init.py`/`menu.py`.
- 1.0.x releases share the Python/PyTorch environment, so updating does not download PyTorch again.
- Fewer warnings: the unused `fine` Read is disabled, and the light atlas format is reused instead of duplicated.

## 1.0 — December 2026

First release.

- GPU fog and smoke simulator running outside Nuke, with versioned EXR caches and optional OpenVDB output.
- BlinkScript volume render inside Nuke with key, ambient and spotlight lighting, HDRI lighting, depth occlusion and AOVs.
- aeAtmos node with camera, zone, source, geometry, depth, matte and lights inputs.
- Ten presets: Dry Ice Burst, Low Dry Ice, Stage Low Fog, Creeping Smoke, Fog Bank, Lake Mist, Window Haze, Steam Leak (experimental), Cigarette Smoke and Impact Puff.
- Preview and Final quality, background simulation with progress, farm export.
- Settings from a shot description through an AI assistant (`docs/aeAtmos_LLM_Settings.md`).
- One installer for Mac (Apple Silicon), Windows x64 and Linux.
- Showcase Nuke script with the ten presets and the AI settings guide included in the installer ZIP.

# aeAtmos 1.0.4-beta installer

This is a test build. For production, use [aeAtmos 1.0.3](https://github.com/aitorecheveste/aeAtmos/releases/tag/v1.0.3). This beta has been tested on Apple Silicon. Windows, CUDA and Linux still need testing with this build.

Extract the entire archive and open the installer for your system:

- **Mac (Apple Silicon):** `Install aeAtmos (Mac).command`
- **Windows (x64):** `Install aeAtmos (Windows).bat`
- **Linux (x64 or ARM64):** `Install aeAtmos (Linux).sh` (not tested yet)

An internet connection is needed for the first installation.

1. The installer looks for Nuke and suggests your Nuke user plug-in folder, normally `.nuke` in your home folder. Use **Change…** if your setup loads plug-ins from another folder.
2. If the Aitor Echeveste tools are already in that folder, aeAtmos is added to them. If not, the folder is created with aeAtmos inside.
3. Choose where to keep Python, PyTorch and the downloads (several GB). You can pick another disk; it must be connected when you simulate.
4. Click **Install**, then restart Nuke and open **Nodes → Aitor Echeveste → aeAtmos**. Connect a camera and click **Simulate**.

The installer sets up a private Python 3.11 environment with PyTorch, NumPy and OpenEXR. It does not change your system Python. aeAtmos 1.0 does not download model weights. Simulation caches have their own location in **Setup → Cache**.

The simulation runs on the GPU: Metal on Apple Silicon, CUDA on Windows and Linux with an NVIDIA card and an up-to-date driver. Without an NVIDIA GPU it runs on the CPU, much more slowly.

| NVIDIA GPU | Compute capability | PyTorch installed |
|---|---|---|
| Turing, Ampere, Ada, Hopper, Blackwell (RTX 20 and newer, Quadro RTX, RTX A/Ada) | 7.5 or newer | 2.15 with CUDA 13.2 |
| Maxwell, Pascal, Volta (GTX 900/1000, Quadro M/P, Titan V) | 5.0 to 7.0 | 2.7.1 with CUDA 12.6 |
| Kepler and older | below 5.0 | none: the simulation runs on the CPU |

The installer runs a small operation on the GPU to choose the build. If you change graphics card, or PyTorch was replaced by hand, run the installer again: it repairs the environment without downloading Python again. If the simulation ever has to fall back to the CPU, aeAtmos tells you in Nuke and the log says why.

For scripted installations, run the launcher with `--yes --nuke-dir "/path/to/.nuke"` and, optionally, `--data-dir "/path/to/dependencies"` and `--python "/path/to/python3.11"`. The installer creates an isolated environment even when a base interpreter is supplied. It exits with a non-zero code if anything fails.

## Updating

Close Nuke before you update. Run the new installer over the old version, choose the same folders and restart Nuke. This replaces the installed aeAtmos plug-in. Versions in the 1.0.x series share the Python environment. Older NVIDIA cards may need to download the compatible PyTorch build again.

To go back, close Nuke and run the [1.0.3 installer](https://github.com/aitorecheveste/aeAtmos/releases/download/v1.0.3/aeAtmos-1.0.3.zip) using the same folders. Keep your existing caches.

## Uninstalling

Run the launcher with `--uninstall` (add `--yes` to skip the question and `--nuke-dir` if you installed into another folder). It removes the aeAtmos blocks from `init.py`/`menu.py` and the aeAtmos plug-in folder. The Python environment is kept unless you add `--remove-data`. Simulation caches are never deleted.

## Terminal mode and render farms

The render is a GPU BlinkScript kernel. Start Nuke with `--gpu` in terminal or render mode, for example `Nuke -t --gpu script.py` or `Nuke -x --gpu script.nk`. Without it, Nuke compiles the kernel for the CPU, which does not finish in a reasonable time; aeAtmos stops with a message instead, and scripts that contain aeAtmos nodes are not loaded (`-x` exits with an error). The simulation itself can run on any machine with the installed environment: use **Export for farm** in **Setup → Cache**.

## Also in this package

- **`LICENSE.md`:** aeAtmos is released under the MIT licence.

- **`Showcase/aeAtmos_Showcase.nk`:** the ten presets set up side by side, each with its scene, camera and lights, next to a reference render of the result. The caches are not included: open the script after installing, select a preset's aeAtmos node and click **Simulate**. Caches are written to `Showcase/aeAtmos_cache`.
- **`aeAtmos_LLM_Settings.md`:** give this file to an AI assistant together with a description of your shot. It returns a short Python block that sets the controls of the selected aeAtmos node in Nuke's Script Editor.

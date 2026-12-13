# aeAtmos 1.0 installer

Extract the entire archive and open the installer for your system:

- **Mac (Apple Silicon):** `Install aeAtmos (Mac).command`
- **Windows (x64):** `Install aeAtmos (Windows).bat`
- **Linux (x64 or ARM64):** `Install aeAtmos (Linux).sh`

An internet connection is needed for the first installation.

1. The installer looks for Nuke and suggests your Nuke user plug-in folder, normally `.nuke` in your home folder. Use **Change…** if your setup loads plug-ins from another folder.
2. If the Aitor Echeveste tools are already in that folder, aeAtmos is added to them. If not, the folder is created with aeAtmos inside.
3. Choose where to keep Python, PyTorch and the downloads (several GB). You can pick another disk; it must be connected when you simulate.
4. Click **Install**, then restart Nuke and open **Nodes → Aitor Echeveste → aeAtmos**. Connect a camera and click **Simulate**.

The installer sets up a private Python 3.11 environment with PyTorch, NumPy and OpenEXR. It does not change your system Python. aeAtmos 1.0 does not download model weights. Simulation caches have their own location in **Setup → Cache**.

The simulation runs on the GPU: Metal on Apple Silicon, CUDA on Windows and Linux with an NVIDIA card and an up-to-date driver. Without an NVIDIA GPU it runs on the CPU, much more slowly.

For scripted installations, run the launcher with `--yes --nuke-dir "/path/to/.nuke"` and, optionally, `--data-dir "/path/to/dependencies"` and `--python "/path/to/python3.11"`. The installer creates an isolated environment even when a base interpreter is supplied.

## Also in this package

- **`Showcase/aeAtmos_Showcase.nk`:** the ten presets set up side by side, each with its scene, camera and lights, next to a reference render of the result. The caches are not included: open the script after installing, select a preset's aeAtmos node and click **Simulate**. Caches are written to `Showcase/aeAtmos_cache`.
- **`aeAtmos_LLM_Settings.md`:** give this file to an AI assistant together with a description of your shot. It returns a short Python block that sets the controls of the selected aeAtmos node in Nuke's Script Editor.

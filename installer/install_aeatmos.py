"""Install aeAtmos on macOS, Windows or Linux: Nuke plug-in folder, private Python and simulation dependencies."""

import argparse
import json
import os
import platform
import queue
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from install_nuke import install as install_nuke, uninstall as uninstall_nuke  # noqa: E402

VERSION = "1.0.4-beta"
RUNTIME_VERSION = "1.0"  # Python/PyTorch environment; 1.0.x releases share it, so updates skip the large download.
NOISE_ATLAS = Path("nuke") / "resources" / "aeatmos_noise_atlas.exr"
CURRENT_TORCH = "2.15"
LEGACY_TORCH = "2.7.1"
LEGACY_TORCH_BACKEND = "cu126"
LEGACY_GPU_EXIT = 3
DEVICE_PROBE = """
import sys
import numpy, OpenEXR, torch
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    try:
        (torch.ones(3, device="cuda") + 1).sum().item()
    except RuntimeError:
        print(f"device: cuda not usable, {name} (compute capability {major}.{minor}), torch {torch.__version__}")
        sys.exit(3)
    print(f"device: cuda, {name} (compute capability {major}.{minor}), torch {torch.__version__}")
elif torch.backends.mps.is_available():
    print("device: mps")
else:
    print("device: cpu")
"""
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
SOURCE = PACKAGE_ROOT / "Atmos"
SUITE_NAME = "Aitor_Echeveste"
LEGACY_SUITE_NAME = "AitorEcheveste"
SUPPORTED = {("Darwin", "arm64"), ("Windows", "AMD64"), ("Linux", "x86_64"), ("Linux", "aarch64")}


@dataclass
class Layout:
    nuke_dir: Path
    suite: Path
    atmos: Path
    suite_exists: bool


def system_key() -> tuple[str, str]:
    machine = platform.machine()
    return platform.system(), {"x86_64": "AMD64"}.get(machine, machine) if platform.system() == "Windows" else machine


def default_nuke_dir() -> Path:
    return Path.home() / ".nuke"


def find_nuke_installations() -> list[Path]:
    system = platform.system()
    if system == "Darwin":
        patterns = [(Path("/Applications"), "Nuke*/Nuke*.app"), (Path("/Applications"), "Nuke*.app"),
                    (Path.home() / "Applications", "Nuke*/Nuke*.app")]
    elif system == "Windows":
        roots = {Path(os.environ.get(name, "")) for name in ("ProgramFiles", "ProgramW6432") if os.environ.get(name)}
        patterns = [(root, "Nuke*/Nuke*.exe") for root in roots]
    else:
        patterns = [(Path(root), "Nuke*/Nuke*") for root in ("/usr/local", "/opt", str(Path.home()))]
    found = set()
    for root, pattern in patterns:
        if root.is_dir():
            found.update(path for path in root.glob(pattern) if path.suffix in {".app", ".exe", ""} and path.name[4:5].isdigit())
    return sorted(found)


def nuke_versions(installations: list[Path]) -> list[str]:
    return sorted({path.stem for path in installations})


def resolve_layout(nuke_dir: Path) -> Layout:
    suite = nuke_dir / SUITE_NAME
    if suite.is_dir():
        return Layout(nuke_dir, suite, suite / "Atmos", True)
    legacy = nuke_dir / LEGACY_SUITE_NAME
    if legacy.is_dir():
        return Layout(nuke_dir, legacy, legacy / "aeTools" / "Atmos", True)
    return Layout(nuke_dir, suite, suite / "Atmos", False)


def default_runtime(layout: Layout) -> Path:
    if platform.system() == "Windows" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "aeAtmos" / RUNTIME_VERSION
    return layout.atmos / ".runtime"


def runtime_for_choice(chosen: Path | None, layout: Layout) -> Path:
    return chosen / "aeAtmos-runtime" / RUNTIME_VERSION if chosen else default_runtime(layout)


def venv_python(runtime: Path) -> Path:
    if platform.system() == "Windows":
        return runtime / "venv" / "Scripts" / "python.exe"
    return runtime / "venv" / "bin" / "python"


def validate_nuke_dir(nuke_dir: Path) -> None:
    if any(part.endswith(".app") for part in nuke_dir.parts):
        raise ValueError("Select the Nuke user plug-in folder (.nuke), not the Nuke application.")


def gpu_note() -> str:
    if platform.system() == "Darwin":
        return "The simulation will use the Apple GPU (Metal)."
    if shutil.which("nvidia-smi"):
        return "NVIDIA driver found: the simulation will use CUDA."
    return "No NVIDIA driver was found. The simulation will run on the CPU and will be much slower."


def probe_runtime(python: Path, environment: dict[str, str], log) -> int:
    log("Checking the simulation device...")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run([str(python), "-I", "-W", "ignore", "-c", DEVICE_PROBE], env=environment,
                            capture_output=True, text=True, errors="replace", creationflags=flags)
    for line in (result.stdout + result.stderr).splitlines():
        log(line.rstrip())
    if result.returncode not in (0, LEGACY_GPU_EXIT):
        raise RuntimeError(f"Step failed ({result.returncode}): device check")
    return result.returncode


def install_legacy_torch(uv_command: list[str], python: Path, environment: dict[str, str], log) -> None:
    log(f"This NVIDIA GPU is too old for PyTorch {CURRENT_TORCH} (it needs compute capability 7.5 or newer). "
        f"Installing PyTorch {LEGACY_TORCH} with CUDA 12.6, which supports Maxwell, Pascal and Volta GPUs...")
    run_step(uv_command + ["pip", "install", "--python", str(python), f"torch=={LEGACY_TORCH}",
                           "--torch-backend", LEGACY_TORCH_BACKEND], environment, log)
    if probe_runtime(python, environment, log) == LEGACY_GPU_EXIT:
        log("The GPU still cannot run PyTorch. aeAtmos will simulate on the CPU, which is much slower.")


def run_step(command: list[str], environment: dict[str, str], log) -> None:
    log("$ " + " ".join(command))
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="replace", creationflags=flags)
    for line in process.stdout:
        log(line.rstrip())
    if process.wait() != 0:
        raise RuntimeError(f"Step failed ({process.returncode}): {command[1] if len(command) > 1 else command[0]}")


def install(layout: Layout, runtime: Path, uv: Path, python_cache: Path | None, base_python: Path | None, log) -> Path:
    if not (SOURCE / "uv.lock").is_file():
        raise RuntimeError("Extract the entire aeAtmos ZIP before running the installer.")
    validate_nuke_dir(layout.nuke_dir)
    layout.nuke_dir.mkdir(parents=True, exist_ok=True)
    downloads = runtime / "downloads"
    (runtime / "bin").mkdir(parents=True, exist_ok=True)
    downloads.mkdir(parents=True, exist_ok=True)
    runtime_uv = runtime / "bin" / uv.name
    if uv.resolve() != runtime_uv.resolve():
        shutil.copy2(uv, runtime_uv)
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("PYTHON", "UV_", "VIRTUAL_ENV"))}
    environment.update({
        "UV_PYTHON_INSTALL_DIR": str(runtime / "python"),
        "UV_PYTHON_CACHE_DIR": str(python_cache or downloads / "python"),
        "UV_CACHE_DIR": str(downloads / "packages"),
        "UV_PROJECT_ENVIRONMENT": str(runtime / "venv"),
        "UV_LINK_MODE": "copy",
    })
    uv_command = [str(runtime_uv), "--no-config"]
    if base_python is None:
        log("Installing Python 3.11...")
        run_step(uv_command + ["python", "install", "3.11", "--no-bin"], environment, log)
        found = subprocess.run(uv_command + ["python", "find", "3.11", "--managed-python", "--no-project"],
                               env=environment, capture_output=True, text=True, check=True,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        base_python = Path(found.stdout.strip())
    log("Installing the simulation dependencies (PyTorch is large, this can take several minutes)...")
    run_step(uv_command + ["sync", "--project", str(SOURCE), "--python", str(base_python), "--no-python-downloads",
                           "--locked", "--no-dev", "--no-install-project"], environment, log)
    python = venv_python(runtime)
    if probe_runtime(python, environment, log) == LEGACY_GPU_EXIT:
        install_legacy_torch(uv_command, python, environment, log)
    if not (SOURCE / NOISE_ATLAS).is_file():
        log("Generating the render noise atlas (one time, under a minute)...")
        run_step([str(python), "-I", str(SOURCE / "run_simulator.py"), "noise-atlas", "--out", str(SOURCE / NOISE_ATLAS)],
                 environment, log)
    log("Adding aeAtmos to Nuke...")
    install_nuke(layout.nuke_dir, layout.suite, layout.atmos, downloads, python, SOURCE)
    log(f"Installed in {layout.atmos}")
    return python


def describe_layout(layout: Layout) -> str:
    if layout.suite_exists:
        return f"Aitor Echeveste tools found. aeAtmos will be added to:\n{layout.atmos}"
    return f"No Aitor Echeveste tools folder yet. It will be created with aeAtmos inside:\n{layout.atmos}"


def run_gui(options) -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title(f"Install aeAtmos {VERSION}")
    root.minsize(640, 0)
    frame = ttk.Frame(root, padding=18)
    frame.grid(sticky="nsew")
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)

    state = {"layout": resolve_layout(options.nuke_dir or default_nuke_dir()), "data_dir": options.data_dir}
    versions = nuke_versions(find_nuke_installations())
    nuke_found = ", ".join(versions) if versions else "No Nuke installation found in the usual folders."

    ttk.Label(frame, text="Nuke", font=("TkDefaultFont", 13, "bold")).grid(row=0, column=0, sticky="w")
    ttk.Label(frame, text=nuke_found, wraplength=600).grid(row=1, column=0, sticky="w", pady=(2, 6))
    nuke_var = tk.StringVar()
    layout_var = tk.StringVar()
    ttk.Label(frame, text="Nuke plug-in folder (.nuke)").grid(row=2, column=0, sticky="w")
    nuke_row = ttk.Frame(frame)
    nuke_row.grid(row=3, column=0, sticky="ew")
    nuke_row.columnconfigure(0, weight=1)
    ttk.Entry(nuke_row, textvariable=nuke_var, state="readonly").grid(row=0, column=0, sticky="ew")
    ttk.Label(frame, textvariable=layout_var, wraplength=600, foreground="#555").grid(row=4, column=0, sticky="w", pady=(4, 14))

    ttk.Label(frame, text="Python, PyTorch and downloads", font=("TkDefaultFont", 13, "bold")).grid(row=5, column=0, sticky="w")
    ttk.Label(frame, text="Several GB. Pick another disk if you prefer; it must be connected when you simulate.",
              wraplength=600).grid(row=6, column=0, sticky="w", pady=(2, 6))
    runtime_var = tk.StringVar()
    runtime_row = ttk.Frame(frame)
    runtime_row.grid(row=7, column=0, sticky="ew")
    runtime_row.columnconfigure(0, weight=1)
    ttk.Entry(runtime_row, textvariable=runtime_var, state="readonly").grid(row=0, column=0, sticky="ew")
    ttk.Label(frame, text=gpu_note(), wraplength=600, foreground="#555").grid(row=8, column=0, sticky="w", pady=(10, 10))

    def refresh():
        layout = state["layout"]
        nuke_var.set(str(layout.nuke_dir))
        layout_var.set(describe_layout(layout))
        runtime_var.set(str(runtime_for_choice(state["data_dir"], layout)))

    def choose_nuke():
        folder = filedialog.askdirectory(title="Select the Nuke user plug-in folder (.nuke)",
                                         initialdir=str(state["layout"].nuke_dir))
        if folder:
            try:
                validate_nuke_dir(Path(folder))
            except ValueError as error:
                messagebox.showerror("aeAtmos", str(error))
                return
            state["layout"] = resolve_layout(Path(folder))
            refresh()

    def choose_runtime():
        folder = filedialog.askdirectory(title="Select a folder for Python, PyTorch and downloads")
        if folder:
            state["data_dir"] = Path(folder)
            refresh()

    ttk.Button(nuke_row, text="Change…", command=choose_nuke).grid(row=0, column=1, padx=(6, 0))
    ttk.Button(runtime_row, text="Change…", command=choose_runtime).grid(row=0, column=1, padx=(6, 0))

    progress = ttk.Progressbar(frame, mode="indeterminate")
    log_view = tk.Text(frame, height=12, width=90, state="disabled", wrap="none")
    buttons = ttk.Frame(frame)
    buttons.grid(row=11, column=0, sticky="e", pady=(12, 0))
    messages: queue.Queue = queue.Queue()
    result = {"code": 1}

    def log(line):
        messages.put(("log", line))

    def pump():
        while not messages.empty():
            kind, payload = messages.get()
            if kind == "log":
                log_view.configure(state="normal")
                log_view.insert("end", payload + "\n")
                log_view.see("end")
                log_view.configure(state="disabled")
            elif kind == "done":
                progress.stop()
                result["code"] = 0
                install_button.configure(text="Close", state="normal", command=root.destroy)
                messagebox.showinfo("aeAtmos", "aeAtmos is installed.\nRestart Nuke and open Nodes > Aitor Echeveste > aeAtmos.")
            elif kind == "error":
                progress.stop()
                install_button.configure(text="Close", state="normal", command=root.destroy)
                messagebox.showerror("aeAtmos", f"The installation failed:\n{payload}\n\nThe log above has the details.")
        root.after(100, pump)

    def worker():
        try:
            install(state["layout"], runtime_for_choice(state["data_dir"], state["layout"]), options.uv,
                    options.python_cache, options.python, log)
            messages.put(("done", None))
        except Exception as error:
            messages.put(("error", str(error)))

    def start():
        install_button.configure(state="disabled")
        cancel_button.grid_remove()
        for child in (*nuke_row.winfo_children(), *runtime_row.winfo_children()):
            if isinstance(child, ttk.Button):
                child.configure(state="disabled")
        progress.grid(row=9, column=0, sticky="ew")
        log_view.grid(row=10, column=0, sticky="nsew", pady=(8, 0))
        frame.rowconfigure(10, weight=1)
        progress.start(12)
        threading.Thread(target=worker, daemon=True).start()

    cancel_button = ttk.Button(buttons, text="Cancel", command=root.destroy)
    cancel_button.grid(row=0, column=0, padx=(0, 6))
    install_button = ttk.Button(buttons, text="Install", command=start)
    install_button.grid(row=0, column=1)
    refresh()
    root.after(100, pump)
    root.lift()
    root.attributes("-topmost", True)
    root.after(500, lambda: root.attributes("-topmost", False))
    root.mainloop()
    return result["code"]


def ask_path(prompt: str, default: Path) -> Path:
    answer = input(f"{prompt}\n[{default}] (Enter to accept): ").strip()
    return Path(answer).expanduser() if answer else default


def remove_runtime(settings: dict, log) -> None:
    """Delete the private Python/PyTorch environment recorded at install time (its aeAtmos-runtime version folder)."""
    python = settings.get("python")
    if not python:
        log("No environment was recorded; nothing else to remove.")
        return
    runtime = Path(python).parent.parent.parent  # <runtime>/venv/{bin|Scripts}/python
    if not (runtime / "venv").is_dir() or not (runtime / "bin").is_dir():
        log(f"Not removing {runtime}: it does not look like an aeAtmos environment.")
        return
    shutil.rmtree(runtime)
    log(f"Removed {runtime}")
    if runtime.parent.name == "aeAtmos-runtime" and not any(runtime.parent.iterdir()):
        runtime.parent.rmdir()


def run_uninstall(options) -> int:
    layout = resolve_layout(options.nuke_dir or default_nuke_dir())
    print(f"aeAtmos {VERSION} uninstaller: {layout.atmos}")
    if not options.yes and input("Remove aeAtmos from this Nuke folder? [y/N] ").strip().lower() != "y":
        print("Nothing removed.")
        return 1
    settings = uninstall_nuke(layout.nuke_dir, layout.suite, layout.atmos, print)
    if options.remove_data:
        remove_runtime(settings, print)
    elif settings.get("python"):
        print(f"The Python/PyTorch environment was kept: {Path(settings['python']).parent.parent.parent}\n"
              "Run again with --remove-data to delete it.")
    print("aeAtmos is uninstalled. Restart Nuke.")
    return 0


def run_console(options) -> int:
    print(f"aeAtmos {VERSION} installer")
    versions = nuke_versions(find_nuke_installations())
    print("Nuke found: " + (", ".join(versions) if versions else "none in the usual folders"))
    nuke_dir = options.nuke_dir or default_nuke_dir()
    if not options.yes:
        nuke_dir = ask_path("Nuke user plug-in folder (.nuke):", nuke_dir)
    layout = resolve_layout(nuke_dir)
    print(describe_layout(layout))
    runtime = runtime_for_choice(options.data_dir, layout)
    if not options.yes:
        runtime = ask_path("Folder for Python, PyTorch and downloads:", runtime)
    print(gpu_note())
    install(layout, runtime, options.uv, options.python_cache, options.python, print)
    print("Restart Nuke and open Nodes > Aitor Echeveste > aeAtmos.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uv", type=Path, required=True)
    parser.add_argument("--python-cache", type=Path)
    parser.add_argument("--python", type=Path, help="base Python 3.11 for the isolated environment")
    parser.add_argument("--nuke-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--console", action="store_true")
    parser.add_argument("--yes", action="store_true", help="accept the suggested folders without asking")
    parser.add_argument("--uninstall", action="store_true", help="remove aeAtmos from the Nuke folder")
    parser.add_argument("--remove-data", action="store_true", help="with --uninstall, also delete the Python/PyTorch environment")
    options = parser.parse_args()
    if options.uninstall:
        return run_uninstall(options)
    if system_key() not in SUPPORTED:
        print(f"aeAtmos {VERSION} supports Apple Silicon Macs, Windows x64 and Linux; this is {platform.system()} "
              f"{platform.machine()}.", file=sys.stderr)
        return 1
    if options.console or options.yes:
        return run_console(options)
    try:
        return run_gui(options)
    except ImportError:
        return run_console(options)
    except Exception as error:
        if type(error).__name__ == "TclError":
            return run_console(options)
        raise


if __name__ == "__main__":
    sys.exit(main())

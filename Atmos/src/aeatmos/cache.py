"""Versioned caches: <cache root>/<scene name>/v001, v002, ...

Standard library only, so Nuke's own Python can import it (the gizmo lists and loads versions with it).
A version is complete when the simulation wrote run.json at the end; without it, it is still being simulated
or the run stopped (see `VersionInfo.state`).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

VERSION_PATTERN = re.compile(r"^v(\d{3,})$")
FRAME_PATTERN = re.compile(r"^aeatmos\.(\d+)\.exr$")
CACHE_ROOT_VARIABLE = "AEATMOS_CACHE_ROOT"
DEFAULT_CACHE_ROOT = Path(__file__).resolve().parents[2] / "cache"
FARM_SCRIPT = "simulate.bat" if os.name == "nt" else "simulate.sh"


@dataclass
class VersionInfo:
    name: str
    path: str
    state: str
    frames_written: int
    frames_expected: int
    first_frame: int | None
    last_frame: int | None
    seconds: float | None
    size_bytes: int
    modified: float

    def label(self) -> str:
        frames = f"{self.first_frame}-{self.last_frame}" if self.first_frame is not None else "no frames"
        detail = f"{self.state}, {frames}"
        if self.seconds is not None:
            detail += f", {self.seconds / 60.0:.1f} min"
        return f"{self.name} ({detail}, {self.size_bytes / 1e9:.2f} GB)"


def cache_root(explicit: str | os.PathLike | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    if os.environ.get(CACHE_ROOT_VARIABLE):
        return Path(os.environ[CACHE_ROOT_VARIABLE]).expanduser()
    return DEFAULT_CACHE_ROOT


def version_number(path: Path) -> int | None:
    match = VERSION_PATTERN.match(path.name)
    return int(match.group(1)) if match else None


def version_dirs(scene_dir: Path) -> list[Path]:
    if not scene_dir.is_dir():
        return []
    return sorted((child for child in scene_dir.iterdir() if child.is_dir() and version_number(child) is not None),
                  key=version_number)


def next_version_dir(scene_dir: Path) -> Path:
    existing = [version_number(path) for path in version_dirs(scene_dir)]
    return scene_dir / f"v{max(existing, default=0) + 1:03d}"


def _expected_frames(version_dir: Path) -> int:
    try:
        sim = json.loads((version_dir / "sim.json").read_text())
    except (OSError, json.JSONDecodeError):
        return 0
    return int(sim.get("output", {}).get("frames", 0))


def version_info(version_dir: Path, process_alive: bool | None = None) -> VersionInfo:
    frames = sorted(int(match.group(1)) for entry in os.scandir(version_dir)
                    if (match := FRAME_PATTERN.match(entry.name)))
    size = sum(entry.stat().st_size for entry in os.scandir(version_dir) if entry.is_file())
    run_path = version_dir / "run.json"
    seconds = None
    if run_path.is_file():
        try:
            seconds = float(json.loads(run_path.read_text()).get("seconds"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            seconds = None
        state = "complete"
    elif process_alive is None:
        state = "partial"
    else:
        state = "simulating" if process_alive else "stopped"
    return VersionInfo(
        name=version_dir.name, path=str(version_dir), state=state, frames_written=len(frames),
        frames_expected=_expected_frames(version_dir), first_frame=frames[0] if frames else None,
        last_frame=frames[-1] if frames else None, seconds=seconds, size_bytes=size,
        modified=version_dir.stat().st_mtime,
    )


def list_versions(scene_dir: Path) -> list[VersionInfo]:
    return [version_info(path) for path in version_dirs(scene_dir)]


def latest_complete(scene_dir: Path) -> Path | None:
    complete = [Path(info.path) for info in list_versions(scene_dir) if info.state == "complete"]
    return complete[-1] if complete else None


def write_farm_script(version_dir: Path, command: list[str], working_dir: Path, windows: bool = os.name == "nt") -> Path:
    """A shell script that reproduces this version without Nuke: the same sim.json into the same folder."""
    script = version_dir / ("simulate.bat" if windows else "simulate.sh")
    arguments = command + ["simulate", "--config", str(version_dir / "sim.json"), "--out", str(version_dir)]
    if windows:
        lines = ["@echo off", "rem aeAtmos: simulate this cache version on any machine with the aeatmos package.",
                 f'cd /d "{working_dir}"', subprocess.list2cmdline(arguments)]
        script.write_text("\r\n".join(lines) + "\r\n")
        return script
    lines = ["#!/bin/sh", "# aeAtmos: simulate this cache version on any machine with the aeatmos package.",
             "set -e", f"cd {shlex.quote(str(working_dir))}", " ".join(shlex.quote(part) for part in arguments)]
    script.write_text("\n".join(lines) + "\n")
    script.chmod(0o755)
    return script


def as_json(infos: list[VersionInfo]) -> str:
    return json.dumps([asdict(info) for info in infos], indent=2)


if __name__ == "__main__":
    print(as_json(list_versions(Path(sys.argv[1]))))

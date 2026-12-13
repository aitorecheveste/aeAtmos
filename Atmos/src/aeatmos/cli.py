from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from aeatmos import cache
from aeatmos.config import ConfigError, SimConfig
from aeatmos.device import select_device
from aeatmos.noise_atlas import write_noise_atlas
from aeatmos.preview import PreviewWriter, render_preview_frame
from aeatmos.simulation import Simulation
from aeatmos.slab_simulation import SlabSimulation

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_config(arguments: argparse.Namespace) -> SimConfig:
    config_path = Path(arguments.config)
    config = SimConfig.load(config_path).resolve_paths(config_path.parent)
    if arguments.precision:
        config.output.precision = arguments.precision
    if arguments.frames:
        config.output.frames = arguments.frames
    return config


def _simulate(arguments: argparse.Namespace) -> int:
    config_path = Path(arguments.config)
    config = _load_config(arguments)
    output_dir = Path(arguments.out) if arguments.out else cache.next_version_dir(
        cache.cache_root(arguments.cache_root) / config.name)
    device = select_device(arguments.device or config.device)
    if config.slab is not None:
        simulation = SlabSimulation(config, device, base_dir=config_path.parent)
        grid_label = "slab " + "x".join(str(size) for size in simulation.solver.shape) + " (y, z, x)"
    else:
        simulation = Simulation(config, device, base_dir=config_path.parent)
        grid_label = f"{config.domain.resolution_x}x{config.domain.resolution_z}"
    preview = None
    if arguments.preview and config.slab is None:
        preview = PreviewWriter(output_dir / "preview.mp4", config.output.fps)

    def report(frame: int, total: int, current) -> None:
        if preview is not None:
            preview.write(render_preview_frame(current.state, current.grid.cell_size))
        done = current.frames_done
        if done != 1 and done % 10 and done != total:
            print(f"[aeatmos] frame {frame} ({done}/{total})", flush=True)
        else:
            state = current.state
            speed = max(float(state.velocity_x.abs().max()), float(state.velocity_z.abs().max()),
                        float(getattr(state, "velocity_y", state.velocity_x).abs().max()))
            line = f"[aeatmos] frame {frame} ({done}/{total}) substeps {current.substeps_done} max speed {speed:.2f} m/s"
            health = getattr(getattr(current, "solver", None), "health", None)
            if health is not None:
                line += f" pcg residual {health.last_pressure_residual:.1e}"
                if health.clamped_faces or health.non_finite_faces or health.pressure_restarts:
                    line += (f" | safety net: clamped {health.clamped_faces} non-finite {health.non_finite_faces}"
                             f" pcg restarts {health.pressure_restarts} failures {health.pressure_failures}")
            print(line, flush=True)

    print(f"[aeatmos] {config.name}: grid {grid_label}, "
          f"{config.output.frames} frames, device {device}, output {output_dir}", flush=True)
    try:
        simulation.run(output_dir, on_frame=report)
    finally:
        if preview is not None:
            preview.close()
    print(f"[aeatmos] done: {output_dir}", flush=True)
    return 0


def _command_parts(command: str) -> list[str]:
    return json.loads(command) if command.lstrip().startswith("[") else shlex.split(command)


def _prepare(arguments: argparse.Namespace) -> int:
    """Reserve the next version folder with its sim.json and a simulate.sh (simulate.bat on Windows) that runs it anywhere (farm)."""
    config = _load_config(arguments)
    output_dir = cache.next_version_dir(cache.cache_root(arguments.cache_root) / config.name)
    config.save(output_dir / "sim.json")
    script = cache.write_farm_script(output_dir, _command_parts(arguments.command), PROJECT_ROOT)
    print(f"[aeatmos] prepared {output_dir}; run: {script}", flush=True)
    return 0


def _versions(arguments: argparse.Namespace) -> int:
    infos = cache.list_versions(cache.cache_root(arguments.cache_root) / arguments.name)
    if arguments.json:
        print(cache.as_json(infos))
    elif not infos:
        print(f"[aeatmos] no versions of {arguments.name}")
    else:
        for info in infos:
            print(info.label())
    return 0


def _hdri(arguments: argparse.Namespace) -> int:
    import json

    from aeatmos.hdri import lighting_from_file
    lighting = lighting_from_file(arguments.path, arguments.yaw)
    if arguments.json:
        print(json.dumps(lighting))
    else:
        for key, value in lighting.items():
            print(f"{key}: {value}")
    return 0


def _vdb(arguments: argparse.Namespace) -> int:
    from aeatmos.vdb import convert_cache
    frames = None
    if arguments.frames:
        first, _, last = arguments.frames.partition("-")
        frames = list(range(int(first), int(last or first) + 1))
    written = convert_cache(arguments.cache, frames)
    print(f"[aeatmos] wrote {len(written)} VDB frame(s) in {arguments.cache}", flush=True)
    return 0 if written else 1


def _noise_atlas(arguments: argparse.Namespace) -> int:
    path = write_noise_atlas(Path(arguments.out), arguments.size, arguments.seed)
    print(f"[aeatmos] noise atlas written: {path}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aeatmos", description="2.5D dry-ice fog simulator")
    commands = parser.add_subparsers(dest="command", required=True)
    simulate = commands.add_parser("simulate", help="run a simulation and write the EXR cache")
    simulate.add_argument("--config", required=True, help="scene JSON")
    simulate.add_argument("--out", help="output folder (default: <cache root>/<name>/v###, the next free version)")
    simulate.add_argument("--cache-root", help=f"cache root (default: ${cache.CACHE_ROOT_VARIABLE} or <project>/cache)")
    simulate.add_argument("--frames", type=int, help="override output.frames")
    simulate.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"])
    simulate.add_argument("--precision", choices=["half", "float"], help="EXR precision (default from config)")
    simulate.add_argument("--preview", action="store_true", help="also write preview.mp4")
    simulate.set_defaults(handler=_simulate)
    prepare = commands.add_parser("prepare", help="reserve the next cache version with sim.json and simulate.sh (farm)")
    prepare.add_argument("--config", required=True, help="scene JSON")
    prepare.add_argument("--cache-root")
    prepare.add_argument("--frames", type=int)
    prepare.add_argument("--precision", choices=["half", "float"])
    prepare.add_argument("--command", default="uv run aeatmos", help="how the farm machine calls aeatmos")
    prepare.set_defaults(handler=_prepare)
    versions = commands.add_parser("versions", help="list the cache versions of a scene")
    versions.add_argument("name", help="scene name (folder under the cache root)")
    versions.add_argument("--cache-root")
    versions.add_argument("--json", action="store_true")
    versions.set_defaults(handler=_versions)
    vdb = commands.add_parser("vdb", help="write OpenVDB frames (density, temperature) next to an existing slab cache")
    vdb.add_argument("cache", help="cache version folder (with sim.json)")
    vdb.add_argument("--frames", help="frame or first-last (default: all)")
    vdb.set_defaults(handler=_vdb)
    hdri = commands.add_parser("hdri", help="sun, sky and ground lighting for the render from a lat-long HDRI")
    hdri.add_argument("path", help=".exr or .hdr lat-long")
    hdri.add_argument("--yaw", type=float, default=0.0, help="rotate the HDRI about Y (degrees)")
    hdri.add_argument("--json", action="store_true")
    hdri.set_defaults(handler=_hdri)
    atlas = commands.add_parser("noise-atlas", help="write the tileable 3D noise atlas used by the render kernel")
    atlas.add_argument("--out", default=str(PROJECT_ROOT / "nuke" / "resources" / "aeatmos_noise_atlas.exr"))
    atlas.add_argument("--size", type=int, default=128)
    atlas.add_argument("--seed", type=int, default=7)
    atlas.set_defaults(handler=_noise_atlas)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        return arguments.handler(arguments)
    except (ConfigError, FileNotFoundError, NotImplementedError, RuntimeError) as error:
        print(f"[aeatmos] error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

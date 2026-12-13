"""Install aeAtmos into a new or existing aeTools folder."""

import argparse
import json
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path


BEGIN = "# BEGIN aeAtmos"
END = "# END aeAtmos"
BLOCK = re.compile(rf"(?ms)^{BEGIN}\n.*?^{END}$")
WALK = "for root, dirs, files in os.walk(dirname):\n    nuke.pluginAddPath(root)"
PRUNED_WALK = "for root, dirs, files in os.walk(dirname):\n    if 'Atmos' in dirs:\n        dirs.remove('Atmos')\n    nuke.pluginAddPath(root)"


def startup_content(path, code, prune=False):
    original = path.read_bytes() if path.is_file() else b""
    encoding = "utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8"
    newline = "\r\n" if b"\r\n" in original else "\n"
    text = original.decode(encoding).replace("\r\n", "\n")
    if prune:
        text = text.replace(WALK, PRUNED_WALK)
    block = f"{BEGIN}\n{code}\n{END}"
    if BLOCK.search(text):
        text = BLOCK.sub(lambda _: block, text, count=1)
    else:
        text = f"{text.rstrip()}\n\n{block}\n" if text else f"{block}\n"
    compile(text, str(path), "exec")
    return text.replace("\n", newline).encode(encoding)


def write_atomic(path, content):
    if path.is_file() and path.read_bytes() == content:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        file.write(content)
    staged = Path(file.name)
    try:
        if path.is_file():
            staged.chmod(stat.S_IMODE(path.stat().st_mode))
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def install(nuke_dir, suite, atmos, download_dir, python, source=None):
    source = Path(source) if source else Path(__file__).resolve().parent.parent / "Atmos"
    if not (source / "nuke" / "resources" / "aeatmos_noise_atlas.exr").is_file():
        raise RuntimeError("The aeAtmos installer is missing its noise atlas. Extract the complete ZIP.")
    plugin = atmos / "nuke"
    paths = {
        nuke_dir / "init.py": startup_content(nuke_dir / "init.py", f"""import os
import nuke

_atmos_suite = os.path.join(os.path.dirname(os.path.abspath(__file__)), {suite.name!r})
if os.path.isdir(_atmos_suite) and _atmos_suite not in nuke.pluginPath():
    nuke.pluginAddPath(_atmos_suite)"""),
        suite / "init.py": startup_content(suite / "init.py", f"""import os
import nuke

_atmos_plugin = os.path.join(os.path.dirname(os.path.abspath(__file__)), {plugin.relative_to(suite).as_posix()!r})
if os.path.isfile(os.path.join(_atmos_plugin, "aeatmos_nuke.py")):
    nuke.pluginAddPath(_atmos_plugin)""", prune=True),
        suite / "menu.py": startup_content(suite / "menu.py", f"""import os
import nuke

_atmos_plugin = os.path.join(os.path.dirname(os.path.abspath(__file__)), {plugin.relative_to(suite).as_posix()!r})
if os.path.isfile(os.path.join(_atmos_plugin, "aeatmos_nuke.py")):
    _atmos_menu = nuke.menu("Nodes")
    if _atmos_menu.findItem("Aitor Echeveste/aeAtmos") is None:
        _atmos_menu.addCommand("Aitor Echeveste/aeAtmos", "import aeatmos_nuke; aeatmos_nuke.create_aeatmos()")"""),
    }
    shutil.copytree(source, atmos, dirs_exist_ok=True)
    settings = {"python": str(python), "downloads": str(download_dir)}
    write_atomic(atmos / "installation.json", (json.dumps(settings, indent=2) + "\n").encode("utf-8"))
    for path, content in reversed(list(paths.items())):
        write_atomic(path, content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nuke_dir", type=Path)
    parser.add_argument("suite", type=Path)
    parser.add_argument("atmos", type=Path)
    parser.add_argument("download_dir", type=Path)
    parser.add_argument("python", type=Path)
    parser.add_argument("--source", type=Path)
    install(**vars(parser.parse_args()))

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
BLOCK = re.compile(rf"(?s){BEGIN}\r?\n.*?{END}")
# The block as appended by install: a separating line break, the block, a final line break. Removing exactly this
# restores the original bytes. 1.0 installs added an extra blank line after stripping the file's tail; that shape
# is matched too.
APPENDED_BLOCK = re.compile(rf"(?s)(?:\r?\n)?{BEGIN}\r?\n.*?{END}(?:\r?\n)?")
WALK = "for root, dirs, files in os.walk(dirname):\n    nuke.pluginAddPath(root)"
PRUNED_WALK = "for root, dirs, files in os.walk(dirname):\n    if 'Atmos' in dirs:\n        dirs.remove('Atmos')\n    nuke.pluginAddPath(root)"


def _read_text(path):
    """Text of `path` exactly as stored (no line-ending normalisation), its encoding and its main line ending."""
    original = path.read_bytes() if path.is_file() else b""
    encoding = "utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8"
    text = original.decode(encoding)
    return text, encoding, "\r\n" if "\r\n" in text else "\n"


def _swap_walk(text, old, new):
    for newline in ("\r\n", "\n"):
        text = text.replace(old.replace("\n", newline), new.replace("\n", newline))
    return text


def startup_content(path, code, prune=False):
    """Add (or update) the aeAtmos block without touching the rest of the file: line endings, trailing blank lines
    and encoding stay as they were, so remove_block_content() can restore the original bytes."""
    text, encoding, newline = _read_text(path)
    if prune:
        text = _swap_walk(text, WALK, PRUNED_WALK)
    block = f"{BEGIN}\n{code}\n{END}".replace("\n", newline)
    if BLOCK.search(text):
        text = BLOCK.sub(lambda _: block, text, count=1)
    elif text:
        text = text + ("" if text.endswith("\n") else newline) + newline + block + newline
    else:
        text = block + newline
    compile(text.replace("\r\n", "\n"), str(path), "exec")
    return text.encode(encoding)


def remove_block_content(path, unprune=False):
    """`path`'s bytes without the aeAtmos block (and, for the suite init.py, without the Atmos pruning), or None
    when nothing changes. Everything else is kept byte for byte."""
    if not path.is_file():
        return None
    text, encoding, _ = _read_text(path)
    cleaned = APPENDED_BLOCK.sub("", text, count=1)
    if unprune:
        cleaned = _swap_walk(cleaned, PRUNED_WALK, WALK)
    if cleaned == text:
        return None
    if not cleaned.strip():
        return b""
    compile(cleaned.replace("\r\n", "\n"), str(path), "exec")
    return cleaned.encode(encoding)


def uninstall(nuke_dir, suite, atmos, log=print):
    """Undo install(): remove the aeAtmos blocks and the plug-in folder. Returns the removed runtime settings."""
    settings = {}
    installation = atmos / "installation.json"
    if installation.is_file():
        settings = json.loads(installation.read_text(encoding="utf-8"))
    for path, unprune in ((nuke_dir / "init.py", False), (suite / "init.py", True), (suite / "menu.py", False)):
        content = remove_block_content(path, unprune)
        if content is None:
            continue
        if content:
            write_atomic(path, content)
            log(f"Removed the aeAtmos block from {path}")
        else:
            path.unlink()
            log(f"Removed {path} (it only held aeAtmos)")
    if atmos.is_dir():
        shutil.rmtree(atmos)
        log(f"Removed {atmos}")
    return settings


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

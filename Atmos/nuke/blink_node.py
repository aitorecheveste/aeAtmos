"""Create BlinkScript nodes from .blink files in any Nuke session, including terminal mode (-t).

In terminal mode the `recompile` button does nothing, so the node is pasted as .nk text with the
`rebuild ""` / `rebuild_finalise ""` markers around the parameter knobs; that makes Nuke compile the
kernel on load and create its `<KernelName>_<param>` knobs.
"""
import os
import re
import tempfile

import nuke


def _tcl_quote(text):
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    for character in "[]{}$":
        escaped = escaped.replace(character, "\\" + character)
    return '"' + escaped.replace("\n", "\\n") + '"'


def _tcl_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return "{" + " ".join(_tcl_value(item) for item in value) + "}"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def kernel_name(source):
    match = re.search(r"kernel\s+(\w+)\s*:", source)
    if not match:
        raise ValueError("No kernel declaration found")
    return match.group(1)


GPU_REQUIRED = (
    "aeAtmos: Nuke is running in terminal mode without --gpu. The aeAtmos render kernel would be compiled for the "
    "CPU, which takes far too long (Nuke appears to hang). Start Nuke with --gpu, e.g. `Nuke -t --gpu script.py` or "
    "`Nuke -x --gpu script.nk`. Set AEATMOS_ALLOW_CPU_BLINK=1 to try the CPU anyway.")


def terminal_without_gpu():
    """True in terminal/render mode (-t, -x) when Nuke was not started with --gpu, so BlinkScript compiles for CPU.
    The CPU compile of the render kernel was measured to stall: >30 min on Windows (Nuke 16.0), >10 min on macOS
    (Nuke 15.1, M1 Pro)."""
    if nuke.GUI or os.environ.get("AEATMOS_ALLOW_CPU_BLINK") == "1":
        return False
    return not any(arg == "--gpu" or arg.startswith("--gpu=") for arg in getattr(nuke, "rawArgs", []))


def create_blink_node(kernel_path, node_name, params=None, use_gpu=True):
    if terminal_without_gpu():
        raise RuntimeError(GPU_REQUIRED)
    with open(kernel_path) as kernel_file:
        source = kernel_file.read()
    name = kernel_name(source)
    knob_lines = "".join(
        " %s_%s %s\n" % (name, param, _tcl_value(value)) for param, value in (params or {}).items()
    )
    node_text = (
        "BlinkScript {\n inputs 0\n recompileCount 1\n ProgramGroup 1\n"
        " kernelSource %s\n rebuild \"\"\n%s rebuild_finalise \"\"\n useGPUIfAvailable %s\n name %s\n}\n"
        % (_tcl_quote(source), knob_lines, "true" if use_gpu else "false", node_name)
    )
    handle, path = tempfile.mkstemp(suffix=".nk")
    with os.fdopen(handle, "w") as node_file:
        node_file.write(node_text)
    try:
        for selected in nuke.selectedNodes():
            selected.setSelected(False)
        nuke.nodePaste(path)
    finally:
        os.remove(path)
    node = nuke.toNode(node_name)
    missing = [param for param in (params or {}) if ("%s_%s" % (name, param)) not in node.knobs()]
    if missing:
        raise RuntimeError("BlinkScript %s did not compile or lacks params %s" % (node_name, missing))
    return node


def set_param(node, param, value):
    name = kernel_name(node["kernelSource"].value())
    knob = node["%s_%s" % (name, param)]
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            knob.setValue(item, index)
    else:
        knob.setValue(value)

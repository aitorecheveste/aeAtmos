"""Read the Nuke set for aeAtmos: geometry exported as OBJ (mesh obstacles), plate mattes measured per frame
(tracked obstacles) and cameras sampled per frame. The math lives in aeatmos.scene_input (no Nuke needed)."""
import math
import os

import nuke

BOTTOM_SLICE = 0.03


def _multiply(left, right):
    return [sum(left[4 * row + k] * right[4 * k + column] for k in range(4)) for row in range(4) for column in range(4)]


def _rotation(axis, degrees):
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    if axis == "X":
        return [1, 0, 0, 0, 0, cosine, -sine, 0, 0, sine, cosine, 0, 0, 0, 0, 1]
    if axis == "Y":
        return [cosine, 0, sine, 0, 0, 1, 0, 0, -sine, 0, cosine, 0, 0, 0, 0, 1]
    return [cosine, -sine, 0, 0, sine, cosine, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


def node_world_matrix(node, frame):
    """16 floats, row-major. Axis, cameras and lights have world_matrix; geometry nodes such as Card2 do not, so it is
    composed from translate, rotate, scaling, uniform_scale and pivot in the node's xform_order and rot_order."""
    if "world_matrix" in node.knobs():
        return [node["world_matrix"].valueAt(frame, index) for index in range(16)]

    def vector(name, default):
        if name not in node.knobs():
            return list(default)
        return [node[name].valueAt(frame, index) for index in range(3)]

    translate = vector("translate", (0, 0, 0))
    rotate = vector("rotate", (0, 0, 0))
    scaling = vector("scaling", (1, 1, 1))
    uniform = node["uniform_scale"].valueAt(frame) if "uniform_scale" in node.knobs() else 1.0
    pivot = vector("pivot", (0, 0, 0))
    rot_order = node["rot_order"].value() if "rot_order" in node.knobs() else "ZXY"
    xform_order = node["xform_order"].value() if "xform_order" in node.knobs() else "SRT"
    rotation = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    for axis in rot_order:
        rotation = _multiply(_rotation(axis, rotate["XYZ".index(axis)]), rotation)
    parts = {"S": [scaling[0] * uniform, 0, 0, 0, 0, scaling[1] * uniform, 0, 0, 0, 0, scaling[2] * uniform, 0, 0, 0, 0, 1],
             "R": rotation,
             "T": [1, 0, 0, translate[0], 0, 1, 0, translate[1], 0, 0, 1, translate[2], 0, 0, 0, 1]}
    matrix = [1, 0, 0, -pivot[0], 0, 1, 0, -pivot[1], 0, 0, 1, -pivot[2], 0, 0, 0, 1]
    for step in xform_order:
        matrix = _multiply(parts[step], matrix)
    return _multiply([1, 0, 0, pivot[0], 0, 1, 0, pivot[1], 0, 0, 1, pivot[2], 0, 0, 0, 1], matrix)


def camera_samples(camera, first, last):
    """{frame: (world_matrix 16 floats, focal, haperture)} for every frame in the range."""
    samples = {}
    matrix = camera["world_matrix"]
    for frame in range(int(first), int(last) + 1):
        values = [matrix.valueAt(frame, index) for index in range(16)]
        samples[frame] = (values, camera["focal"].valueAt(frame), camera["haperture"].valueAt(frame))
    return samples


def export_geometry(geometry, pattern, first, last, animated=True):
    """WriteGeo of `geometry` (any 3D node: ReadGeo, Scene, TransformGeo...) to OBJ in world space. Animated: one
    file per frame (`pattern` with ####); static: a single file at `first`."""
    os.makedirs(os.path.dirname(pattern), exist_ok=True)
    path = pattern if animated else pattern.replace("####", "static")
    writer = nuke.nodes.WriteGeo(inputs=[geometry], file=path.replace("\\", "/"), file_type="obj")
    try:
        if animated:
            nuke.execute(writer, int(first), int(last))
        else:
            nuke.execute(writer, int(first), int(first))
    finally:
        nuke.delete(writer)
    return path


def _auto_crop(source, first, last):
    curve = nuke.nodes.CurveTool(inputs=[source])
    curve["operation"].setValue("Auto Crop")
    curve["channels"].setValue("alpha")
    curve["ROI"].setValue([0, 0, source.width(), source.height()])
    nuke.execute(curve, int(first), int(last))
    return curve


def measure_matte(matte, first, last):
    """Per frame: the matte's bbox (x0, y0, x1, y1), None when empty, and the horizontal extent (x0, x1) of its
    bottom slice (where the object meets the floor)."""
    full = _auto_crop(matte, first, last)
    data = full["autocropdata"]
    crop = nuke.nodes.Crop(inputs=[matte])
    crop["reformat"].setValue(False)
    crop["crop"].setValue(True)
    box = crop["box"]
    names = full.name()
    box.setExpression("%s.autocropdata.x" % names, 0)
    box.setExpression("%s.autocropdata.y" % names, 1)
    box.setExpression("%s.autocropdata.r" % names, 2)
    box.setExpression("%s.autocropdata.y + %f * (%s.autocropdata.t - %s.autocropdata.y)" % (names, BOTTOM_SLICE, names, names), 3)
    bottom = _auto_crop(crop, first, last)
    bboxes, contacts = {}, {}
    try:
        for frame in range(int(first), int(last) + 1):
            x0, y0, x1, y1 = (data.valueAt(frame, index) for index in range(4))
            if x1 - x0 < 1 or y1 - y0 < 1:
                bboxes[frame], contacts[frame] = None, None
                continue
            bboxes[frame] = (x0, y0, x1, y1)
            bx0, _, bx1, _ = (bottom["autocropdata"].valueAt(frame, index) for index in range(4))
            contacts[frame] = (bx0, bx1) if bx1 > bx0 else None
    finally:
        for node in (bottom, crop, full):
            nuke.delete(node)
    return bboxes, contacts

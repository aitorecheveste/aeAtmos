"""Scene inputs from Nuke, without Nuke: the fog zone (a Card on the floor) as the sim frame, scene units, the camera
and lights in that frame, and obstacles tracked from plate mattes.

Standard library only (the gizmo imports it inside Nuke). Matrices are 16 floats, row-major, column vectors, as
Nuke's `world_matrix` knob. The sim frame is in metres: origin at the zone centre on the floor, x along the card's
local x, y up (the card normal), z = x cross y.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

Matrix = list

UNITS = {"m": 1.0, "dm": 0.1, "cm": 0.01, "mm": 0.001, "in": 0.0254, "ft": 0.3048}


def _column(matrix: Matrix, index: int) -> list[float]:
    return [matrix[index], matrix[4 + index], matrix[8 + index]]


def _normalise(vector: list[float]) -> tuple[list[float], float]:
    length = math.sqrt(sum(component * component for component in vector))
    if length < 1e-12:
        raise ValueError("degenerate axis")
    return [component / length for component in vector], length


def _cross(a: list[float], b: list[float]) -> list[float]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class Zone:
    """World (scene units) to sim (metres): p_sim = units * R^T (p_world - centre)."""
    centre: list[float]
    axes: list[list[float]]
    units: float
    size_x: float
    size_z: float

    def to_sim(self, point: list[float]) -> list[float]:
        offset = [point[k] - self.centre[k] for k in range(3)]
        return [self.units * _dot(axis, offset) for axis in self.axes]

    def direction_to_sim(self, direction: list[float]) -> list[float]:
        return [_dot(axis, direction) for axis in self.axes]

    def to_world(self, point: list[float]) -> list[float]:
        return [self.centre[k] + sum(self.axes[a][k] * point[a] for a in range(3)) / self.units for k in range(3)]

    def world_to_sim_matrix(self) -> Matrix:
        """Includes the unit scale: maps scene points straight to sim metres (for mesh obstacles)."""
        rows = []
        for axis in self.axes:
            rows += [self.units * component for component in axis] + [-self.units * _dot(axis, self.centre)]
        return rows + [0.0, 0.0, 0.0, 1.0]

    def sim_to_world_matrix(self) -> Matrix:
        """Inverse of world_to_sim_matrix: sim metres to scene units (for exports such as VDB)."""
        rows = []
        for k in range(3):
            rows += [self.axes[a][k] / self.units for a in range(3)] + [self.centre[k]]
        return rows + [0.0, 0.0, 0.0, 1.0]

    def camera_to_sim(self, camera_matrix: Matrix) -> Matrix:
        """Rigid camera matrix in the sim frame (rotation re-expressed, position scaled to metres)."""
        position = self.to_sim(_column(camera_matrix, 3))
        columns = [self.direction_to_sim(_normalise(_column(camera_matrix, k))[0]) for k in range(3)]
        return [columns[0][0], columns[1][0], columns[2][0], position[0],
                columns[0][1], columns[1][1], columns[2][1], position[1],
                columns[0][2], columns[1][2], columns[2][2], position[2],
                0.0, 0.0, 0.0, 1.0]

    def domain(self) -> dict:
        return {"origin_x": -0.5 * self.size_x, "origin_z": -0.5 * self.size_z, "size_x": self.size_x, "size_z": self.size_z}


def zone_from_card(card_matrix: Matrix, card_aspect: float, units: float = 1.0) -> Zone:
    """A Nuke Card is a unit-wide quad in its local XY plane (height = aspect), facing local +Z. Lying on the floor
    (e.g. rotated -90 in X), its normal is up; the zone size comes from its scaled width and height."""
    local_x, width = _normalise(_column(card_matrix, 0))
    local_y, height = _normalise(_column(card_matrix, 1))
    normal = _normalise(_cross(local_x, local_y))[0]
    if normal[1] < 0.0:
        normal = [-component for component in normal]
    axis_x = _normalise([local_x[k] - _dot(local_x, normal) * normal[k] for k in range(3)])[0]
    axis_z = _cross(axis_x, normal)
    return Zone(centre=_column(card_matrix, 3), axes=[axis_x, normal, axis_z], units=units,
                size_x=width * units, size_z=height * card_aspect * units)


def zone_from_size(centre: list[float], size_x: float, size_z: float, units: float = 1.0, yaw_degrees: float = 0.0) -> Zone:
    """Axis-aligned zone (rotated by `yaw` about world Y) when there is no Card: sizes in scene units."""
    yaw = math.radians(yaw_degrees)
    axis_x = [math.cos(yaw), 0.0, -math.sin(yaw)]
    axis_z = _cross(axis_x, [0.0, 1.0, 0.0])
    return Zone(centre=list(centre), axes=[axis_x, [0.0, 1.0, 0.0], axis_z], units=units,
                size_x=size_x * units, size_z=size_z * units)


def pixel_ray(camera_matrix: Matrix, focal: float, haperture: float, width: int, height: int,
              x: float, y: float) -> tuple[list[float], list[float]]:
    """World ray through pixel (x, y) (Nuke: origin at the bottom-left), square pixels, horizontal film fit."""
    u = (x / width - 0.5) * haperture / focal
    v = (y / height - 0.5) * haperture * (height / width) / focal
    direction = [camera_matrix[4 * row] * u + camera_matrix[4 * row + 1] * v - camera_matrix[4 * row + 2]
                 for row in range(3)]
    return _column(camera_matrix, 3), _normalise(direction)[0]


def project(camera_matrix: Matrix, focal: float, haperture: float, width: int, height: int,
            point: list[float]) -> tuple[float, float]:
    """Pixel position of a world point (inverse of `pixel_ray`)."""
    offset = [point[k] - camera_matrix[4 * k + 3] for k in range(3)]
    local = [sum(camera_matrix[4 * row + column] * offset[row] for row in range(3)) for column in range(3)]
    u, v = local[0] / -local[2], local[1] / -local[2]
    return (u * focal / haperture + 0.5) * width, (v * focal / (haperture * height / width) + 0.5) * height


def ground_hit(zone: Zone, origin: list[float], direction: list[float]) -> list[float] | None:
    """Where a world ray meets the zone floor, in sim metres."""
    start, heading = zone.to_sim(origin), zone.direction_to_sim(direction)
    if abs(heading[1]) < 1e-9:
        return None
    distance = -start[1] / heading[1]
    if distance <= 0.0:
        return None
    return [start[k] + distance * heading[k] for k in range(3)]


def track_matte(bboxes: dict, cameras: dict, width: int, height: int, zone: Zone, obstacle_height: float = 1.7,
                smoothing: int = 3, min_width: float = 0.1, contacts: dict | None = None) -> dict | None:
    """Obstacle that follows a plate matte. `bboxes[frame] = (x0, y0, x1, y1)` in pixels (None when the matte is
    empty), `cameras[frame] = (world_matrix, focal, haperture)`, and optionally `contacts[frame] = (x0, x1)`, the
    horizontal extent of the matte's bottom slice (more exact than the whole bbox when the object is off-centre or
    leans). The bottom edge of the matte is where the object
    meets the floor: its centre, pushed back by the obstacle radius along the view, gives the position, and its
    two ends the width. Returns a capsule obstacle
    in sim metres, keyframed per frame (positions smoothed over `smoothing` frames), or None if nothing hit."""
    samples = []
    for frame in sorted(bboxes):
        box = bboxes[frame]
        if box is None or box[2] <= box[0] or frame not in cameras:
            continue
        matrix, focal, haperture = cameras[frame]
        x0, y0, x1, _ = box
        if contacts and contacts.get(frame):
            x0, x1 = contacts[frame]
        hits = [ground_hit(zone, *pixel_ray(matrix, focal, haperture, width, height, x, y0)) for x in (x0, 0.5 * (x0 + x1), x1)]
        if any(hit is None for hit in hits):
            continue
        footprint = math.dist([hits[0][0], hits[0][2]], [hits[2][0], hits[2][2]])
        camera_position = zone.to_sim(_column(matrix, 3))
        away = [hits[1][0] - camera_position[0], hits[1][2] - camera_position[2]]
        length = math.hypot(*away) or 1.0
        samples.append((frame, hits[1][0], hits[1][2], footprint, away[0] / length, away[1] / length))
    if not samples:
        return None
    widths = sorted(sample[3] for sample in samples)
    diameter = max(widths[len(widths) // 2], min_width)
    half = max(smoothing, 1) // 2
    keyframes = []
    for index, sample in enumerate(samples):
        window = samples[max(0, index - half):index + half + 1]
        x = sum(entry[1] + 0.5 * diameter * entry[4] for entry in window) / len(window)
        z = sum(entry[2] + 0.5 * diameter * entry[5] for entry in window) / len(window)
        keyframes.append({"frame": float(sample[0]), "position": [round(x, 5), round(z, 5)], "elevation": 0.0})
    return {"kind": "capsule", "size": [round(diameter, 4), round(diameter, 4)],
            "height": max(obstacle_height, diameter), "keyframes": keyframes}

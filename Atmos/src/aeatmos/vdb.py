"""OpenVDB (.vdb) export of the slab: density, temperature and velocity grids for Houdini, Blender, Karma or Arnold.

Pure numpy writer of the OpenVDB file format, version 224 (OpenVDB 3 and later read it): float and vec3s grids,
tree 5-4-3, a uniform-scale transform with voxel centres on the sim's voxel centres. Values use OpenVDB's active-mask
compression only (inactive voxels are the background, so nodes store just their active values; no Blosc or zlib).
Only 8^3 leaves with active voxels are written.

Layout (all little-endian), per the OpenVDB io code (checked with OpenVDB 14's vdb_print):
  header: magic, file version, library version, has-grid-offsets flag, 36-character UUID; file metadata; grid count
  per grid: name, type, instance parent, three stream offsets; then compression flags, grid metadata (with "name"
  and "class"), transform (map type and its six vectors: translation, scale, voxel size, 1/scale, 1/scale^2,
  1/(2 scale)),
  topology (root -> internal 5 -> internal 4 -> leaf value masks; internal nodes have no active values, so each
  writes only its masks and a metadata byte) and buffers (per leaf: value mask, metadata byte, its active values).
Sim (y, z, x) arrays map to VDB index (i, j, k) = (x, y, z); world = translation + voxel * (i, j, k).
"""
from __future__ import annotations

import io
import struct
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = 0x56444220
FILE_VERSION = 224
LIBRARY_VERSION = (10, 0)
ALL_VALUES = 6
INACTIVE_ARE_BACKGROUND = 0
COMPRESS_ACTIVE_MASK = 0x2
LEAF, INTERNAL4, INTERNAL5 = 3, 4, 5
LEAF_SPAN, INTERNAL4_SPAN, INTERNAL5_SPAN = 8, 128, 4096
ACTIVE_THRESHOLD = 1e-4


@dataclass
class Grid:
    name: str
    values: np.ndarray
    active: np.ndarray
    grid_class: str = "fog volume"

    @property
    def is_vector(self) -> bool:
        return self.values.ndim == 4


def _string(text: str) -> bytes:
    data = text.encode()
    return struct.pack("<I", len(data)) + data


def _metadata(entries: list[tuple[str, str, bytes]]) -> bytes:
    out = struct.pack("<I", len(entries))
    for name, type_name, payload in entries:
        out += _string(name) + _string(type_name) + struct.pack("<I", len(payload)) + payload
    return out


def _mask(bits: np.ndarray) -> bytes:
    return np.packbits(bits.reshape(-1).astype(np.uint8), bitorder="little").tobytes()


class _Tree:
    """Leaves (8^3 blocks with active voxels) grouped under internal 4 (128^3) and internal 5 (4096^3) nodes."""

    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        active = grid.active
        size = [-(-dimension // LEAF_SPAN) * LEAF_SPAN for dimension in active.shape]
        padded = np.zeros(size, dtype=bool)
        padded[:active.shape[0], :active.shape[1], :active.shape[2]] = active
        blocks = padded.reshape(size[0] // 8, 8, size[1] // 8, 8, size[2] // 8, 8).any(axis=(1, 3, 5))
        self.leaves = [tuple(int(value) * LEAF_SPAN for value in index) for index in np.argwhere(blocks)]
        self.internal5: dict[tuple, dict[tuple, list[tuple]]] = {}
        for origin in self.leaves:
            top = tuple(value // INTERNAL5_SPAN * INTERNAL5_SPAN for value in origin)
            middle = tuple(value // INTERNAL4_SPAN * INTERNAL4_SPAN for value in origin)
            self.internal5.setdefault(top, {}).setdefault(middle, []).append(origin)

    @staticmethod
    def _offset(origin: tuple, parent: tuple, child_span: int, log2: int) -> int:
        local = [(origin[axis] - parent[axis]) // child_span for axis in range(3)]
        return (local[0] << (2 * log2)) + (local[1] << log2) + local[2]

    def _block(self, origin: tuple) -> tuple[np.ndarray, np.ndarray]:
        values, active = self.grid.values, self.grid.active
        window = tuple(slice(origin[axis], origin[axis] + LEAF_SPAN) for axis in range(3))
        shape = (8, 8, 8, 3) if self.grid.is_vector else (8, 8, 8)
        block = np.zeros(shape, dtype=np.float32)
        mask = np.zeros((8, 8, 8), dtype=bool)
        part = values[window]
        block[:part.shape[0], :part.shape[1], :part.shape[2]] = part
        mask[:part.shape[0], :part.shape[1], :part.shape[2]] = active[window]
        block[~mask] = 0.0
        return block, mask

    def ordered(self):
        """Internal 5 nodes in root order (by origin), their internal 4 children and leaves in offset order."""
        for top in sorted(self.internal5):
            middles = sorted(self.internal5[top], key=lambda middle: self._offset(middle, top, INTERNAL4_SPAN, 5))
            yield top, [(middle, sorted(self.internal5[top][middle], key=lambda leaf: self._offset(leaf, middle, LEAF_SPAN, 4)))
                        for middle in middles]

    def topology(self) -> bytes:
        components = 3 if self.grid.is_vector else 1
        out = io.BytesIO()
        out.write(struct.pack("<" + "f" * components, *([0.0] * components)))
        out.write(struct.pack("<II", 0, len(self.internal5)))
        for top, middles in self.ordered():
            out.write(struct.pack("<iii", *top))
            child_mask = np.zeros(32 ** 3, dtype=bool)
            for middle, _ in middles:
                child_mask[self._offset(middle, top, INTERNAL4_SPAN, 5)] = True
            out.write(_mask(child_mask) + _mask(np.zeros(32 ** 3, dtype=bool)))
            out.write(struct.pack("<b", INACTIVE_ARE_BACKGROUND))
            for middle, leaves in middles:
                leaf_mask = np.zeros(16 ** 3, dtype=bool)
                for leaf in leaves:
                    leaf_mask[self._offset(leaf, middle, LEAF_SPAN, 4)] = True
                out.write(_mask(leaf_mask) + _mask(np.zeros(16 ** 3, dtype=bool)))
                out.write(struct.pack("<b", INACTIVE_ARE_BACKGROUND))
                for leaf in leaves:
                    out.write(_mask(self._block(leaf)[1]))
        return out.getvalue()

    def buffers(self) -> bytes:
        out = io.BytesIO()
        for _, middles in self.ordered():
            for _, leaves in middles:
                for leaf in leaves:
                    block, mask = self._block(leaf)
                    active_values = block.reshape(512, -1)[mask.reshape(512)]
                    out.write(_mask(mask) + struct.pack("<b", INACTIVE_ARE_BACKGROUND) + active_values.astype("<f4").tobytes())
        return out.getvalue()


def _is_identity(matrix) -> bool:
    return matrix is None or np.allclose(np.asarray(matrix, dtype=np.float64).reshape(4, 4), np.eye(4))


def _transform(voxel: float, centre: tuple[float, float, float], sim_to_world) -> bytes:
    """Index-to-world map: a UniformScaleTranslateMap in the sim frame, or an AffineMap that also carries the sim to
    scene transform (rotation, offset, units). OpenVDB stores matrices for row vectors (world = index * M), so the
    column-vector matrix is written transposed."""
    if _is_identity(sim_to_world):
        scale = [voxel] * 3
        return _string("UniformScaleTranslateMap") + struct.pack(
            "<18d", *centre, *scale, *scale, *[1.0 / voxel] * 3, *[1.0 / voxel ** 2] * 3, *[0.5 / voxel] * 3)
    index_to_sim = np.array([[voxel, 0, 0, centre[0]], [0, voxel, 0, centre[1]], [0, 0, voxel, centre[2]], [0, 0, 0, 1]])
    index_to_world = np.asarray(sim_to_world, dtype=np.float64).reshape(4, 4) @ index_to_sim
    return _string("AffineMap") + struct.pack("<16d", *index_to_world.T.reshape(-1))


def _grid_block(grid: Grid, voxel: float, translation: tuple[float, float, float],
                sim_to_world=None) -> tuple[bytes, bytes, bytes]:
    tree = _Tree(grid)
    active_count = int(grid.active.sum())
    if tree.leaves:
        indices = np.argwhere(grid.active)
        low, high = indices.min(axis=0), indices.max(axis=0)
    else:
        low = high = np.zeros(3, dtype=int)
    head = struct.pack("<I", COMPRESS_ACTIVE_MASK)
    head += _metadata([
        ("class", "string", grid.grid_class.encode()),
        ("name", "string", grid.name.encode()),
        ("file_bbox_min", "vec3i", struct.pack("<iii", *[int(value) for value in low])),
        ("file_bbox_max", "vec3i", struct.pack("<iii", *[int(value) for value in high])),
        ("file_voxel_count", "int64", struct.pack("<q", active_count)),
    ])
    head += _transform(voxel, translation, sim_to_world)
    head += struct.pack("<i", 1) + tree.topology()
    return head, tree.buffers(), b""


def write_vdb(path: str | Path, grids: list[Grid], voxel: float, origin: tuple[float, float, float]) -> Path:
    """`grids` values are (X, Y, Z) or (X, Y, Z, 3) arrays in VDB index order; `origin` is the world position of the
    corner of voxel (0, 0, 0) (its centre is half a voxel further in)."""
    return write_vdb_grids(path, [(grid, voxel) for grid in grids], origin)


def write_vdb_grids(path: str | Path, grids: list[tuple[Grid, float]], origin: tuple[float, float, float],
                    sim_to_world=None) -> Path:
    """Like `write_vdb`, each grid with its own voxel size (e.g. upres density and coarse velocity). `sim_to_world`
    (16 floats, row-major, column vectors) places the grids in the scene; vector values must already be in it."""
    out = io.BytesIO()
    out.write(struct.pack("<qIII", MAGIC, FILE_VERSION, *LIBRARY_VERSION))
    out.write(b"\x01" + str(uuid.uuid4()).encode())
    out.write(_metadata([("creator", "string", b"aeAtmos")]))
    out.write(struct.pack("<i", len(grids)))
    for grid, voxel in grids:
        centre = tuple(value + 0.5 * voxel for value in origin)
        type_name = "Tree_vec3s_5_4_3" if grid.is_vector else "Tree_float_5_4_3"
        out.write(_string(grid.name) + _string(type_name) + _string(""))
        offsets_at = out.tell()
        out.write(bytes(24))
        grid_position = out.tell()
        head, buffers, _ = _grid_block(grid, voxel, centre, sim_to_world)
        out.write(head)
        block_position = out.tell()
        out.write(buffers)
        end_position = out.tell()
        out.seek(offsets_at)
        out.write(struct.pack("<qqq", grid_position, block_position, end_position))
        out.seek(end_position)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(out.getvalue())
    return destination


def slab_grids(density: np.ndarray, temperature: np.ndarray | None = None,
               velocity: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
               threshold: float = ACTIVE_THRESHOLD) -> list[Grid]:
    """Grids from sim (Y, Z, X) arrays (velocity components at voxel centres), active where there is fog."""
    to_vdb = (2, 0, 1)
    values = np.ascontiguousarray(np.transpose(density, to_vdb)).astype(np.float32)
    active = values > threshold
    grids = [Grid("density", values, active)]
    if temperature is not None:
        grids.append(Grid("temperature", np.ascontiguousarray(np.transpose(temperature, to_vdb)).astype(np.float32), active))
    if velocity is not None:
        stacked = np.stack([np.transpose(component, to_vdb) for component in velocity], axis=-1).astype(np.float32)
        grids.append(Grid("vel", np.ascontiguousarray(stacked), active, grid_class="unknown"))
    return grids


def read_vdb(path: str | Path) -> dict[str, dict]:
    """Minimal reader for files written by `write_vdb` (uncompressed float/vec3s 5-4-3 trees): {name: {"values":
    dense (X, Y, Z[, 3]) array covering the active bbox from index 0, "voxel", "origin", "metadata"}}."""
    data = Path(path).read_bytes()
    position = 0

    def take(fmt: str):
        nonlocal position
        values = struct.unpack_from("<" + fmt, data, position)
        position += struct.calcsize("<" + fmt)
        return values

    def string() -> str:
        nonlocal position
        (length,) = take("I")
        text = data[position:position + length].decode()
        position += length
        return text

    def metadata() -> dict:
        nonlocal position
        (count,) = take("I")
        entries = {}
        for _ in range(count):
            name, type_name = string(), string()
            (size,) = take("I")
            entries[name] = (type_name, data[position:position + size])
            position += size
        return entries

    def skip_values(value_mask: np.ndarray) -> None:
        nonlocal position
        flag = data[position]
        position += 1
        if flag not in (ALL_VALUES, INACTIVE_ARE_BACKGROUND):
            raise ValueError("this reader only handles uncompressed or background-inactive nodes")
        count = int(value_mask.sum()) if (masked and flag != ALL_VALUES) else value_mask.size
        position += 4 * components * count

    def mask(bits: int) -> np.ndarray:
        nonlocal position
        raw = np.frombuffer(data, dtype=np.uint8, count=bits // 8, offset=position)
        position += bits // 8
        return np.unpackbits(raw, bitorder="little").astype(bool)

    magic, version, _, _ = take("qIII")
    if magic != MAGIC or version < 222:
        raise ValueError("not a supported VDB file")
    position += 1 + 36
    metadata()
    (grid_count,) = take("i")
    grids = {}
    for _ in range(grid_count):
        name, type_name, _ = string(), string(), string()
        grid_position, block_position, end_position = take("qqq")
        components = 3 if "vec3s" in type_name else 1
        position = grid_position
        (compression,) = take("I")
        masked = bool(compression & COMPRESS_ACTIVE_MASK)
        grid_metadata = metadata()
        map_type = string()
        if map_type == "UniformScaleTranslateMap":
            *translation, voxel, _, _ = take("6d")
            take("12d")
            index_to_world = np.array([[voxel, 0, 0, translation[0]], [0, voxel, 0, translation[1]],
                                       [0, 0, voxel, translation[2]], [0, 0, 0, 1]])
        elif map_type == "AffineMap":
            index_to_world = np.asarray(take("16d")).reshape(4, 4).T
            voxel = float(np.linalg.norm(index_to_world[:3, 0]))
            translation = list(index_to_world[:3, 3])
        else:
            raise ValueError(f"unsupported transform {map_type}")
        take("i")
        take("f" * components)
        tiles, children = take("II")
        leaves = []
        for _ in range(children):
            top = take("iii")
            child_mask = mask(32 ** 3)
            value_mask = mask(32 ** 3)
            skip_values(value_mask)
            for offset in np.flatnonzero(child_mask):
                middle = (top[0] + (offset >> 10) * 128, top[1] + ((offset >> 5) & 31) * 128, top[2] + (offset & 31) * 128)
                leaf_mask = mask(16 ** 3)
                value_mask = mask(16 ** 3)
                skip_values(value_mask)
                for leaf_offset in np.flatnonzero(leaf_mask):
                    leaves.append((middle[0] + (leaf_offset >> 8) * 8, middle[1] + ((leaf_offset >> 4) & 15) * 8,
                                   middle[2] + (leaf_offset & 15) * 8))
                    mask(512)
        if position != block_position:
            raise ValueError(f"{name}: topology ends at {position}, buffers start at {block_position}")
        extent = np.max(np.asarray(leaves), axis=0) + 8 if leaves else np.zeros(3, dtype=int)
        dense = np.zeros(tuple(extent) + ((3,) if components == 3 else ()), dtype=np.float32)
        for leaf in leaves:
            leaf_values = mask(512)
            flag = data[position]
            position += 1
            if flag not in (ALL_VALUES, INACTIVE_ARE_BACKGROUND):
                raise ValueError("this reader only handles uncompressed or background-inactive nodes")
            count = int(leaf_values.sum()) if (masked and flag != ALL_VALUES) else 512
            stored = np.frombuffer(data, dtype="<f4", count=count * components, offset=position).reshape(count, components)
            position += 4 * count * components
            block = np.zeros((512, components), dtype=np.float32)
            if count == 512:
                block[:] = stored
            else:
                block[leaf_values] = stored
            dense[leaf[0]:leaf[0] + 8, leaf[1]:leaf[1] + 8, leaf[2]:leaf[2] + 8] = block.reshape((8, 8, 8, 3) if components == 3 else (8, 8, 8))
        if position != end_position:
            raise ValueError(f"{name}: buffers end at {position}, grid ends at {end_position}")
        grids[name] = {"values": dense, "voxel": voxel, "origin": tuple(translation), "metadata": grid_metadata,
                       "type": type_name, "index_to_world": index_to_world}
    return grids


def unatlas(atlas: np.ndarray, size_y: int, size_z: int, size_x: int, columns: int = 8) -> np.ndarray:
    """Inverse of slab_simulation.slab_atlas: (rows * Z, columns * X) -> (Y, Z, X)."""
    volume = np.zeros((size_y, size_z, size_x), dtype=np.float32)
    for slice_index in range(size_y):
        row, column = divmod(slice_index, columns)
        volume[slice_index] = atlas[row * size_z:(row + 1) * size_z, column * size_x:(column + 1) * size_x]
    return volume


def convert_cache(cache_dir: str | Path, frames: list[int] | None = None) -> list[Path]:
    """VDB frames next to an existing slab cache: density (upres resolution when the cache has it) and temperature.
    Velocity is not in the EXR cache; simulate with output.vdb for it."""
    import json

    from aeatmos.io_exr import read_cache_frame
    folder = Path(cache_dir)
    sim = json.loads((folder / "sim.json").read_text())
    slab, domain, output = sim["slab"], sim["domain"], sim.get("output", {})
    voxel = slab.get("voxel_size", 0.025)
    size_y = max(4, round(slab.get("height", 0.6) / voxel))
    size_z, size_x = max(4, round(domain["size_z"] / voxel)), max(4, round(domain["size_x"] / voxel))
    first = int(output.get("start_frame", 1))
    frames = frames or list(range(first, first + int(output.get("frames", 100))))
    origin = (domain["origin_x"], 0.0, domain["origin_z"])
    sim_to_world = output.get("vdb_transform")
    written = []
    for frame in frames:
        slab_path = folder / f"aeatmos_slab.{frame:04d}.exr"
        if not slab_path.is_file():
            continue
        layers, metadata = read_cache_frame(slab_path)
        density = unatlas(layers["slab"][0], size_y, size_z, size_x)
        temperature = unatlas(layers["slab"][2], size_y, size_z, size_x)
        grids = [(slab_grids(density, temperature)[1], voxel)]
        fine_path = folder / f"aeatmos_fine.{frame:04d}.exr"
        if fine_path.is_file():
            factor = int(slab.get("upres", 2))
            fine_layers, fine_metadata = read_cache_frame(fine_path)
            fine_y = int(fine_metadata.get("fine_size_y", 0)) or fine_layers["fine"].shape[1] // (size_z * factor) * 8
            fine = unatlas(fine_layers["fine"][0], fine_y, size_z * factor, size_x * factor)
            upper = density[fine_y // factor:]
            upsampled = upper.repeat(factor, 0).repeat(factor, 1).repeat(factor, 2)
            grids.insert(0, (slab_grids(np.concatenate([fine, upsampled]))[0], voxel / factor))
        else:
            grids.insert(0, (slab_grids(density)[0], voxel))
        written.append(write_vdb_grids(folder / f"aeatmos.{frame:04d}.vdb", grids, origin, sim_to_world))
    return written

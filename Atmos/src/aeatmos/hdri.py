"""Lighting from an HDRI (lat-long, .exr or .hdr) for the render kernel: sun, sky and ground.

The kernel lights the fog with one directional key light plus a sky/ground ambient. From the HDRI:
- sun: the brightest pixels (above SUN_PERCENTILE and SUN_CONTRAST times the sky's median); their energy-weighted
  direction, and their irradiance E = sum(L dw) as lightColour * lightIntensity;
- sky and ground: the mean radiance of each hemisphere without the sun, times 2 pi, so that the kernel's isotropic
  ambient term (colour / 4 pi) gives the in-scattering of half a sphere of that radiance.

Lat-long convention (Nuke's): the image centre looks down -Z, its right half towards +X, the top row is straight up.
`yaw` rotates the HDRI about Y (degrees) to line it up with the plate.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

MAX_WIDTH = 1024
SUN_PERCENTILE = 99.9
SUN_CONTRAST = 20.0
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])


def _read_hdr(path: Path) -> np.ndarray:
    """Radiance RGBE (.hdr/.pic), flat or new-style run-length encoded; returns (H, W, 3) float32."""
    data = path.read_bytes()
    header_end = data.index(b"\n\n") + 2
    resolution_end = data.index(b"\n", header_end)
    match = re.match(rb"-Y (\d+) \+X (\d+)", data[header_end:resolution_end])
    if not match:
        raise ValueError(f"{path}: unsupported .hdr orientation")
    height, width = int(match.group(1)), int(match.group(2))
    stream = np.frombuffer(data, dtype=np.uint8, offset=resolution_end + 1)
    pixels = np.empty((height, width, 4), dtype=np.uint8)
    position = 0
    for row in range(height):
        if 8 <= width < 32768 and stream[position] == 2 and stream[position + 1] == 2 and stream[position + 2] < 128:
            position += 4
            for channel in range(4):
                column = 0
                while column < width:
                    count = int(stream[position])
                    position += 1
                    if count > 128:
                        count -= 128
                        pixels[row, column:column + count, channel] = stream[position]
                        position += 1
                    else:
                        pixels[row, column:column + count, channel] = stream[position:position + count]
                        position += count
                    column += count
        else:
            pixels[row] = stream[position:position + 4 * width].reshape(width, 4)
            position += 4 * width
    exponent = pixels[..., 3].astype(np.int32)
    scale = np.where(exponent > 0, np.ldexp(1.0, exponent - 136), 0.0)
    return (pixels[..., :3].astype(np.float64) * scale[..., None]).astype(np.float32)


def write_hdr(path: str | Path, image: np.ndarray) -> Path:
    """Flat (uncompressed) RGBE writer, for tests and tools."""
    image = np.asarray(image, dtype=np.float64)
    height, width, _ = image.shape
    brightest = image.max(axis=2)
    mantissa, exponent = np.frexp(brightest)
    scale = np.where(brightest > 1e-32, mantissa * 256.0 / np.maximum(brightest, 1e-32), 0.0)
    rgbe = np.zeros((height, width, 4), dtype=np.uint8)
    rgbe[..., :3] = np.clip(image * scale[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(brightest > 1e-32, exponent + 128, 0).astype(np.uint8)
    output = Path(path)
    output.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + f"-Y {height} +X {width}\n".encode() + rgbe.tobytes())
    return output


def _read_exr(path: Path) -> np.ndarray:
    import OpenEXR
    with OpenEXR.File(str(path)) as exr_file:
        channels = exr_file.channels()
        if "RGB" in channels or "RGBA" in channels:
            pixels = np.asarray(channels.get("RGB", channels.get("RGBA")).pixels, dtype=np.float32)
            return pixels[..., :3]
        names = [name for name in ("R", "G", "B") if name in channels]
        if len(names) != 3:
            raise ValueError(f"{path}: no R, G, B channels")
        return np.stack([np.asarray(channels[name].pixels, dtype=np.float32) for name in names], axis=-1)


def read_latlong(path: str | Path) -> np.ndarray:
    source = Path(path)
    if source.suffix.lower() in (".hdr", ".pic"):
        return _read_hdr(source)
    return _read_exr(source)


def _downsample(image: np.ndarray) -> np.ndarray:
    factor = max(1, math.ceil(image.shape[1] / MAX_WIDTH))
    if factor == 1:
        return image.astype(np.float64)
    height, width = image.shape[0] // factor * factor, image.shape[1] // factor * factor
    blocks = image[:height, :width].astype(np.float64).reshape(height // factor, factor, width // factor, factor, 3)
    return blocks.mean(axis=(1, 3))


def directions(height: int, width: int, yaw_degrees: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Unit direction (H, W, 3) of every pixel centre and its solid angle (H, W)."""
    longitude = ((np.arange(width) + 0.5) / width - 0.5) * 2.0 * math.pi + math.radians(yaw_degrees)
    latitude = (0.5 - (np.arange(height) + 0.5) / height) * math.pi
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    vectors = np.stack([np.sin(lon) * np.cos(lat), np.sin(lat), -np.cos(lon) * np.cos(lat)], axis=-1)
    solid_angle = np.cos(lat) * (math.pi / height) * (2.0 * math.pi / width)
    return vectors, solid_angle


def analyse(image: np.ndarray, yaw_degrees: float = 0.0) -> dict:
    """Kernel lighting parameters (sky, ground, key light) from a lat-long radiance image (H, W, 3)."""
    radiance = _downsample(np.nan_to_num(np.asarray(image), nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0))
    vectors, solid_angle = directions(radiance.shape[0], radiance.shape[1], yaw_degrees)
    luminance = radiance @ LUMINANCE
    upper = vectors[..., 1] > 0.0
    sky_median = float(np.median(luminance[upper])) if bool(upper.any()) else 0.0
    threshold = max(float(np.percentile(luminance, SUN_PERCENTILE)), SUN_CONTRAST * sky_median)
    sun = luminance >= threshold
    if not bool(sun.any()) or threshold <= 0.0:
        sun = luminance >= luminance.max()

    def hemisphere(mask: np.ndarray) -> list[float]:
        weights = solid_angle * mask
        total = weights.sum()
        mean = (radiance * weights[..., None]).sum(axis=(0, 1)) / max(total, 1e-12)
        return [float(value) for value in 2.0 * math.pi * mean]

    energy = radiance[sun] * solid_angle[sun][:, None]
    irradiance = energy.sum(axis=0)
    weights = energy @ LUMINANCE
    direction = (vectors[sun] * weights[:, None]).sum(axis=0)
    direction = direction / max(np.linalg.norm(direction), 1e-12)
    peak = float(irradiance.max())
    return {
        "lightDir": [float(value) for value in direction],
        "lightColour": [float(value / peak) if peak > 0 else 1.0 for value in irradiance],
        "lightIntensity": peak,
        "skyColour": hemisphere(upper & ~sun),
        "groundColour": hemisphere(~upper & ~sun),
        "ambientIntensity": 1.0,
        "sunFraction": float((irradiance @ LUMINANCE) / max(((radiance @ LUMINANCE) * solid_angle * upper).sum(), 1e-12)),
    }


def lighting_from_file(path: str | Path, yaw_degrees: float = 0.0) -> dict:
    return analyse(read_latlong(path), yaw_degrees)

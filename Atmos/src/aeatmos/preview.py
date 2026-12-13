from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from aeatmos.swe import FogState

FOG_OPACITY_DEPTH = 0.02
RELIEF_EXAGGERATION = 40.0
WARM_FOG_COLOUR = np.array([0.72, 0.70, 0.68], dtype=np.float32)
COLD_FOG_COLOUR = np.array([0.88, 0.95, 1.00], dtype=np.float32)
LIGHT_DIRECTION = np.array([-0.5, 0.6, 0.62], dtype=np.float32)


def _hillshade(height: np.ndarray, cell_size: float) -> np.ndarray:
    gradient_z, gradient_x = np.gradient(height * RELIEF_EXAGGERATION, cell_size)
    normal = np.stack([-gradient_x, -gradient_z, np.ones_like(height)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    light = LIGHT_DIRECTION / np.linalg.norm(LIGHT_DIRECTION)
    return np.clip(0.55 + 0.45 * (normal @ light), 0.0, 1.0)


def render_preview_frame(state: FogState, cell_size: float, min_size: int = 512) -> np.ndarray:
    """Top-down RGB uint8 image, min Z at the bottom (same orientation as the cache in Nuke)."""
    depth = state.depth.detach().cpu().numpy()
    terrain = state.terrain.detach().cpu().numpy()
    coldness = state.coldness.detach().cpu().numpy()

    terrain_range = max(float(terrain.max() - terrain.min()), 1e-6)
    ground_tone = 0.18 + 0.22 * (terrain - terrain.min()) / terrain_range
    ground = (ground_tone * _hillshade(terrain, cell_size))[..., None] * np.array([1.0, 0.97, 0.92])

    fog_alpha = (1.0 - np.exp(-depth / FOG_OPACITY_DEPTH))[..., None]
    fog_colour = WARM_FOG_COLOUR + (COLD_FOG_COLOUR - WARM_FOG_COLOUR) * coldness[..., None]
    fog = fog_colour * _hillshade(terrain + depth, cell_size)[..., None]

    image = ground * (1.0 - fog_alpha) + fog * fog_alpha
    image = np.flipud(np.clip(image, 0.0, 1.0))
    scale = max(1, int(np.ceil(min_size / min(image.shape[:2]))))
    image = np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)
    height, width = image.shape[:2]
    image = image[: height - height % 2, : width - width % 2]
    return (image * 255.0 + 0.5).astype(np.uint8)


class PreviewWriter:
    def __init__(self, output_path: Path, fps: float) -> None:
        self.output_path = output_path
        self.fps = fps
        self._process: subprocess.Popen | None = None
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found on PATH; it is needed for --preview")

    def write(self, image: np.ndarray) -> None:
        if self._process is None:
            height, width = image.shape[:2]
            self._process = subprocess.Popen(
                [
                    "ffmpeg", "-loglevel", "error", "-y",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(self.fps),
                    "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(self.output_path),
                ],
                stdin=subprocess.PIPE,
            )
        assert self._process.stdin is not None
        self._process.stdin.write(np.ascontiguousarray(image).tobytes())

    def close(self) -> None:
        if self._process is None:
            return
        assert self._process.stdin is not None
        self._process.stdin.close()
        if self._process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.output_path}")



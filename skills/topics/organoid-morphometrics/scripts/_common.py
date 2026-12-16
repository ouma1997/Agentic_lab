"""Shared helpers for the morphometrics scripts: image I/O and display normalization."""

from pathlib import Path

import numpy as np
from skimage import io

EDGE_PX = 3   # Cellpose masks stop 1-2 px short of the image edge: an object this close to it is cut
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def find_images(paths: list[str]) -> list[Path]:
    found = []
    for item in map(Path, paths):
        if item.is_dir():
            found += sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
                            and not p.stem.endswith(("_masks", "_overlay", "_input", "_flows")))
        elif item.suffix.lower() in IMAGE_SUFFIXES:
            found.append(item)
    return found


def read_image(path: Path) -> np.ndarray:
    """Image as read (no channel reordering: skimage returns RGB)."""
    image = io.imread(str(path))
    if image.ndim == 3 and image.shape[-1] == 4:
        image = image[..., :3]
    return image


def to_gray(image: np.ndarray) -> np.ndarray:
    return image.mean(axis=-1) if image.ndim == 3 else image.astype(float)


def to_display(image: np.ndarray) -> np.ndarray:
    """uint8 RGB for overlays and crops; 16-bit and float images are percentile-stretched."""
    data = image.astype(float)
    lo, hi = np.percentile(data, (1, 99.5))
    data = np.clip((data - lo) / (hi - lo if hi > lo else 1), 0, 1)
    data = (data * 255).astype(np.uint8)
    return np.stack([data] * 3, axis=-1) if data.ndim == 2 else data


def read_masks(path: Path) -> np.ndarray:
    return io.imread(str(path)).astype(np.int32)

"""Step 1: load an image and bring it to a common size.

Kernel sizes and windows of the later steps are given in pixels. They only
mean the same for every photo if all photos have about the same size.
"""

from pathlib import Path

import cv2
import numpy as np

from street_text_reader.types import Image

EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
MAX_SIDE = 1600


def load_image(path: Path) -> Image:
    """Return the image as BGR. Raises FileNotFoundError or ValueError."""
    # cv2.imread fails silently for non-ASCII paths on Windows.
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Unreadable image format: {path}")
    return image


def to_gray(image: Image) -> Image:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def shrink(image: Image, max_side: int = MAX_SIDE) -> Image:
    """Limit the longer side to `max_side`; smaller images stay unchanged."""
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return image
    size = (round(width * scale), round(height * scale))
    # INTER_AREA averages pixels and avoids jagged edges when shrinking.
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def acquire(path: Path, max_side: int = MAX_SIDE) -> tuple[Image, Image]:
    """Return the normalised image in colour and in gray."""
    color = shrink(load_image(path), max_side)
    return color, to_gray(color)


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS)

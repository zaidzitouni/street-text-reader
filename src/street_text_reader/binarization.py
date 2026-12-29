"""Step 3: turn a gray image into black text (0) on white ground (255).

All methods compare each pixel with a threshold T. Global methods use one T
for the image, local methods calculate T(x, y) from a window around the pixel.
"""

from collections.abc import Callable
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter

from street_text_reader.types import Image

type Polarity = Literal["auto", "dark", "light"]

DEFAULT_WINDOW = 51


def textured_window(gray: Image, size: int) -> tuple[int, int, int, int]:
    """Square (x, y, size, size) with the most edges: usually the text."""
    size = min(size, *gray.shape)
    energy = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    total = cv2.boxFilter(energy, -1, (size, size), normalize=False)
    half, (height, width) = size // 2, gray.shape
    inner = total[half : height - half or None, half : width - half or None]
    y, x = np.unravel_index(np.argmax(inner), inner.shape)
    return int(x), int(y), size, size


def _count_letter_sized(mask: NDArray[np.bool_]) -> int:
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    areas = stats[1:count, cv2.CC_STAT_AREA]
    smallest, largest = max(4, int(5e-4 * mask.size)), int(0.15 * mask.size)
    return int(((areas >= smallest) & (areas <= largest)).sum())


def is_light_on_dark(gray: Image) -> bool:
    """Guess the polarity: text forms many small objects, the ground few."""
    if min(gray.shape) > 400:  # a whole photo: look at the sign, not at the wall
        x, y, width, height = textured_window(gray, min(gray.shape) // 3)
        gray = gray[y : y + height, x : x + width]
    binary = otsu(gray)
    return _count_letter_sized(binary == 255) > _count_letter_sized(binary == 0)


def normalize_polarity(gray: Image, polarity: Polarity = "auto") -> tuple[Image, bool]:
    """Return dark text on light ground, and whether the image was inverted."""
    invert = is_light_on_dark(gray) if polarity == "auto" else polarity == "light"
    return (cv2.bitwise_not(gray) if invert else gray), invert


def _global(gray: Image, method: int, threshold: float = 0) -> tuple[float, Image]:
    value, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY + method)
    return float(value), binary


def fixed(gray: Image) -> Image:
    return _global(gray, 0, 127)[1]


def otsu(gray: Image) -> Image:
    """T maximises the variance between the two classes."""
    return _global(gray, cv2.THRESH_OTSU)[1]


def otsu_threshold(gray: Image) -> float:
    return _global(gray, cv2.THRESH_OTSU)[0]


def triangle(gray: Image) -> Image:
    return _global(gray, cv2.THRESH_TRIANGLE)[1]


def triangle_threshold(gray: Image) -> float:
    return _global(gray, cv2.THRESH_TRIANGLE)[0]


def _odd(size: float) -> int:
    whole = max(3, int(size))
    return whole if whole % 2 else whole + 1


def window_for(text_height: float) -> int:
    """Window that covers one letter and some ground around it."""
    return _odd(1.8 * text_height)


def adaptive_mean(gray: Image, window: int = DEFAULT_WINDOW) -> Image:
    method = cv2.ADAPTIVE_THRESH_MEAN_C
    return cv2.adaptiveThreshold(gray, 255, method, cv2.THRESH_BINARY, _odd(window), 10)


def adaptive_gaussian(gray: Image, window: int = DEFAULT_WINDOW) -> Image:
    method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    return cv2.adaptiveThreshold(gray, 255, method, cv2.THRESH_BINARY, _odd(window), 10)


def _local_mean_std(gray: Image, window: int) -> tuple[NDArray, NDArray]:
    values = gray.astype(np.float64)
    mean = uniform_filter(values, size=window, mode="reflect")
    mean_square = uniform_filter(values * values, size=window, mode="reflect")
    return mean, np.sqrt(np.maximum(mean_square - mean * mean, 0))


def niblack(gray: Image, window: int = DEFAULT_WINDOW, k: float = -0.2) -> Image:
    """T = m + k s."""
    mean, std = _local_mean_std(gray, _odd(window))
    return np.where(gray > mean + k * std, 255, 0).astype(np.uint8)


def sauvola(
    gray: Image, window: int = DEFAULT_WINDOW, k: float = 0.5, r: float = 128.0
) -> Image:
    """T = m (1 + k (s / r - 1)): flat ground (small s) stays white."""
    mean, std = _local_mean_std(gray, _odd(window))
    return np.where(gray > mean * (1 + k * (std / r - 1)), 255, 0).astype(np.uint8)


def remove_non_text(binary: Image) -> Image:
    """Remove grains, frames and long lines from the binary image of a photo."""
    text = (binary == 0).astype(np.uint8)
    text = cv2.morphologyEx(text, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(text, connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    width = stats[:, cv2.CC_STAT_WIDTH].astype(np.float64)
    height = stats[:, cv2.CC_STAT_HEIGHT].astype(np.float64)
    large = (width > 0.2 * text.shape[1]) | (height > 0.2 * text.shape[0])
    frame = large & (area / (width * height) < 0.15)
    line = large & (np.maximum(width, height) > 15 * np.minimum(width, height))
    keep = (area >= max(8, int(2e-5 * text.size))) & ~frame & ~line
    keep[0] = False  # label 0 is the ground
    return np.where(keep[labels.astype(np.intp)], 0, 255).astype(np.uint8)


# These names appear in the result files and in the report.
GLOBAL_METHODS: dict[str, Callable[[Image], Image]] = {
    "fixed": fixed,
    "otsu": otsu,
    "triangle": triangle,
}
LOCAL_METHODS: dict[str, Callable[[Image, int], Image]] = {
    "adaptive_mean": adaptive_mean,
    "adaptive_gaussian": adaptive_gaussian,
    "niblack": niblack,
    "sauvola": sauvola,
}
METHODS = (*GLOBAL_METHODS, *LOCAL_METHODS)


def binarize(gray: Image, method: str, window: int = DEFAULT_WINDOW) -> Image:
    """Apply a method by name. The text must already be dark."""
    if method in GLOBAL_METHODS:
        return GLOBAL_METHODS[method](gray)
    return LOCAL_METHODS[method](gray, window)

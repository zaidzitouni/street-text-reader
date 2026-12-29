"""Step 5: read each region with Tesseract."""

import os
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract

from street_text_reader.binarization import (
    LOCAL_METHODS,
    binarize,
    normalize_polarity,
    otsu_threshold,
    window_for,
)
from street_text_reader.types import Box, Image

TARGET_HEIGHT = 48  # Tesseract reads letters of 30 to 40 px best
MIN_CONFIDENCE = 50.0
NO_BINARIZATION = "none"


@dataclass(frozen=True)
class Reading:
    """Text of one region. `prepared` is the image that Tesseract received."""

    box: Box
    text: str
    confidence: float
    prepared: Image


def remove_border_objects(binary: Image) -> Image:
    """Remove frames and objects that touch the edge of a cropped region.

    The crop has a margin, so a real letter never touches the edge. With a
    frame around the text, Tesseract takes it for a table and reads nothing.
    """
    text = (binary == 0).astype(np.uint8)
    height, width = text.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(text, connectivity=8)
    x, y, w, h, area = stats.T
    touches = (x == 0) | (y == 0) | (x + w >= width) | (y + h >= height)
    hollow = ((w > 0.5 * width) | (h > 0.9 * height)) & (area < 0.15 * w * h)
    keep = ~(touches | hollow)
    keep[0] = False
    return np.where(keep[labels], 0, 255).astype(np.uint8)


def prepare_region(gray: Image, box: Box, method: str) -> Image:
    """Crop, scale and binarize one region."""
    region = box.grow(0.25, gray.shape).crop(gray)
    scale = TARGET_HEIGHT / max(1, box.height)
    how = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    region = cv2.resize(region, None, fx=scale, fy=scale, interpolation=how)
    if method == NO_BINARIZATION:
        return region
    dark_text, _ = normalize_polarity(region)
    if method in LOCAL_METHODS:
        binary = binarize(dark_text, method, window_for(TARGET_HEIGHT))
    else:
        binary = binarize(dark_text, method)
    binary = remove_border_objects(binary)
    # Tesseract reads text at the very edge of an image badly.
    return cv2.copyMakeBorder(binary, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255,))


def separability(region: Image) -> float:
    """Share of the variance that Otsu's threshold explains (0 to 1)."""
    if region.size == 0 or region.std() < 1:
        return 0.0
    values = region.astype(np.float64)
    is_low = region <= otsu_threshold(region)
    low, high = values[is_low], values[~is_low]
    if low.size == 0 or high.size == 0:
        return 0.0
    weight = low.size * high.size / values.size**2
    return float(weight * (low.mean() - high.mean()) ** 2 / values.var())


def _tesseract_config(psm: int) -> str:
    return f"--psm {psm}"


def read_page(image: Image, language: str, psm: int = 11) -> str:
    """Read a whole image without localization (reference of the experiments)."""
    return pytesseract.image_to_string(
        image, lang=language, config=_tesseract_config(psm)
    )


def read_line(
    prepared: Image, language: str, min_confidence: float
) -> tuple[str, float]:
    """Read one line; return its reliable words and their mean confidence."""
    data = pytesseract.image_to_data(
        prepared,
        lang=language,
        config=_tesseract_config(7),  # 7: the image is a single line
        output_type=pytesseract.Output.DICT,
    )
    words, scores = [], []
    for word, score in zip(data["text"], data["conf"], strict=True):
        if float(score) >= min_confidence and re.search(r"[^\W_]", word):
            words.append(word.strip())
            scores.append(float(score))
    return " ".join(words), float(np.mean(scores)) if scores else 0.0


def read_regions(
    gray: Image,
    boxes: Sequence[Box],
    method: str = "otsu",
    language: str = "fra+eng",
    min_confidence: float = MIN_CONFIDENCE,
    channels: Mapping[str, Image] | None = None,
) -> list[Reading]:
    """Read all regions in parallel and keep their order."""
    images = [gray, *(channels or {}).values()]

    def read(box: Box) -> Reading:
        source = gray
        if len(images) > 1:
            source = max(images, key=lambda image: separability(box.crop(image)))
        prepared = prepare_region(source, box, method)
        text, confidence = read_line(prepared, language, min_confidence)
        return Reading(box, text, confidence, prepared)

    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        return list(pool.map(read, boxes))


def limit_tesseract_threads() -> None:
    """One thread per Tesseract process, because we start several processes."""
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")

"""Step 4: find the lines of text in a photo.

Tesseract invents letters in trees and facades. So we first look for regions
that behave like text, and show only these to Tesseract:

1. A detector proposes boxes, on the image and on two smaller copies of it.
2. Each box is checked: does it contain several letter-sized objects of
   similar height on a common base line?
3. Duplicates are removed, and the rest is sorted in reading order.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import cv2
import numpy as np

from street_text_reader.binarization import normalize_polarity, otsu
from street_text_reader.preprocessing import clahe
from street_text_reader.types import Box, Image

MIN_LETTERS = 2
# Fraction of the image height: 8 px of 1600, about the limit of Tesseract.
MIN_HEIGHT = 0.005
MAX_HEIGHT = 0.2
MAX_REGIONS = 40
SCALES = (1.0, 0.5, 0.25)
SMALLEST_SIDE = 200
MAX_HEIGHT_RATIO = 1.5
MAX_GAP = 1.2

type Detector = Callable[[Image, float], list[Box]]


@dataclass(frozen=True)
class Detection:
    """Accepted boxes in reading order, and all candidates for the figures."""

    boxes: list[Box]
    candidates: list[Box] = field(default_factory=list)


def merge_boxes(
    boxes: Sequence[Box], max_iou: float = 0.3, max_inside: float = 0.8
) -> list[Box]:
    """Drop boxes that a larger one covers."""
    kept: list[Box] = []
    for box in sorted(boxes, key=lambda b: b.area, reverse=True):
        if all(box.iou(k) < max_iou and box.share_inside(k) < max_inside for k in kept):
            kept.append(box)
    return kept


def reading_order(boxes: Sequence[Box]) -> list[Box]:
    """Sort from top to bottom, and from left to right within a row."""
    rows: list[list[Box]] = []
    for box in sorted(boxes, key=lambda b: b.center_y):
        if rows:
            center = np.mean([b.center_y for b in rows[-1]])
            height = np.mean([b.height for b in rows[-1]])
            if abs(box.center_y - center) <= height / 2:
                rows[-1].append(box)
                continue
        rows.append([box])
    return [box for row in rows for box in sorted(row, key=lambda b: b.x)]


# --- Check -------------------------------------------------------------------


def _text_mask(region: Image) -> Image:
    """Text as 255, ground as 0, whatever the colours of the sign are."""
    gray, _ = normalize_polarity(region)
    return cv2.bitwise_not(otsu(gray))


def find_letters(region: Image) -> list[Box]:
    """Boxes of the connected objects that have the size of a letter."""
    height, width = region.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        _text_mask(region), connectivity=8
    )
    letters = []
    for x, y, w, h, area in stats[1:count].tolist():
        right_height = 0.3 * height <= h <= 0.98 * height
        right_width = w <= 1.5 * h and w <= 0.9 * width
        if right_height and right_width and area >= 0.1 * w * h:
            letters.append(Box(x, y, w, h))
    return letters


def count_aligned_letters(gray: Image, box: Box) -> int:
    """Number of letters if the box looks like a line of text, otherwise 0."""
    region = box.grow(0.1, gray.shape).crop(gray)
    if region.size == 0 or region.std() < 12:  # flat area
        return 0
    letters = find_letters(region)
    if len(letters) < MIN_LETTERS:
        return 0
    heights = np.array([b.height for b in letters], dtype=float)
    bases = np.array([b.bottom for b in letters], dtype=float)
    typical = float(np.median(heights))
    similar = np.abs(heights - typical) < 0.3 * typical
    if similar.sum() < MIN_LETTERS or bases[similar].std() > 0.25 * typical:
        return 0
    return int(similar.sum())


def split_lines(gray: Image, box: Box) -> list[Box]:
    """Split a box with several lines at the empty rows between them.

    Only letter-sized objects count. The frame of a sign touches every row and
    would hide the gaps. Returns nothing if there are fewer than two lines.
    """
    region = box.crop(gray)
    if region.size == 0:
        return []
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        _text_mask(region), connectivity=8
    )
    _, _, w, h, area = stats.T
    keep = (h >= 0.08 * box.height) & (h <= 0.7 * box.height)
    keep &= (w <= 1.5 * h) & (area >= 0.1 * w * h)
    keep[0] = False
    letters = keep[labels]
    profile = letters.sum(axis=1)
    occupied = profile > 0.02 * max(1, profile.max())
    changes = np.flatnonzero(np.diff(np.concatenate(([0], occupied, [0]))))
    rows = [
        (int(top), int(bottom))
        for top, bottom in list(pairwise(changes))[::2]
        if bottom - top >= 0.12 * box.height
    ]
    if len(rows) < 2:
        return []
    lines = []
    for top, bottom in rows:
        columns = np.flatnonzero(letters[top:bottom].any(axis=0))
        left, right = int(columns[0]), int(columns[-1]) + 1
        lines.append(Box(box.x + left, box.y + top, right - left, bottom - top))
    return lines


# --- Detectors ---------------------------------------------------------------


def group_letters(letters: Sequence[Box]) -> list[Box]:
    """Join neighbouring letters of similar height into lines (union-find)."""
    parent = list(range(len(letters)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(letters)), key=lambda i: letters[i].x)
    for position, i in enumerate(order):
        a = letters[i]
        for j in order[position + 1 :]:
            b = letters[j]
            gap = b.x - a.right
            # Later letters are even further away, but may be taller. Stop only
            # when no letter of a permitted height could still be near enough.
            if gap > MAX_GAP * MAX_HEIGHT_RATIO * a.height:
                break
            low, high = sorted((a.height, b.height))
            if (
                gap <= MAX_GAP * high
                and high <= MAX_HEIGHT_RATIO * low
                and abs(a.center_y - b.center_y) <= 0.5 * low
            ):
                parent[root(i)] = root(j)

    groups: dict[int, list[Box]] = {}
    for i, letter in enumerate(letters):
        groups.setdefault(root(i), []).append(letter)
    lines = []
    for group in groups.values():
        if len(group) >= MIN_LETTERS:
            x, y = min(b.x for b in group), min(b.y for b in group)
            right, bottom = max(b.right for b in group), max(b.bottom for b in group)
            lines.append(Box(x, y, right - x, bottom - y))
    return lines


def detect_mser(gray: Image, min_height: float = MIN_HEIGHT) -> list[Box]:
    """Letters are regions that stay stable while the threshold changes."""
    height = gray.shape[0]
    smallest, largest = max(30, int(1e-5 * gray.size)), int(0.01 * gray.size)
    mser = cv2.MSER.create(5, smallest, largest)
    # Noise makes regions unstable; without smoothing MSER misses most letters.
    _, found = mser.detectRegions(cv2.bilateralFilter(gray, 7, 40, 40))
    letters = [
        box
        for box in (Box(*map(int, values)) for values in found)
        if min_height * height <= box.height <= MAX_HEIGHT * height
        and 0.1 <= box.width / box.height <= 1.5
    ]
    return group_letters(merge_boxes(letters, max_iou=0.7, max_inside=0.95))


def detect_morphology(gray: Image, min_height: float = MIN_HEIGHT) -> list[Box]:
    """Join the edges of neighbouring letters with a flat, wide closing."""
    height, width = gray.shape
    smooth = cv2.bilateralFilter(gray, 7, 40, 40)
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges = otsu(cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, ellipse))
    square = np.ones((3, 3), np.uint8)
    # Remove long horizontal lines first: they would join letters and frame.
    segment = np.ones((1, max(15, int(0.04 * width))), np.uint8)
    long_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, segment)
    edges = cv2.subtract(edges, cv2.dilate(long_lines, square))
    bridge = np.ones((3, max(9, int(0.02 * width))), np.uint8)
    lines = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, bridge)
    lines = cv2.morphologyEx(lines, cv2.MORPH_OPEN, square)
    contours, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        box = Box(*cv2.boundingRect(contour))
        if (
            min_height * height <= box.height <= MAX_HEIGHT * height
            and 0.8 * box.height <= box.width <= 0.95 * width
            and cv2.countNonZero(box.crop(lines)) >= 0.25 * box.area
        ):
            boxes.append(box)
    return boxes


DETECTORS: dict[str, tuple[Detector, ...]] = {
    "mser": (detect_mser,),
    "morphology": (detect_morphology,),
    "union": (detect_morphology, detect_mser),
}


# --- Channels and entry point ------------------------------------------------


def _yellow_blue(color: Image) -> Image:
    return cv2.cvtColor(color, cv2.COLOR_BGR2LAB)[:, :, 2]


def _local_contrast(color: Image) -> Image:
    return clahe(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))


# b_lab: text that differs from its ground in colour but not in brightness.
# clahe: text with little contrast, such as engraved letters.
CHANNELS: dict[str, Callable[[Image], Image]] = {
    "b_lab": _yellow_blue,
    "clahe": _local_contrast,
}


def extra_channels(color: Image, names: Sequence[str]) -> dict[str, Image]:
    return {name: CHANNELS[name](color) for name in names}


def _candidates(gray: Image, detector: Detector, min_height: float) -> list[Box]:
    """Run a detector on several scales; its kernels suit letters of 10-30 px."""
    found = []
    for scale in SCALES:
        if min(gray.shape) * scale < SMALLEST_SIDE:
            continue
        image = gray
        if scale != 1:
            image = cv2.resize(
                gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        found += [
            Box(*(int(value / scale) for value in box))
            for box in detector(image, min_height)
        ]
    return found


def detect_text(
    gray: Image,
    detector: str = "mser",
    channels: Mapping[str, Image] | None = None,
    min_height: float = MIN_HEIGHT,
    max_regions: int | None = MAX_REGIONS,
) -> Detection:
    """Find lines of text in the gray image and in optional extra channels."""
    candidates: list[Box] = []
    letters: dict[Box, int] = {}
    for image in (gray, *(channels or {}).values()):
        for function in DETECTORS[detector]:
            found = _candidates(image, function, min_height)
            candidates += found
            for box in found:
                # Check on the channel where the box was found: white letters
                # on gold cannot be separated in gray.
                count = count_aligned_letters(image, box)
                accepted = {box: count}
                if not count:  # perhaps several lines in one box
                    accepted = {
                        line: count_aligned_letters(image, line)
                        for line in split_lines(image, box)
                    }
                letters |= {b: n for b, n in accepted.items() if n}

    boxes = merge_boxes(list(letters))
    if max_regions is not None and len(boxes) > max_regions:
        boxes.sort(key=lambda b: (letters[b], b.area), reverse=True)
        boxes = boxes[:max_regions]
    return Detection(reading_order(boxes), candidates)

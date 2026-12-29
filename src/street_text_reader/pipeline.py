"""The whole way from a photo to the text for the user."""

import time
from dataclasses import dataclass
from pathlib import Path

from street_text_reader.acquisition import acquire
from street_text_reader.detection import (
    MAX_REGIONS,
    MIN_HEIGHT,
    Detection,
    detect_text,
    extra_channels,
)
from street_text_reader.presentation import Line, delivered_lines
from street_text_reader.recognition import MIN_CONFIDENCE, Reading, read_regions
from street_text_reader.types import Image


@dataclass(frozen=True)
class Settings:
    """The defaults are the configuration that did best in the comparison."""

    detector: str = "mser"
    binarization: str = "otsu"
    channels: tuple[str, ...] = ()
    language: str = "fra+eng"
    min_confidence: float = MIN_CONFIDENCE
    min_height: float = MIN_HEIGHT
    max_regions: int | None = MAX_REGIONS


@dataclass(frozen=True)
class Result:
    color: Image
    detection: Detection
    readings: list[Reading]
    lines: list[Line]
    seconds: float

    @property
    def text(self) -> str:
        return "\n".join(text for text, _ in self.lines)


def read_photo(path: Path, settings: Settings | None = None) -> Result:
    settings = settings or Settings()
    start = time.perf_counter()
    color, gray = acquire(path)
    channels = extra_channels(color, settings.channels)
    detection = detect_text(
        gray, settings.detector, channels, settings.min_height, settings.max_regions
    )
    readings = read_regions(
        gray,
        detection.boxes,
        settings.binarization,
        settings.language,
        settings.min_confidence,
        channels,
    )
    lines = delivered_lines(readings)
    return Result(color, detection, readings, lines, time.perf_counter() - start)

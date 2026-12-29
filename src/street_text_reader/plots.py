"""Figures of the experiments."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from street_text_reader.detection import Detection
from street_text_reader.image_metrics import gray_histogram
from street_text_reader.recognition import Reading
from street_text_reader.types import Image

BLUE = "#4C72B0"
RED = "#C44E52"
LINE_COLORS = (RED, "#55A868", "#8172B2", "#CCB974", "#64B5CD")


def _show(ax: Axes, image: Image, title: str) -> None:
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def _histogram(ax: Axes, gray: Image) -> None:
    counts = gray_histogram(gray)
    ax.fill_between(np.arange(256), counts, color=BLUE, alpha=0.8, linewidth=0)
    ax.set_xlim(0, 255)
    ax.set_yticks([])
    ax.tick_params(labelsize=7)


def _save(figure: Figure, path: Path, dpi: int = 150) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)


def image_grid(
    images: Mapping[str, Image],
    path: Path,
    title: str,
    columns: int,
    histograms: bool = False,
) -> None:
    """Compare the results of several methods, optionally with histograms."""
    rows = -(-len(images) // columns)
    heights = [3, 1] * rows if histograms else [3] * rows
    figure = Figure(figsize=(4 * columns, 0.9 * sum(heights) + 0.6))
    axes = figure.subplots(
        len(heights), columns, squeeze=False, gridspec_kw={"height_ratios": heights}
    )
    for ax in axes.flat:
        ax.axis("off")
    for i, (name, image) in enumerate(images.items()):
        row, column = divmod(i, columns)
        _show(axes[row * (2 if histograms else 1), column], image, name)
        if histograms:
            axes[2 * row + 1, column].axis("on")
            _histogram(axes[2 * row + 1, column], image)
    figure.suptitle(title, fontsize=11)
    _save(figure, path)


def zoom_row(
    images: Mapping[str, Image], window: tuple[int, int, int, int], path: Path
) -> None:
    """The same small window of each image, to see the edges of the letters."""
    x, y, width, height = window
    figure = Figure(figsize=(2.6 * len(images), 2.6 * height / width + 0.5))
    axes = figure.subplots(1, len(images), squeeze=False)[0]
    for ax, (name, image) in zip(axes, images.items(), strict=True):
        _show(ax, image[y : y + height, x : x + width], name)
    _save(figure, path)


def bar_chart(values: Mapping[str, float], title: str, label: str, path: Path) -> None:
    figure = Figure(figsize=(max(6, 0.6 * len(values)), 3.4))
    ax = figure.subplots()
    ax.bar(list(values), list(values.values()), color=BLUE)
    if len(values) > 5:
        ax.tick_params(axis="x", rotation=35)
    positive = [value for value in values.values() if value > 0]
    if positive and max(positive) > 50 * min(positive):
        ax.set_yscale("symlog", linthresh=1)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(label, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    _save(figure, path)


def threshold_histogram(
    gray: Image, thresholds: Mapping[str, float], path: Path, title: str
) -> None:
    figure = Figure(figsize=(7, 3))
    ax = figure.subplots()
    _histogram(ax, gray)
    for (name, value), color in zip(thresholds.items(), LINE_COLORS, strict=False):
        ax.axvline(value, color=color, linewidth=1.5, label=f"{name}: T = {value:.0f}")
    ax.set_xlabel("gray value", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    _save(figure, path)


def detection_figure(
    color: Image, detections: Mapping[str, Detection], path: Path, title: str
) -> None:
    """Candidates in red, accepted regions in green."""
    ratio = color.shape[0] / color.shape[1]
    figure = Figure(figsize=(6 * len(detections), 6 * ratio + 0.6))
    axes = figure.subplots(1, len(detections), squeeze=False)[0]
    thin = max(1, color.shape[1] // 800)
    for ax, (name, found) in zip(axes, detections.items(), strict=True):
        photo = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        for boxes, mark, width in (
            (found.candidates, (230, 40, 40), thin),
            (found.boxes, (20, 200, 60), 4 * thin),
        ):
            for box in boxes:
                corner = (box.right, box.bottom)
                cv2.rectangle(photo, (box.x, box.y), corner, mark, width)
        counts = f"{len(found.boxes)} region(s) / {len(found.candidates)} candidates"
        _show(ax, photo, f"{name}: {counts}")
    figure.suptitle(title, fontsize=10)
    _save(figure, path, dpi=110)


def region_sheet(readings: Sequence[Reading], path: Path, title: str) -> None:
    """The regions as Tesseract received them, with the text it returned."""
    shown = readings[:24]
    if not shown:
        return
    figure = Figure(figsize=(6, 0.9 * len(shown) + 0.5), layout="constrained")
    axes = figure.subplots(len(shown), 1, squeeze=False)[:, 0]
    for ax, reading in zip(axes, shown, strict=True):
        ax.imshow(reading.prepared, cmap="gray", vmin=0, vmax=255)
        text = reading.text or "(nothing reliable)"
        caption = f"{text}   [confidence {reading.confidence:.0f}]"
        ax.set_title(caption, fontsize=8, loc="left", parse_math=False)
        ax.axis("off")
    figure.suptitle(title, fontsize=9)
    figure.savefig(path, dpi=110)

"""Create the fixed figures of the report and the presentation.

Usage, from the project folder: uv run python docs/make_figures.py
"""

import sys
from pathlib import Path

import cv2
from matplotlib.figure import Figure

from street_text_reader import binarization, plots
from street_text_reader.acquisition import acquire
from street_text_reader.detection import detect_text, extra_channels
from street_text_reader.pipeline import read_photo
from street_text_reader.preprocessing import DENOISERS, preprocess, stretch
from street_text_reader.presentation import save_reading_card
from street_text_reader.types import Box, Image

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
# Text of photos that no configuration can read: caption and box in percent.
FAILURES = {
    "plaques_032": ("Arabic (STOP)", Box(47, 5, 34, 28)),
    "plaques_036": ("Against the light", Box(18, 38, 10, 18)),
    "plaques_041": ("Painted Arabic", Box(25, 11, 47, 16)),
    "plaques_024": ("Engraved letters", Box(36, 35, 31, 28)),
    "storefronts_007": ("Neon at night", Box(47, 7, 16, 15)),
    "plaques_043": ("Letters of 6 to 8 px", Box(28, 30, 18, 7)),
}


def photo(name: str) -> Path:
    return ROOT / "data" / "images" / name.split("_")[0] / f"{name}.jpg"


def crop(image: Image, percent: Box) -> Image:
    height, width = image.shape[:2]
    x, w = (int(v * width / 100) for v in (percent.x, percent.width))
    y, h = (int(v * height / 100) for v in (percent.y, percent.height))
    return Box(x, y, w, h).crop(image)


def engraved_plaque() -> None:
    """Noise filters and thresholds on a plaque below a shadow."""
    _, gray = acquire(photo("plaques_024"))
    images = {name: method(gray) for name, method in DENOISERS.items()}
    window = (595, 410, 420, 190)
    plots.zoom_row(images, window, FIGURES / "denoising_zoom_024.png")

    gray, _ = binarization.normalize_polarity(preprocess(gray))
    images = {"preprocessed": gray}
    for method in binarization.METHODS:
        binary = binarization.binarize(gray, method)
        images[method] = binarization.remove_non_text(binary)
    title = "plaques_024.jpg: binarizations (local window 51 px)"
    plots.image_grid(images, FIGURES / "binarization_024.png", title, 4)
    thresholds = {
        "fixed": 127.0,
        "otsu": binarization.otsu_threshold(gray),
        "triangle": binarization.triangle_threshold(gray),
    }
    path = FIGURES / "histogram_024.png"
    title = "plaques_024.jpg: global thresholds"
    plots.threshold_histogram(gray, thresholds, path, title)


def color_channel() -> None:
    """White letters on gold: invisible in gray, clear in the b channel."""
    color, gray = acquire(photo("plaques_016"))
    images = {
        "colour": cv2.cvtColor(color, cv2.COLOR_BGR2RGB),
        "gray": gray,
        "b channel (Lab), stretched": stretch(
            extra_channels(color, ["b_lab"])["b_lab"]
        ),
    }
    sign = Box(25, 38, 48, 36)
    images = {name: crop(image, sign) for name, image in images.items()}
    height, width = images["gray"].shape
    window = (0, 0, width, height)
    plots.zoom_row(images, window, FIGURES / "color_channel_016.png")


def sign_post() -> None:
    """Detection, regions and reading card of the same photo."""
    path = photo("signs_006")
    result = read_photo(path)
    _, gray = acquire(path)
    found = {
        "mser": result.detection,
        "morphology": detect_text(gray, "morphology"),
    }
    target = FIGURES / "detection_006.png"
    plots.detection_figure(result.color, found, target, path.name)
    title = f"{path.name}: regions for Tesseract"
    plots.region_sheet(result.readings, FIGURES / "regions_006.png", title)
    save_reading_card(result.color, result.lines, FIGURES / "card_006.png")


def failures() -> None:
    figure = Figure(figsize=(10.4, 4.6), layout="constrained")
    axes = figure.subplots(2, 3)
    for ax, (name, (caption, box)) in zip(axes.flat, FAILURES.items(), strict=True):
        _, gray = acquire(photo(name))
        ax.imshow(crop(gray, box), cmap="gray")
        ax.set_title(f"{name}: {caption}", fontsize=10)
        ax.axis("off")
    figure.savefig(FIGURES / "failures.png", dpi=150)


def main() -> int:
    FIGURES.mkdir(exist_ok=True)
    engraved_plaque()
    color_channel()
    sign_post()
    failures()
    return 0


if __name__ == "__main__":
    sys.exit(main())

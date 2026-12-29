"""Experiment 3: compare thresholds on the whole photo."""

import logging
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from street_text_reader import binarization, plots
from street_text_reader.acquisition import acquire
from street_text_reader.dataset import Sample
from street_text_reader.evaluation import METRICS, evaluate
from street_text_reader.experiments.common import ScoreTable, one_line, write_csv
from street_text_reader.preprocessing import preprocess
from street_text_reader.recognition import read_page

logger = logging.getLogger(__name__)

SWEEP_WINDOWS = (15, 31, 51, 81, 121)
SWEEP_K = (0.1, 0.2, 0.35, 0.5)
GRAY = "gray (Tesseract)"  # Tesseract binarizes the gray image itself
HEADER = ["image", "inverted", "method", "milliseconds", "text_pixel_share"]
HEADER += ["components", *METRICS, "words_read", "ocr_text"]


def run(
    samples: Sequence[Sample],
    output: Path,
    language: str = "fra+eng",
    ocr: bool = False,
    sweep: bool = False,
    denoiser: str = "nlm",
    contrast: str = "clahe",
) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    table, sweep_table = ScoreTable(), ScoreTable()
    rows, sweep_rows = [], []
    milliseconds: defaultdict[str, list[float]] = defaultdict(list)

    for number, sample in enumerate(samples, 1):
        name, stem = sample.image.name, sample.image.stem
        logger.info("[%d/%d] %s", number, len(samples), name)
        _, gray = acquire(sample.image)
        prepared = preprocess(gray, denoiser, contrast)
        gray, inverted = binarization.normalize_polarity(prepared)

        images = {GRAY: gray}
        details: dict[str, list[object]] = {GRAY: ["", "", ""]}
        for method in binarization.METHODS:
            start = time.perf_counter()
            raw = binarization.binarize(gray, method)
            image = binarization.remove_non_text(raw)
            duration = 1000 * (time.perf_counter() - start)
            milliseconds[method].append(duration)
            text_pixels = image == 0
            objects = cv2.connectedComponents(text_pixels.astype(np.uint8))[0] - 1
            details[method] = [f"{duration:.1f}", f"{text_pixels.mean():.4f}", objects]
            images[method] = image

        for method, image in images.items():
            found: list[object] = [""] * (len(METRICS) + 2)
            if ocr:
                text = read_page(image, language)
                scores = evaluate(sample.reference, text)
                table.add(method, scores)
                found = [*scores.formatted(), len(text.split()), one_line(text)]
            rows.append([name, inverted, method, *details[method], *found])

        path = figures / f"{stem}_binarization.png"
        plots.image_grid(images, path, f"{name}: binarizations", 4)
        window = binarization.textured_window(gray, 200)
        plots.zoom_row(images, window, figures / f"{stem}_zoom.png")
        thresholds = {
            "fixed": 127.0,
            "otsu": binarization.otsu_threshold(gray),
            "triangle": binarization.triangle_threshold(gray),
        }
        path = figures / f"{stem}_histogram.png"
        plots.threshold_histogram(gray, thresholds, path, f"{name}: global thresholds")

        if sweep:
            for size in SWEEP_WINDOWS:
                for k in SWEEP_K:
                    raw = binarization.sauvola(gray, size, k)
                    text = read_page(binarization.remove_non_text(raw), language)
                    scores = evaluate(sample.reference, text)
                    sweep_table.add(f"window {size}, k {k}", scores)
                    values = [f"{scores.cer:.3f}", f"{scores.word_f1:.3f}"]
                    sweep_rows.append([name, size, k, *values])

    write_csv(output / "binarization.csv", HEADER, rows)
    means = {method: float(np.mean(v)) for method, v in milliseconds.items()}
    path = output / "summary_temps.png"
    plots.bar_chart(means, "Mean time of binarization", "ms", path)
    if ocr:
        table.save(output, "summary_ocr.csv", "OCR by binarization")
    if sweep:
        header = ["image", "window", "k", "cer", "word_f1"]
        write_csv(output / "sauvola_sweep.csv", header, sweep_rows)
        folder = output / "sweep"
        folder.mkdir(exist_ok=True)
        sweep_table.save(folder, "summary_balayage.csv", "Parameter sweep of Sauvola")

"""Experiment 4: find the text first, then read region by region.

The scores belong to the text that the user receives, after the last filter.
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from street_text_reader import plots
from street_text_reader.acquisition import acquire
from street_text_reader.dataset import Sample
from street_text_reader.detection import detect_text, extra_channels
from street_text_reader.evaluation import METRICS, evaluate
from street_text_reader.experiments.common import ScoreTable, write_csv
from street_text_reader.pipeline import Settings
from street_text_reader.presentation import delivered_lines
from street_text_reader.recognition import read_regions

logger = logging.getLogger(__name__)

HEADER = ["image", "configuration", "regions", *METRICS]
HEADER += ["seconds", "words_read", "ocr_text"]


def run(
    samples: Sequence[Sample],
    output: Path,
    detectors: Sequence[str],
    methods: Sequence[str],
    settings: Settings | None = None,
) -> None:
    """Compare detectors and binarizations; `settings` holds everything else."""
    settings = settings or Settings()
    final = f"{settings.detector}+{settings.binarization}"
    figures, texts = output / "figures", output / "texts"
    for folder in (figures, texts):
        folder.mkdir(parents=True, exist_ok=True)
    table, rows = ScoreTable(), []

    for number, sample in enumerate(samples, 1):
        name, stem = sample.image.name, sample.image.stem
        logger.info("[%d/%d] %s", number, len(samples), name)
        start = time.perf_counter()
        color, gray = acquire(sample.image)
        channels = extra_channels(color, settings.channels)
        loading = time.perf_counter() - start
        detections = {}
        for detector in detectors:
            start = time.perf_counter()
            found = detect_text(
                gray, detector, channels, settings.min_height, settings.max_regions
            )
            detecting = loading + time.perf_counter() - start
            detections[detector] = found
            for method in methods:
                current = replace(settings, detector=detector, binarization=method)
                start = time.perf_counter()
                readings = read_regions(
                    gray,
                    found.boxes,
                    current.binarization,
                    current.language,
                    current.min_confidence,
                    channels,
                )
                lines = [text for text, _ in delivered_lines(readings)]
                seconds = detecting + time.perf_counter() - start
                text = "\n".join(lines)
                scores = evaluate(sample.reference, text)
                configuration = f"{detector}+{method}"
                table.add(configuration, scores)
                rows.append(
                    [name, configuration, len(found.boxes), *scores.formatted()]
                    + [f"{seconds:.2f}", len(text.split()), " | ".join(lines)]
                )
                if configuration == final:
                    path = figures / f"{stem}_regions.png"
                    plots.region_sheet(readings, path, f"{name}: {final}")
                    path = texts / f"{stem}.txt"
                    path.write_text(text + "\n", encoding="utf-8")
        path = figures / f"{stem}_detection.png"
        plots.detection_figure(color, detections, path, name)

    write_csv(output / "localization.csv", HEADER, rows)
    table.save(output, "summary_localization.csv", "Localization and OCR by region")

"""Experiment 1: Tesseract on the unchanged photo, the reference for all others."""

import logging
import time
from collections.abc import Sequence
from pathlib import Path

import cv2

from street_text_reader.acquisition import load_image
from street_text_reader.dataset import Sample
from street_text_reader.evaluation import METRICS, evaluate
from street_text_reader.experiments.common import ScoreTable, one_line, write_csv
from street_text_reader.recognition import read_page

logger = logging.getLogger(__name__)

# 3: default, expects a page layout. 11: scattered text without layout.
MODES = (3, 11)
HEADER = ["image", "category", "width", "height", "psm", *METRICS]
HEADER += ["seconds", "words_expected", "words_read", "ocr_text"]


def run(samples: Sequence[Sample], output: Path, language: str = "fra+eng") -> None:
    table, rows = ScoreTable(), []
    for number, sample in enumerate(samples, 1):
        logger.info("[%d/%d] %s", number, len(samples), sample.image.name)
        # Tesseract expects RGB. Nothing else is changed.
        image = cv2.cvtColor(load_image(sample.image), cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        for psm in MODES:
            start = time.perf_counter()
            text = read_page(image, language, psm)
            seconds = time.perf_counter() - start
            scores = evaluate(sample.reference, text)
            table.add(f"psm {psm}: all", scores)
            table.add(f"psm {psm}: {sample.category}", scores)
            rows.append(
                [sample.image.name, sample.category, width, height, psm]
                + scores.formatted()
                + [f"{seconds:.2f}", len(sample.reference.split())]
                + [len(text.split()), one_line(text)]
            )
    write_csv(output / "baseline.csv", HEADER, rows)
    table.save(output, "summary_baseline.csv", "Tesseract on the unchanged photo")

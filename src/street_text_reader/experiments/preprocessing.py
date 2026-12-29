"""Experiment 2: which noise filter and which contrast method help?"""

import logging
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from street_text_reader import image_metrics, plots
from street_text_reader.acquisition import acquire
from street_text_reader.binarization import textured_window
from street_text_reader.dataset import Sample
from street_text_reader.evaluation import METRICS, evaluate
from street_text_reader.experiments.common import ScoreTable, one_line, write_csv
from street_text_reader.preprocessing import (
    CONTRASTS,
    DENOISERS,
    estimate_noise,
    preprocess,
)
from street_text_reader.recognition import read_page
from street_text_reader.types import Image

logger = logging.getLogger(__name__)

SEED = 0
# A good filter also removes the noise that a photo already has. A noisy photo
# is therefore no fair reference.
MAX_REFERENCE_NOISE = 6.0
OCR_DENOISERS = ("none", "median", "bilateral", "nlm")
OCR_CONTRASTS = ("none", "equalize", "clahe")


def _noisy_versions(gray: Image) -> dict[str, Image]:
    rng = np.random.default_rng(SEED)
    return {
        "gaussian_15": image_metrics.add_gaussian_noise(gray, 15, rng),
        "salt_pepper_5": image_metrics.add_salt_and_pepper(gray, 0.05, rng),
    }


def _mean_chart(
    values: dict[str, list[float]], title: str, label: str, path: Path
) -> None:
    means = {name: float(np.mean(numbers)) for name, numbers in values.items()}
    summary = "  ".join(f"{name}={value:.3f}" for name, value in means.items())
    logger.info("%s: %s", title, summary)
    plots.bar_chart(means, title, label, path)


def run(
    samples: Sequence[Sample],
    output: Path,
    language: str = "fra+eng",
    ocr: bool = False,
) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    noise_rows, contrast_rows, ocr_rows = [], [], []
    similarity: defaultdict[str, defaultdict[str, list[float]]]
    similarity = defaultdict(lambda: defaultdict(list))
    milliseconds, contrast = defaultdict(list), defaultdict(list)
    table = ScoreTable()

    for number, sample in enumerate(samples, 1):
        name, stem = sample.image.name, sample.image.stem
        _, gray = acquire(sample.image)
        noise = estimate_noise(gray)
        logger.info("[%d/%d] %s (noise %.1f)", number, len(samples), name, noise)

        denoised = {key: method(gray) for key, method in DENOISERS.items()}
        title = f"{name}: noise reduction"
        plots.image_grid(denoised, figures / f"{stem}_denoising.png", title, 5)
        window = textured_window(gray, 160)
        plots.zoom_row(denoised, window, figures / f"{stem}_zoom.png")

        noisy_images = _noisy_versions(gray) if noise <= MAX_REFERENCE_NOISE else {}
        for kind, noisy in noisy_images.items():
            for key, method in DENOISERS.items():
                start = time.perf_counter()
                result = method(noisy)
                duration = 1000 * (time.perf_counter() - start)
                ssim = image_metrics.ssim(gray, result)
                psnr = image_metrics.psnr(gray, result)
                row = [name, kind, key, f"{psnr:.2f}", f"{ssim:.4f}"]
                noise_rows.append([*row, f"{duration:.1f}"])
                similarity[kind][key].append(ssim)
                milliseconds[key].append(duration)

        versions = {key: f(denoised["nlm"]) for key, f in CONTRASTS.items()}
        for key, image in versions.items():
            rms = image_metrics.rms_contrast(image)
            contrast[key].append(rms)
            row = [name, f"{noise:.2f}", key, f"{rms:.4f}"]
            row.append(f"{image_metrics.entropy(image):.3f}")
            contrast_rows.append([*row, f"{image_metrics.sharpness(image):.1f}"])
        path = figures / f"{stem}_contrast.png"
        plots.image_grid(versions, path, f"{name}: contrast", 5, histograms=True)

        if ocr:
            for denoiser in OCR_DENOISERS:
                for method in OCR_CONTRASTS:
                    text = read_page(preprocess(gray, denoiser, method), language)
                    scores = evaluate(sample.reference, text)
                    table.add(f"{denoiser}+{method}", scores)
                    row = [name, denoiser, method, *scores.formatted()]
                    ocr_rows.append([*row, len(text.split()), one_line(text)])

    header = ["image", "noise", "method", "psnr_db", "ssim", "milliseconds"]
    write_csv(output / "denoising_reference.csv", header, noise_rows)
    header = ["image", "estimated_noise", "method", "rms_contrast"]
    header += ["entropy_bits", "sharpness"]
    write_csv(output / "contrast.csv", header, contrast_rows)
    for kind, values in similarity.items():
        path = output / f"summary_ssim_{kind}.png"
        _mean_chart(values, f"Mean SSIM, noise {kind}", "SSIM", path)
    if milliseconds:
        path = output / "summary_temps.png"
        _mean_chart(milliseconds, "Mean time of noise reduction", "ms", path)
    path = output / "summary_contrast.png"
    _mean_chart(contrast, "Mean RMS contrast (after NLM)", "RMS", path)
    if ocr:
        header = ["image", "denoiser", "contrast", *METRICS]
        header += ["words_read", "ocr_text"]
        write_csv(output / "ocr_preprocessing.csv", header, ocr_rows)
        table.save(output, "summary_ocr.csv", "OCR by preprocessing")

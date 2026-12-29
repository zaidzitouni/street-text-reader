from pathlib import Path

import cv2
import numpy as np
import pytest

from street_text_reader import image_metrics
from street_text_reader.acquisition import load_image, shrink
from street_text_reader.preprocessing import CONTRASTS, DENOISERS, estimate_noise
from street_text_reader.statistics import compare, median_interval
from street_text_reader.types import Image


@pytest.mark.parametrize("name", list(DENOISERS | CONTRASTS))
def test_methods_keep_shape_and_type(name: str, dark_sign: Image) -> None:
    result = (DENOISERS | CONTRASTS)[name](dark_sign)
    assert result.shape == dark_sign.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize("value", [0, 128, 255])
def test_contrast_methods_accept_flat_images(value: int) -> None:
    flat = np.full((64, 64), value, dtype=np.uint8)
    for method in CONTRASTS.values():
        assert method(flat).shape == flat.shape


def test_noise_estimate() -> None:
    rng = np.random.default_rng(0)
    flat = np.full((300, 300), 128, dtype=np.uint8)
    noisy = image_metrics.add_gaussian_noise(flat, 10, rng)
    assert estimate_noise(noisy) == pytest.approx(10, rel=0.05)


def test_image_metrics_of_equal_images(dark_sign: Image) -> None:
    assert image_metrics.psnr(dark_sign, dark_sign) == float("inf")
    assert image_metrics.ssim(dark_sign, dark_sign) == pytest.approx(1)


def test_shrink_never_enlarges() -> None:
    assert shrink(np.zeros((3200, 1600, 3), np.uint8)).shape == (1600, 800, 3)
    assert shrink(np.zeros((100, 50, 3), np.uint8)).shape == (100, 50, 3)


def test_load_image(tmp_path: Path, dark_sign: Image) -> None:
    good, bad, empty = (tmp_path / n for n in ("é.png", "bad.png", "empty.png"))
    good.write_bytes(cv2.imencode(".png", dark_sign)[1].tobytes())
    bad.write_text("no image", encoding="utf-8")
    empty.touch()
    assert load_image(good).shape == (400, 900, 3)
    for path in (bad, empty):
        with pytest.raises(ValueError, match="Unreadable"):
            load_image(path)


def test_comparison_and_interval() -> None:
    result = compare([0.5, 0.2, 0.9], [0.1, 0.2, 1.0])
    assert (result.better, result.equal, result.worse) == (1, 1, 1)
    assert compare([1, 1], [1, 1]).p_value == 1
    low, high = median_interval([0.1, 0.2, 0.3, 0.4, 0.5])
    assert low <= 0.3 <= high

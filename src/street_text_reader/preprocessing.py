"""Step 2: noise reduction and contrast, on gray images.

The final configuration does not use this step for the whole image, because
the comparison showed no benefit. The methods stay for that comparison.
"""

from collections.abc import Callable

import cv2
import numpy as np

from street_text_reader.types import Image

type Filter = Callable[[Image], Image]


def estimate_noise(gray: Image) -> float:
    """Standard deviation of the noise (Immerkaer, 1996).

    The mask cancels flat areas and slopes, so mostly noise remains.
    """
    mask = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    response = cv2.filter2D(gray.astype(np.float64), -1, mask)[1:-1, 1:-1]
    if response.size == 0:
        return 0.0
    return float(np.sqrt(np.pi / 2) * np.abs(response).mean() / 6)


def gaussian(gray: Image) -> Image:
    return cv2.GaussianBlur(gray, (5, 5), 0)


def median(gray: Image) -> Image:
    return cv2.medianBlur(gray, 3)


def bilateral(gray: Image) -> Image:
    return cv2.bilateralFilter(gray, 9, 50, 50)


def non_local_means(gray: Image) -> Image:
    """Non-local means; the strength follows the estimated noise."""
    strength = float(np.clip(1.2 * estimate_noise(gray), 3, 25))
    return cv2.fastNlMeansDenoising(gray, None, strength, 7, 21)


def equalize(gray: Image) -> Image:
    return cv2.equalizeHist(gray)


def clahe(gray: Image) -> Image:
    """Equalise the histogram per tile, with limited amplification of noise."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def auto_gamma(gray: Image) -> Image:
    """Choose gamma so that the mean gray value moves to the middle."""
    mean = float(np.clip(gray.mean() / 255, 1 / 255, 254 / 255))
    gamma = float(np.clip(np.log(0.5) / np.log(mean), 0.3, 3.0))
    table = np.round(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
    return cv2.LUT(gray, table)


def stretch(gray: Image) -> Image:
    """Stretch linearly between the percentiles 2 and 98."""
    low, high = np.percentile(gray, (2, 98))
    if high - low < 1:
        return gray.copy()
    result = (gray.astype(np.float32) - low) * 255 / (high - low)
    return np.round(result.clip(0, 255)).astype(np.uint8)


# These names appear in the result files and in the report.
DENOISERS: dict[str, Filter] = {
    "none": np.copy,
    "gaussian": gaussian,
    "median": median,
    "bilateral": bilateral,
    "nlm": non_local_means,
}
CONTRASTS: dict[str, Filter] = {
    "none": np.copy,
    "equalize": equalize,
    "clahe": clahe,
    "gamma": auto_gamma,
    "stretch": stretch,
}


def preprocess(gray: Image, denoiser: str = "nlm", contrast: str = "clahe") -> Image:
    """Reduce noise first: raising the contrast first would amplify the noise."""
    return CONTRASTS[contrast](DENOISERS[denoiser](gray))

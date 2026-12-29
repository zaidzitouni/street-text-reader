"""Measures of image quality, with and without a clean reference image."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from street_text_reader.types import Image


def psnr(reference: Image, image: Image) -> float:
    """Peak signal-to-noise ratio in dB; higher is better."""
    difference = reference.astype(np.float64) - image.astype(np.float64)
    error = float(np.mean(difference**2))
    return float("inf") if error == 0 else float(10 * np.log10(255**2 / error))


def ssim(reference: Image, image: Image) -> float:
    """Structural similarity (Wang et al., 2004); 1 means identical."""

    def smooth(values: np.ndarray) -> np.ndarray:
        return gaussian_filter(values, 1.5)

    x, y = reference.astype(np.float64), image.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mean_x, mean_y = smooth(x), smooth(y)
    var_x, var_y = smooth(x * x) - mean_x**2, smooth(y * y) - mean_y**2
    covariance = smooth(x * y) - mean_x * mean_y
    above = (2 * mean_x * mean_y + c1) * (2 * covariance + c2)
    below = (mean_x**2 + mean_y**2 + c1) * (var_x + var_y + c2)
    return float(np.mean(above / below))


def rms_contrast(gray: Image) -> float:
    return float((gray / 255).std())


def gray_histogram(gray: Image) -> np.ndarray:
    """Number of pixels for each of the 256 gray values."""
    return np.histogram(gray, bins=256, range=(0, 256))[0]


def entropy(gray: Image) -> float:
    """Information of the histogram in bits."""
    counts = gray_histogram(gray)
    share = counts[counts > 0] / gray.size
    return float(-(share * np.log2(share)).sum())


def sharpness(gray: Image) -> float:
    """Variance of the Laplacian; blurred images have low values."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def add_gaussian_noise(gray: Image, sigma: float, rng: np.random.Generator) -> Image:
    noisy = gray + rng.normal(0, sigma, gray.shape)
    return np.round(noisy.clip(0, 255)).astype(np.uint8)


def add_salt_and_pepper(gray: Image, share: float, rng: np.random.Generator) -> Image:
    draw, result = rng.random(gray.shape), gray.copy()
    result[draw < share / 2] = 0
    result[draw > 1 - share / 2] = 255
    return result

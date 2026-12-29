"""Statistics for scores that were measured on the same photos."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import wilcoxon

EQUAL = 1e-9


def median_interval(
    values: ArrayLike, draws: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95 % interval of the median: draw the photos again with replacement."""
    data = np.asarray(values)
    rng = np.random.default_rng(seed)
    medians = np.median(rng.choice(data, size=(draws, data.size)), axis=1)
    low, high = np.percentile(medians, (2.5, 97.5))
    return float(low), float(high)


@dataclass(frozen=True)
class Comparison:
    better: int
    equal: int
    worse: int
    p_value: float


def compare(values: ArrayLike, reference: ArrayLike) -> Comparison:
    """Compare photo by photo, with Wilcoxon's signed-rank test."""
    difference = np.asarray(values) - np.asarray(reference)
    better = int((difference > EQUAL).sum())
    worse = int((difference < -EQUAL).sum())
    p = 1.0
    if better or worse:
        p = float(wilcoxon(difference, zero_method="zsplit").pvalue)
    return Comparison(better, difference.size - better - worse, worse, p)

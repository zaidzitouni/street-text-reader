"""Score table that all experiments share."""

import csv
import logging
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np

from street_text_reader import plots
from street_text_reader.evaluation import METRICS, Scores

logger = logging.getLogger(__name__)

TITLES = {
    "word_f1": "Median word F1",
    "word_precision": "Median word precision",
    "word_recall": "Median word recall",
    "cer": "Median CER",
}


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def one_line(text: str) -> str:
    return " ".join(text.split())


class ScoreTable:
    """Collects scores per configuration and summarises them."""

    def __init__(self) -> None:
        self._scores: defaultdict[str, list[Scores]] = defaultdict(list)

    def add(self, name: str, scores: Scores) -> None:
        self._scores[name].append(scores)

    def values(self, name: str, metric: str) -> list[float]:
        return [getattr(scores, metric) for scores in self._scores[name]]

    def ranking(self) -> list[str]:
        """Names of the configurations, best median F1 first."""
        return sorted(
            self._scores, key=lambda name: -np.median(self.values(name, "word_f1"))
        )

    def save(self, folder: Path, file_name: str, title: str) -> None:
        """Write means and medians, print a table and draw one chart per metric."""
        functions: tuple[Callable, ...] = (np.mean, np.median)
        header = [
            f"{metric}_{kind}" for metric in METRICS for kind in ("mean", "median")
        ]
        ranking = self.ranking()
        rows = [
            [name, len(self._scores[name])]
            + [f"{f(self.values(name, m)):.3f}" for m in METRICS for f in functions]
            for name in ranking
        ]
        write_csv(folder / file_name, ["configuration", "n", *header], rows)

        columns = "".join(f"{metric:>16}" for metric in METRICS)
        logger.info("\n%s (medians)\n%-26s%s", title, "configuration", columns)
        for name in ranking:
            medians = [np.median(self.values(name, metric)) for metric in METRICS]
            logger.info("%-26s%s", name, "".join(f"{v:16.3f}" for v in medians))
        for metric, label in TITLES.items():
            medians = {n: float(np.median(self.values(n, metric))) for n in ranking}
            path = folder / f"summary_{metric}.png"
            plots.bar_chart(medians, f"{title}: {label}", metric, path)

"""Combine the results of all experiments into tables, figures and macros.

The file names, labels and macro names in results/benchmark/ are used by the
report and the presentation in docs/. Do not rename them.
"""

import csv
import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from street_text_reader.evaluation import METRICS
from street_text_reader.statistics import Comparison, compare, median_interval

logger = logging.getLogger(__name__)

REFERENCE = "baseline:psm 11"
BASELINE, PREPROCESSING, BINARIZATION, LOCALIZATION = STEPS = (
    "1. baseline",
    "2. preprocessing",
    "3. binarization",
    "4. localization",
)
COLORS = dict(zip(STEPS, ("#8C8C8C", "#4C72B0", "#55A868", "#C44E52"), strict=True))

type Measured = dict[str, dict[str, float]]  # photo -> metric -> value


@dataclass(frozen=True)
class Summary:
    """One configuration, measured on the photos that all have in common."""

    configuration: str
    step: str
    n: int
    f1_median: float
    f1_low: float
    f1_high: float
    f1_mean: float
    precision_median: float
    precision_mean: float
    recall_median: float
    recall_mean: float
    cer_median: float
    wer_median: float
    comparison: Comparison | None

    @property
    def short_name(self) -> str:
        return self.configuration.split(":", 1)[1]


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return [row for row in csv.DictReader(file) if row.get("word_f1")]


def _all_rows(results: Path) -> Iterator[tuple[str, str, dict[str, str]]]:
    for row in _read(results / "baseline" / "baseline.csv"):
        yield f"baseline:psm {row['psm']}", BASELINE, row
    for row in _read(results / "preprocessing" / "ocr_preprocessing.csv"):
        name = f"preprocessing:{row['denoiser']}+{row['contrast']}"
        yield name, PREPROCESSING, row
    for row in _read(results / "binarization" / "binarization.csv"):
        yield f"binarization:{row['method']}", BINARIZATION, row
    for folder in sorted(results.glob("localization*")):
        for row in _read(folder / "localization.csv"):
            yield f"{folder.name}:{row['configuration']}", LOCALIZATION, row


def load(results: Path) -> tuple[dict[str, Measured], dict[str, str]]:
    """Scores and step of each configuration that has been measured."""
    data: dict[str, Measured] = {}
    steps = {}
    for name, step, row in _all_rows(results):
        scores = {metric: float(row[metric]) for metric in METRICS}
        data.setdefault(name, {})[row["image"]] = scores
        steps[name] = step
    return data, steps


def summarize(
    data: dict[str, Measured], steps: dict[str, str], photos: Sequence[str]
) -> list[Summary]:
    """Summaries of all configurations that were measured on all `photos`."""
    reference = [data[REFERENCE][photo]["word_f1"] for photo in photos]
    summaries = []
    for name, measured in data.items():
        if not measured.keys() >= set(photos):
            logger.warning("ignored, photos are missing: %s", name)
            continue
        columns = {m: [measured[photo][m] for photo in photos] for m in METRICS}
        f1 = columns["word_f1"]
        low, high = median_interval(f1)
        summary = Summary(
            configuration=name,
            step=steps[name],
            n=len(photos),
            f1_median=float(np.median(f1)),
            f1_low=low,
            f1_high=high,
            f1_mean=float(np.mean(f1)),
            precision_median=float(np.median(columns["word_precision"])),
            precision_mean=float(np.mean(columns["word_precision"])),
            recall_median=float(np.median(columns["word_recall"])),
            recall_mean=float(np.mean(columns["word_recall"])),
            cer_median=float(np.median(columns["cer"])),
            wer_median=float(np.median(columns["wer"])),
            comparison=None if name == REFERENCE else compare(f1, reference),
        )
        summaries.append(summary)
    return sorted(summaries, key=lambda s: (s.step, -s.f1_median, -s.f1_mean))


# --- LaTeX -------------------------------------------------------------------


def number(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def p_number(value: float) -> str:
    return r"$<$\,0.001" if value < 0.001 else number(value, 3)


def tex_name(name: str) -> str:
    return name.replace("_", r"\_").replace("+", " + ").replace(":", ": ")


def _table(rows: Sequence[Summary], caption: str, label: str) -> str:
    body = []
    for s in rows:
        interval = f"[{number(s.f1_low)}\\,; {number(s.f1_high)}]"
        cells = [tex_name(s.configuration), f"{number(s.f1_median)} {interval}"]
        cells += map(
            number, (s.f1_mean, s.precision_median, s.recall_median, s.cer_median)
        )
        if s.comparison is None:
            cells.append(r"\multicolumn{2}{c}{reference}")
        else:
            c = s.comparison
            cells += [f"{c.better}/{c.equal}/{c.worse}", p_number(c.p_value)]
        body.append(" & ".join(cells) + r" \\")
    head = r"Configuration & Median F1 [95\,\% CI] & Mean F1 & Median prec."
    head += r" & Median recall & Median CER & $+/=/-$ & $p$ \\"
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\small",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lccccccc}",
            r"\toprule",
            head,
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\end{table}",
            "",
        ]
    )


def _category_table(
    data: dict[str, Measured], photos: Sequence[str], final: str
) -> str:
    def line(title: str, members: Sequence[str]) -> str:
        cells = [title, str(len(members))]
        for metric in ("word_f1", "word_precision", "word_recall"):
            for name in (REFERENCE, final):
                median = np.median([data[name][photo][metric] for photo in members])
                cells.append(number(float(median)))
        return " & ".join(cells) + r" \\"

    categories = sorted({photo.split("_")[0] for photo in photos})
    body = [line(c, [p for p in photos if p.split("_")[0] == c]) for c in categories]
    head = r" & & \multicolumn{2}{c}{Median F1} & \multicolumn{2}{c}{Median precision}"
    caption = (
        "Baseline (Tesseract psm 11 on the unchanged photo) and final configuration "
    )
    caption += f"({tex_name(final)}), by category."
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lrcccccc}",
            r"\toprule",
            head + r" & \multicolumn{2}{c}{Median recall} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
            r"Category & $n$ & base & final & base & final & base & final \\",
            r"\midrule",
            *body,
            r"\midrule",
            line(r"\textbf{all}", photos),
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{caption}}}",
            r"\label{tab:categories}",
            r"\end{table}",
            "",
        ]
    )


def _macros(base: Summary, final: Summary, psm3: Summary | None) -> str:
    comparison = final.comparison or Comparison(0, final.n, 0, 1.0)
    factor = number(final.f1_median / base.f1_median, 0) if base.f1_median > 0 else "--"
    values = {
        "photoCount": str(base.n),
        "finalConfig": tex_name(final.configuration),
        "baseFMedian": number(base.f1_median, 3),
        "baseFMean": number(base.f1_mean, 3),
        "basePrecision": number(base.precision_median, 3),
        "baseRecall": number(base.recall_median, 3),
        "baseCER": number(base.cer_median),
        "finalFMedian": number(final.f1_median, 3),
        "finalFMean": number(final.f1_mean, 3),
        "finalFLow": number(final.f1_low),
        "finalFHigh": number(final.f1_high),
        "finalPrecision": number(final.precision_median, 3),
        "finalRecall": number(final.recall_median, 3),
        "finalCER": number(final.cer_median),
        "finalBetter": str(comparison.better),
        "finalEqual": str(comparison.equal),
        "finalWorse": str(comparison.worse),
        "finalP": p_number(comparison.p_value),
        "factorF": factor,
    }
    if psm3:
        values["basePsmThreeFMedian"] = number(psm3.f1_median, 3)
    lines = [rf"\newcommand{{\{name}}}{{{value}}}" for name, value in values.items()]
    return "\n".join(
        ["% Created by `street-text-reader report`: do not edit", *lines, ""]
    )


# --- Figures -----------------------------------------------------------------


def _save(figure: Figure, path: Path) -> None:
    figure.tight_layout()
    for suffix in (".pdf", ".png"):
        figure.savefig(path.with_suffix(suffix), dpi=160)


def _progress_figure(rows: Sequence[Summary], path: Path) -> None:
    figure = Figure(figsize=(7.5, 3.6))
    ax = figure.subplots()
    for i, s in enumerate(rows):
        error = [[s.f1_median - s.f1_low], [s.f1_high - s.f1_median]]
        ax.bar(i, s.f1_median, color=COLORS[s.step], width=0.65)
        ax.errorbar(i, s.f1_median, yerr=error, color="black", capsize=4, lw=1)
        text = f"{s.f1_median:.2f}"
        ax.text(i, s.f1_high + 0.01, text, ha="center", fontsize=8)
    labels = [f"{s.step.split('. ')[1]}\n{s.short_name}" for s in rows]
    ax.set_xticks(range(len(rows)), labels, fontsize=7.5)
    ax.set_ylabel("Median word F1")
    ax.set_title("Median F1 by step (bars: 95 % bootstrap interval)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    _save(figure, path)


def _trade_off_figure(rows: Sequence[Summary], final: str, path: Path) -> None:
    figure = Figure(figsize=(5.5, 4.2))
    ax = figure.subplots()
    for step in STEPS:
        members = [s for s in rows if s.step == step]
        if members:
            x = [s.recall_mean for s in members]
            y = [s.precision_mean for s in members]
            ax.scatter(x, y, s=40, label=step, color=COLORS[step], edgecolor="white")
    for s in rows:
        if s.step == BASELINE or s.configuration == final:
            point = (s.recall_mean, s.precision_mean)
            ax.annotate(
                s.short_name,
                point,
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=7,
            )
    ax.set_xlim(0, max(0.5, *(s.recall_mean + 0.05 for s in rows)))
    ax.set_ylim(0, max(0.5, *(s.precision_mean + 0.05 for s in rows)))
    ax.set_xlabel("Mean word recall")
    ax.set_ylabel("Mean word precision")
    ax.set_title("Precision and recall", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    _save(figure, path)


# --- Entry point -------------------------------------------------------------


def _flat(summary: Summary) -> dict[str, object]:
    row = asdict(summary)
    comparison = row.pop("comparison") or {}
    names = ("better", "equal", "worse", "p_value")
    return row | {name: comparison.get(name, "") for name in names}


def _write_overview(rows: Sequence[Summary], path: Path) -> None:
    flat = [_flat(s) for s in rows]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(flat[0]))
        writer.writeheader()
        for row in flat:
            writer.writerow(
                {k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()}
            )


def run(results: Path, output: Path, final: str) -> list[Summary]:
    """Write everything into `output`. Raises ValueError if results are missing."""
    data, steps = load(results)
    for name in (REFERENCE, final):
        if name not in data:
            found = ", ".join(data) or "no results"
            raise ValueError(f"Results not found: {name} (available: {found})")
    photos = sorted(data[REFERENCE].keys() & data[final].keys())
    if not photos:
        raise ValueError(f"No photo in common for {REFERENCE} and {final}")
    rows = summarize(data, steps, photos)
    by_name = {s.configuration: s for s in rows}
    by_step = {step: [s for s in rows if s.step == step] for step in STEPS}

    best = [by_step[step][0] for step in (PREPROCESSING, BINARIZATION) if by_step[step]]
    baselines = sorted(
        by_step[BASELINE], key=lambda s: int(s.configuration.split()[-1])
    )
    progress = [*baselines, *best, by_name[final]]
    n = f"({len(photos)} photos)"
    caption = (
        f"Progress from the baseline to the final configuration {n}. "
        "Steps 2 and 3 show the best configuration of the step. "
        "$+/=/-$: photos with a better, equal or worse F1 than the baseline "
        "psm 11; $p$: paired signed-rank test of Wilcoxon."
    )
    files = {
        "table_main.tex": _table(progress, caption, "tab:main"),
        "table_localization.tex": _table(
            by_step[LOCALIZATION],
            f"Variants of localization and binarization by region {n}.",
            "tab:localization",
        ),
        "table_categories.tex": _category_table(data, photos, final),
        "numbers.tex": _macros(
            by_name[REFERENCE], by_name[final], by_name.get("baseline:psm 3")
        ),
    }
    for name, step in (
        ("preprocessing", PREPROCESSING),
        ("binarization", BINARIZATION),
    ):
        if by_step[step]:
            caption = f"Results of the step {name} {n}."
            table = _table(by_step[step], caption, f"tab:{name}")
            files[f"table_{name}.tex"] = table

    output.mkdir(parents=True, exist_ok=True)
    for file_name, content in files.items():
        (output / file_name).write_text(content, encoding="utf-8")
    _write_overview(rows, output / "benchmark_full.csv")
    _progress_figure(progress, output / "progress")
    _trade_off_figure(rows, final, output / "precision_recall")
    summary = {"photos": photos, "final": final}
    summary["configurations"] = [_flat(s) for s in rows]
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    (output / "summary.json").write_text(text, encoding="utf-8")
    return rows

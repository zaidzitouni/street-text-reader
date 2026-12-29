"""Command line."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import cv2
import pytesseract

from street_text_reader.acquisition import EXTENSIONS, list_images
from street_text_reader.binarization import METHODS
from street_text_reader.dataset import create_missing_texts, load_samples
from street_text_reader.detection import CHANNELS, DETECTORS, MAX_REGIONS, MIN_HEIGHT
from street_text_reader.pipeline import Settings, read_photo
from street_text_reader.preprocessing import CONTRASTS, DENOISERS
from street_text_reader.presentation import as_console_text, save_reading_card
from street_text_reader.recognition import (
    MIN_CONFIDENCE,
    NO_BINARIZATION,
    limit_tesseract_threads,
)

logger = logging.getLogger("street-text-reader")

IMAGES, TEXTS, RESULTS = Path("data/images"), Path("data/ground_truth"), Path("results")
REGION_METHODS = (NO_BINARIZATION, *METHODS)


def _find_images(source: Path) -> list[Path]:
    if source.is_dir():
        images = list_images(source)
    elif source.is_file() and source.suffix.lower() in EXTENSIONS:
        images = [source]
    else:
        images = []
    if not images:
        raise ValueError(f"No photo found: {source}")
    return images


def _settings(args: argparse.Namespace) -> Settings:
    return Settings(
        channels=tuple(args.channels),
        language=args.language,
        min_confidence=args.confidence,
        min_height=args.min_height,
        max_regions=args.max_regions or None,
    )


def _read(args: argparse.Namespace) -> int:
    images = _find_images(args.source)
    if args.card and len(images) > 1:
        raise ValueError("--card expects a single photo; use --output")
    base = args.source if args.source.is_dir() else args.source.parent
    settings = _settings(args)
    failures = 0
    for image in images:
        try:
            result = read_photo(image, settings)
        except (OSError, ValueError, cv2.error) as error:
            logger.error("%s: %s", image, error)
            failures += 1
            continue
        if len(images) > 1:
            print(f"\n{image.name}")
        print(as_console_text(result.lines), flush=True)
        logger.debug("%s: %.1f s", image.name, result.seconds)
        if args.card:
            args.card.parent.mkdir(parents=True, exist_ok=True)
            save_reading_card(result.color, result.lines, args.card)
        if args.output:
            # Keep the subfolders: two folders may contain the same file name.
            target = args.output / image.relative_to(base).with_suffix(".txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(result.text + "\n", encoding="utf-8")
            card = target.with_name(f"{image.stem}_card.png")
            save_reading_card(result.color, result.lines, card)
    return 1 if failures else 0


def _baseline(args: argparse.Namespace) -> int:
    from street_text_reader.experiments import baseline

    samples = load_samples(args.images, args.texts, args.max_images)
    baseline.run(samples, args.output, args.language)
    return 0


def _preprocessing(args: argparse.Namespace) -> int:
    from street_text_reader.experiments import preprocessing

    samples = load_samples(args.images, args.texts, args.max_images)
    preprocessing.run(samples, args.output, args.language, args.ocr)
    return 0


def _binarization(args: argparse.Namespace) -> int:
    from street_text_reader.experiments import binarization

    samples = load_samples(args.images, args.texts, args.max_images)
    options = (args.ocr, args.sweep, args.denoiser, args.contrast)
    binarization.run(samples, args.output, args.language, *options)
    return 0


def _localization(args: argparse.Namespace) -> int:
    from street_text_reader.experiments import localization

    samples = load_samples(args.images, args.texts, args.max_images)
    detectors, methods = args.detectors, args.binarizations
    localization.run(samples, args.output, detectors, methods, _settings(args))
    return 0


def _report(args: argparse.Namespace) -> int:
    from street_text_reader.experiments import report

    for s in report.run(args.results, args.output, args.final):
        interval = f"[{s.f1_low:.2f}; {s.f1_high:.2f}]"
        print(f"{s.configuration:34} median F1 {s.f1_median:.3f} {interval}")
    return 0


def _texts(args: argparse.Namespace) -> int:
    created = create_missing_texts(args.images, args.texts)
    print(f"{len(created)} file(s) created in {args.texts}")
    return 0


def _download(args: argparse.Namespace) -> int:
    try:
        from street_text_reader import commons
    except ModuleNotFoundError:
        raise ValueError("The download needs: uv sync --extra download") from None

    if args.category:
        requests = [(args.folder, "category", args.category)]
    elif args.search:
        requests = [(args.folder, "search", args.search)]
    else:
        requests = commons.PRESET
    saved = sum(commons.download(args.images, *r, args.max) for r in requests)
    print(f"{saved} photo(s) downloaded")
    return 0


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _add_reading_options(parser: argparse.ArgumentParser) -> None:
    add = parser.add_argument
    add("--channels", nargs="+", default=[], choices=list(CHANNELS))
    add("--language", default="fra+eng", help="Tesseract languages, e.g. fra+eng+ara")
    add("--confidence", type=float, default=MIN_CONFIDENCE, help="0 to 100, per word")
    add(
        "--min-height", type=float, default=MIN_HEIGHT, help="share of the image height"
    )
    add("--max-regions", type=int, default=MAX_REGIONS, help="0 = no limit")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="street-text-reader")
    parser.description = "Read text in street photos for people with low vision."
    parser.add_argument("-v", "--verbose", action="store_true")
    commands = parser.add_subparsers(required=True, metavar="command")

    read = commands.add_parser("read", help="read a photo or a folder")
    read.add_argument("source", type=Path)
    read.add_argument("--card", type=Path, help="reading card as PNG (one photo)")
    read.add_argument("--output", type=Path, help="folder: a text and a card per photo")
    _add_reading_options(read)
    read.set_defaults(run=_read)

    def experiment(name: str, run, folder: str, text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text)
        command.add_argument("--images", type=Path, default=IMAGES)
        command.add_argument("--texts", type=Path, default=TEXTS)
        command.add_argument("--output", type=Path, default=RESULTS / folder)
        command.add_argument("--max-images", type=_positive)
        command.set_defaults(run=run)
        return command

    command = experiment("baseline", _baseline, "baseline", "step 1: unchanged photo")
    command.add_argument("--language", default="fra+eng")

    text = "step 2: noise and contrast"
    command = experiment("preprocess", _preprocessing, "preprocessing", text)
    command.add_argument("--language", default="fra+eng")
    command.add_argument("--ocr", action="store_true", help="also measure the OCR")

    text = "step 3: binarization"
    command = experiment("binarize", _binarization, "binarization", text)
    command.add_argument("--language", default="fra+eng")
    command.add_argument("--ocr", action="store_true", help="also measure the OCR")
    command.add_argument("--sweep", action="store_true", help="window and k of Sauvola")
    command.add_argument("--denoiser", default="nlm", choices=list(DENOISERS))
    command.add_argument("--contrast", default="clahe", choices=list(CONTRASTS))

    text = "step 4: localization"
    command = experiment("localize", _localization, "localization", text)
    command.add_argument(
        "--detectors", nargs="+", choices=list(DETECTORS), default=list(DETECTORS)
    )
    command.add_argument(
        "--binarizations",
        nargs="+",
        choices=REGION_METHODS,
        default=["none", "otsu", "sauvola"],
    )
    _add_reading_options(command)

    report = commands.add_parser("report", help="tables, figures and statistics")
    report.add_argument("--results", type=Path, default=RESULTS)
    report.add_argument("--output", type=Path, default=RESULTS / "benchmark")
    report.add_argument("--final", default="localization:mser+otsu")
    report.set_defaults(run=_report)

    texts = commands.add_parser("create-texts", help="create missing reference files")
    texts.add_argument("--images", type=Path, default=IMAGES)
    texts.add_argument("--texts", type=Path, default=TEXTS)
    texts.set_defaults(run=_texts)

    download = commands.add_parser("download", help="photos from Wikimedia Commons")
    download.add_argument("--images", type=Path, default=IMAGES)
    source = download.add_mutually_exclusive_group(required=True)
    source.add_argument("--preset", action="store_true")
    source.add_argument("--category")
    source.add_argument("--search")
    download.add_argument("--folder", default="other")
    download.add_argument("--max", type=_positive, default=15)
    download.set_defaults(run=_download)
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(arguments)
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logger.setLevel(level)
    limit_tesseract_threads()
    try:
        return args.run(args)
    except pytesseract.TesseractNotFoundError:
        logger.error("Tesseract is not installed (see README).")
    except pytesseract.TesseractError as error:
        logger.error("Tesseract: %s", error)
    except (OSError, ValueError) as error:
        logger.error("Error: %s", error)
    except KeyboardInterrupt:
        return 130
    return 2

import csv
from pathlib import Path

import cv2
import pytest

from street_text_reader import cli, commons, recognition
from street_text_reader.dataset import create_missing_texts, load_samples
from street_text_reader.evaluation import METRICS
from street_text_reader.experiments import report
from street_text_reader.presentation import as_console_text, delivered_lines
from street_text_reader.recognition import Reading, prepare_region
from street_text_reader.types import Box, Image

BOX = Box(0, 0, 10, 10)


def reading(text: str, image: Image) -> Reading:
    return Reading(BOX, text, 90, image)


def save(path: Path, image: Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cv2.imencode(".png", image)[1].tobytes())


@pytest.fixture
def fake_tesseract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recognition, "read_line", lambda *_: ("RUE LAGRANGE", 95.0))


def test_delivered_lines_are_useful_and_unique(dark_sign: Image) -> None:
    texts = ["RUE", "SS L'", "rue", "", "7"]
    lines = delivered_lines([reading(text, dark_sign) for text in texts])
    assert as_console_text(lines) == "1. RUE\n2. 7"
    assert as_console_text([]) == "No readable text found."


def test_prepared_region_has_dark_text(light_sign: Image) -> None:
    prepared = prepare_region(light_sign, Box(60, 160, 560, 65), "otsu")
    assert 0.02 < (prepared == 0).mean() < 0.5
    assert (prepared[0] == 255).all()


def test_folder_with_a_broken_and_two_equal_names(
    tmp_path: Path, dark_sign: Image, fake_tesseract: None, capsys
) -> None:
    source, output = tmp_path / "in", tmp_path / "out"
    save(source / "a" / "photo.png", dark_sign)
    save(source / "b" / "photo.png", dark_sign)
    (source / "broken.png").write_text("no image", encoding="utf-8")
    assert cli.main(["read", str(source), "--output", str(output)]) == 1
    assert "1. RUE LAGRANGE" in capsys.readouterr().out
    for folder in ("a", "b"):
        text = (output / folder / "photo.txt").read_text(encoding="utf-8")
        assert text == "RUE LAGRANGE\n"
        assert (output / folder / "photo_card.png").stat().st_size > 0


def test_missing_input_gives_exit_status_2(tmp_path: Path) -> None:
    assert cli.main(["read", str(tmp_path / "missing.jpg")]) == 2


@pytest.mark.tesseract
def test_a_clean_sign_is_read(tmp_path: Path, light_sign: Image, capsys) -> None:
    save(tmp_path / "sign.png", light_sign)
    assert cli.main(["read", str(tmp_path / "sign.png")]) == 0
    assert "RUE LAGRANGE" in capsys.readouterr().out


def test_dataset(tmp_path: Path, dark_sign: Image) -> None:
    images, texts = tmp_path / "images", tmp_path / "texts"
    for name in ("plaques_001", "plaques_002"):
        save(images / f"{name}.png", dark_sign)
    texts.mkdir()
    (texts / "plaques_001.txt").write_text("RUE\n", encoding="utf-8")
    assert [file.stem for file in create_missing_texts(images, texts)] == [
        "plaques_002"
    ]
    samples = load_samples(images, texts)
    assert [(s.category, s.reference) for s in samples] == [("plaques", "RUE")]


def test_new_photos_never_overwrite_old_ones(tmp_path: Path) -> None:
    for number in (3, 5, 10):
        (tmp_path / f"numbers_{number:03d}.jpg").touch()
    assert commons.next_number(tmp_path) == 11


@pytest.mark.parametrize(
    ("licence", "accepted"),
    [
        ("CC BY-SA 4.0", True),
        ("CC0", True),
        ("Public domain", True),
        ("CC BY-NC 2.0", False),
        ("CC BY-ND 4.0", False),
        ("GFDL", False),
        ("", False),
    ],
)
def test_licences(licence: str, accepted: bool) -> None:
    assert commons.is_free_licence(licence) is accepted


def test_source_list_has_the_columns_of_the_downloader() -> None:
    sources = Path(__file__).parents[1] / "data" / "SOURCES.csv"
    with sources.open(encoding="utf-8", newline="") as file:
        assert next(csv.reader(file)) == commons.COLUMNS
    assert "File:Gobelins street sign (27899672703).jpg" in commons.known_titles(
        sources
    )


def test_authors_have_one_line() -> None:
    assert commons.plain_text("<b>A</b>\nPhoto&amp;Co\n") == "A Photo&Co"


def test_report(tmp_path: Path) -> None:
    def write(path: Path, extra: dict[str, str], f1: list[float]) -> None:
        path.parent.mkdir(parents=True)
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, ["image", *extra, *METRICS])
            writer.writeheader()
            for i, value in enumerate(f1):
                scores = dict.fromkeys(METRICS, value)
                writer.writerow({"image": f"plaques_{i}.jpg", **extra, **scores})

    write(tmp_path / "baseline" / "baseline.csv", {"psm": "11"}, [0.1, 0, 0.2])
    write(
        tmp_path / "localization" / "localization.csv",
        {"configuration": "mser+otsu"},
        [0.5, 0, 0.6],
    )
    write(
        tmp_path / "preprocessing" / "ocr_preprocessing.csv",
        {"denoiser": "nlm", "contrast": "clahe"},
        [0.1, 0.1, 0.1],
    )
    write(tmp_path / "binarization" / "binarization.csv", {"method": "otsu"}, [0, 0, 1])
    output = tmp_path / "benchmark"
    rows = report.run(tmp_path, output, "localization:mser+otsu")
    comparison = rows[-1].comparison
    assert comparison is not None
    assert (comparison.better, comparison.equal, comparison.worse) == (2, 1, 0)
    macros = (output / "numbers.tex").read_text(encoding="utf-8")
    assert r"\newcommand{\finalFMedian}{0.500}" in macros
    assert (output / "progress.pdf").exists()
    main_table = (output / "table_main.tex").read_text(encoding="utf-8")
    assert "preprocessing: nlm + clahe" in main_table
    assert "binarization: otsu" in main_table
    with pytest.raises(ValueError, match="not found"):
        report.run(tmp_path, output, "localization:union")

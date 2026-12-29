# Street Text Reader

Read the text in street photos for people with low vision.

A photo of a street plaque, road sign, house number or shop sign goes in. The text comes out
in an accessible form. Python, OpenCV, SciPy, Matplotlib and Tesseract.

```bash
uv run street-text-reader read photo.jpg --card card.png
```

## Results (50 annotated photos, Tesseract 5.3.4)

| | Tesseract on the unchanged photo (psm 11) | Final configuration (MSER + Otsu) |
|---|---|---|
| Median word F1 | 0.018 | 0.422 (95 % interval: 0.17 to 0.57) |
| Median precision | 0.009 | 0.500 |
| Median recall | 0.140 | 0.400 |
| Photos better / equal / worse | | 31 / 13 / 6 (Wilcoxon p < 0.001) |

**Read these numbers with care.** The settings and the configuration were chosen on the same
50 photos, so the score on new photos will probably be lower. 15 photos have an F1 of zero.
35 of the 50 photos show plaques; the other categories (3 to 7 photos) are too small for a
conclusion.

The text can be wrong. Do not rely on it for a decision about safety.

## Installation

### Option A: uv

```bash
sudo apt install tesseract-ocr tesseract-ocr-fra tesseract-ocr-ara   # Ubuntu, WSL
uv sync
```

macOS: `brew install tesseract tesseract-lang`. Windows: the UB Mannheim installer, then add
`tesseract.exe` to the PATH. Python 3.12 or newer.

OpenCV 5.0 is excluded, because its MSER detector finds no region at all. OpenCV 5.1 finds the
same regions as 4.14 on all 50 photos.

### Option B: Docker

```bash
docker compose build
docker compose run --rm ocr read data/images/signs/signs_006.jpg --card results/card.png
```

`data/` is mounted read-only and `results/` is writable, so output must go into `results/`. If
your user id is not 1000, run `export UID GID=$(id -g)` first. For a photo in another folder:
`docker compose run --rm -v ~/photos:/photos ocr read /photos/street.jpg`.

## Use

```bash
uv run street-text-reader read photo.jpg                              # text in the terminal
uv run street-text-reader read photo.jpg --card card.png              # and a reading card
uv run street-text-reader read data/images --output results/readings  # a text and a card per photo
uv run street-text-reader read --help
```

If a coloured or engraved text is not found, try `--channels b_lab clahe`. This helps with
single photos, but makes the result worse on average and doubles the time. The default
languages of Tesseract are French and English (`--language fra+eng`). Exit status: 0 if
everything was read, 1 if a photo of a folder is unreadable, 2 for a wrong call.

The terminal output is plain text without frames or forced capitals, for screen readers. The
reading card shows the text in yellow on black (contrast 16.6:1).

### Repeat the evaluation

| Step | Command (`uv run street-text-reader ...`) |
|---|---|
| Baseline | `baseline` |
| Preprocessing | `preprocess --ocr` |
| Binarization | `binarize --ocr` |
| Localization | `localize` |
| Tables and figures | `report` |
| New photos | `uv sync --extra download`, then `download --search "street name plate" --folder plaques` |
| Empty reference files | `create-texts` |

`report` writes LaTeX tables, figures and macros to `results/benchmark/`. This folder is part of
the repository, because the report and the presentation in `docs/` need it:

```bash
uv run python docs/make_figures.py                      # figures from single photos
cd docs/report && latexmk -pdf report.tex               # or: docker compose run --rm docs
```

Tesseract in the Docker image (Debian) and on your computer can have different versions and
give slightly different scores. Compare only results of the same environment.

### Measures

- **CER / WER:** Levenshtein distance in characters / words, divided by the length of the
  reference. Can be greater than 1.
- **Precision, recall and F1 of the words**, whatever their order.
- Before the comparison: lower case, one Unicode form, no punctuation around words. Accents
  count. The evaluation uses the text that the user receives.

## Structure

```
src/street_text_reader/
  acquisition.py     1. load, common size
  preprocessing.py   2. noise, contrast
  binarization.py    3. global and local thresholds, polarity
  detection.py       4. localization: MSER, morphology, check
  recognition.py     5. Tesseract, region by region
  presentation.py    6. final filter, text, reading card
  pipeline.py        all steps together
  evaluation.py, statistics.py, image_metrics.py   measures
  dataset.py, commons.py                           data
  experiments/       the four comparisons and the report
  cli.py             command line
tests/               uv run pytest
docs/                report, presentation, make_figures.py
data/
  images/                    50 photos
  ground_truth/              corrected reference texts
  ground_truth_original/     the texts as typed by hand
  GROUND_TRUTH_REVIEW.csv    every correction and addition, with the reason
  SOURCES.csv                author and licence of each photo
```

Check: `uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest`

## Known Limits

Arabic and Chinese script, engraved or calligraphic letters, neon signs, tilted text, text below about
8 px, and single-digit numbers (a line needs at least two characters). Ten references
contain Arabic or Chinese; with `fra+eng`, these words always count as missed.

## Data and Licences

The code is under the MIT License (see `LICENSE`). The photos are not; they keep their own licences:

Photos from Wikimedia Commons: CC0, public domain, CC BY or CC BY-SA. `data/SOURCES.csv` names
the author, licence and page of each photo. Derived images stay under these licences. The
texts in `data/ground_truth/` keep the language of the signs. They contain all signage that can be
read without zooming; vehicles, stickers and hidden signs are left out.

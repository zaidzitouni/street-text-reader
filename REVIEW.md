# Code Review and Rewrite

Checked on 2026-12-29 with Python 3.14.6, OpenCV 4.14.0 and Tesseract 5.3.4.

The project was called `malvoyants`; since version 1.1.0 it is `street-text-reader`. Findings 1
to 8 compare the old code with version 1.0.0 and use the reference texts of that time.

## Is the new code equivalent?

The published scores were reproduced with the old code first (F1 0.281, recall 0.400,
32/14/4). Then old and new functions were compared on all 50 photos: the boxes of both
detectors and the prepared regions are identical, apart from the bug fix in finding 3.

## Findings that change results

| # | Old behaviour | Effect | Now |
|---|---|---|---|
| 1 | The benchmark scored the text **before** the final filter of the application | The README described a text that no user receives. Median F1 0.287 instead of 0.422, mean precision 0.32 instead of 0.43 | Pipeline and benchmark use the same final step |
| 2 | Words such as `-`, `&` and `/` counted in the reference, but the OCR step always removed them. `(1768` and `1768` were different | 13 of 326 words could never be found | Punctuation around words is ignored; accents still count |
| 3 | The loop that joins letters stopped too early when a small object stood before a taller letter | Boxes changed in 11 photos, the score in one (better) | Fixed, with a test |
| 4 | The downloader numbered files by **counting** them | After photos were deleted, a new download **overwrote** existing ones (`numbers`: 3 files, next name `004`, then `005`, which exists) | Number after the highest one |
| 5 | The downloader did not remember photos of earlier runs | Duplicates | Titles are read from `SOURCES.csv` |
| 6 | One unreadable photo stopped a whole folder; equal names in two subfolders overwrote each other; the option for the card was overwritten for each photo | Lost results | Error per photo, subfolders kept, clear message |
| 7 | The noise estimate included the image border | Slightly wrong strength of the NLM filter in step 2 | Interior only |
| 8 | Two rows of `SOURCES.csv` belonged to photos that are not in the repository, one of them broken | Wrong licence list | Removed |

## Accessibility

The terminal output had lines of `═` and forced capitals. Screen readers may read such lines
aloud and spell capitals letter by letter. The output is now plain text. This was not tested
with a screen reader.

## Structure

- Installable package with one command instead of seven scripts with `sys.path` changes.
- Ruff, ty (type hints everywhere), 69 tests, a GitHub workflow. Before: none.
- `requests` only for the downloader. Jupyter removed: there was no notebook.
- The same 10 lines for finding the textured window existed three times; now once.
- Regions are read in parallel. Ten photos on two processor cores: 1.84 s before, 1.10 s now
  per photo.
- OpenCV: the limit `<5` became `!=5.0.*`. In 5.0.0 MSER finds nothing, 5.1.0 gives identical
  boxes on all 50 photos. `uv.lock` stays at 4.14.

## Everything in English

Commands, options, messages, the reading card, result files, figures, LaTeX tables, photo
categories, report and presentation are in English. Only the texts on the signs and the titles
and authors in `SOURCES.csv` keep their language. Photos: `affiches` became `storefronts`,
`numeros` became `numbers`, `panneaux` became `signs`. Old folders in `results/` cannot be mixed
with new ones.

## Ground truth

23 corrections in 19 of 50 files, all compared with the photo: wrong characters (`F0` for
`FD`, one digit of a fax number), missing accents, one missing word, and one spelling for
`Arrt`, which had five. Every change is in `data/GROUND_TRUTH_REVIEW.csv`; your originals are in
`data/ground_truth_original/`.

**The influence is small:** the median F1 stays at 0.287 with the old and the corrected texts;
the mean changes from 0.330 to 0.334.

**Additions in version 1.1.0:** the rule of the report was applied to all photos: every sign that
can be read without zooming when the photo fills a Full HD screen. 10 photos received missing
signs, 6 cases were left out with a reason (stickers, a signature, tiny or cut-off text). The
references have 367 words instead of 323. The median F1 of the final configuration stays at
0.422; its median precision rises from 0.450 to 0.500.

**Still open:** the Tifinagh line on `plaques_036`. Please add it if you can read it reliably.

## Do filters and thresholds help on the whole photo?

All steps were calculated again on the 50 photos (Sauvola's parameter sweep only on one). On the
whole photo, the best noise filter with contrast reaches a median F1 of 0.042 (bilateral +
CLAHE), and no threshold is better than 0.017. The unchanged photo has 0.018. Finding the text
first gives 0.422, so this is the step that matters. This confirms your earlier conclusion.

## Corrections in the report and the presentation

They were translated, and every number was calculated again. These statements changed:

- The caption of the detection figure had left and right the wrong way round.
- The figure showed the evaluation before the last filter; it now follows the user's text.
- MSER against morphology: 18 photos better, 8 worse (before: 28 and 10).
- The union of both detectors now has the highest median F1 (0.436), but is not better photo by
  photo (11 to 10, p = 0.90) and reads 26 instead of 17 regions. MSER stays the choice.
- The colour and CLAHE channels were tested on all 50 photos for the first time. They **lower**
  the median F1 from 0.422 to 0.333. The old text expected a gain, from a test on 13 photos.
- The failures were diagnosed again with crops by hand. `plaques_033` is no longer one of them,
  because its sign is now in the reference; `numbers_003` and `plaques_042` are new.
- The report now says that the score is optimistic, because it was tuned on the same photos.
- Computing times come from my computer with two processor cores, not from yours.

Not repeated, taken over from your text: the comparison on six images (0.59 and 0.40), the six
polarity tests and the synthetic test images.

## Limits of the evaluation

- Settings and final configuration were chosen on the same 50 photos that measure them. The
  score is therefore too optimistic. A fair number needs new photos that are used only once.
- MSER + Otsu and MSER without binarization are not distinguishable: 0.422 [0.17; 0.57] and
  0.400 [0.17; 0.50].
- 35 of 50 photos are street plates, many of the same Paris type.
- The final filter raises precision and costs a little recall (mean 0.401 to 0.382).
- 15 photos have an F1 of zero.

## Weaknesses of the method, not changed

- A line needs two letters, so single-digit house numbers are never found.
- A letter may cover at most 1 % of the image. The smaller copies of the image do not help,
  because this limit shrinks with them. Very large letters are missed.
- The Arabic stop sign `plaques_032` is not read, even with `--language fra+eng+ara`. The old
  README suggested that this works if the region is given; the detector does not find it.

## Not tested

- The Docker image: Docker does not run in my workspace. Please run `docker compose build`.
- The GitHub workflow and the downloader against the real service.
- `latexmk` directly in `docs/`: my LaTeX program may only read the folder of the document. I
  compiled copies with adjusted paths, without errors.
- There is no licence file for the code. Choose one before others use the repository.

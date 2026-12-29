"""Step 6: give the text to the reader.

The console output is plain: no frames and no forced capitals, because screen
readers pronounce the first and may spell the second letter by letter. The
reading card shows the text very large, yellow on black (contrast 16.6:1).
"""

import textwrap
from collections.abc import Sequence
from pathlib import Path

import cv2
from matplotlib.figure import Figure

from street_text_reader.recognition import Reading
from street_text_reader.types import Box, Image

BACKGROUND = "#000000"
FOREGROUND = "#FFE600"
SECONDARY = "#FFFFFF"
MARK = (255, 230, 0)
FONT = "DejaVu Sans"
MAX_CARD_LINES = 8
NOTHING = "No readable text found."

type Line = tuple[str, Box]


def is_useful(text: str) -> bool:
    """Lines of one or two letters are nearly always edges or pictograms."""
    return any(len(word) >= 3 for word in text.split()) or any(
        character.isdigit() for character in text
    )


def delivered_lines(readings: Sequence[Reading]) -> list[Line]:
    """Lines for the user: useful ones, each text once, in reading order."""
    lines: dict[str, Line] = {}
    for reading in readings:
        if is_useful(reading.text):
            lines.setdefault(reading.text.lower(), (reading.text, reading.box))
    return list(lines.values())


def as_console_text(lines: Sequence[Line]) -> str:
    if not lines:
        return NOTHING
    return "\n".join(f"{i}. {text}" for i, (text, _) in enumerate(lines, 1))


def _marked_photo(color: Image, lines: Sequence[Line]) -> Image:
    photo = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    thickness = max(3, photo.shape[1] // 250)
    for i, (_, box) in enumerate(lines, 1):
        cv2.rectangle(photo, (box.x, box.y), (box.right, box.bottom), MARK, thickness)
        cv2.putText(
            photo,
            str(i),
            (box.x, max(thickness * 6, box.y - thickness * 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            thickness / 2.5,
            MARK,
            thickness,
            cv2.LINE_AA,
        )
    return photo


def save_reading_card(color: Image, lines: Sequence[Line], path: Path) -> None:
    """Large text on the left, the photo with numbered regions on the right."""
    shown, hidden = lines[:MAX_CARD_LINES], len(lines) - MAX_CARD_LINES
    figure = Figure(figsize=(16, 9), facecolor=BACKGROUND)
    left = figure.add_axes((0.02, 0.05, 0.56, 0.9))
    left.axis("off")

    def write(y: float, text: str, size: int, color: str = FOREGROUND) -> None:
        left.text(
            0,
            y,
            text,
            va="center",
            family=FONT,
            fontsize=size,
            fontweight="bold",
            color=color,
            parse_math=False,
        )

    if not shown:
        write(0.5, "No readable\ntext found", 54)
    step = 1 / max(1, len(shown) + (hidden > 0))
    size = 54 if len(shown) <= 4 else 44 if len(shown) <= 6 else 36
    for i, (text, _) in enumerate(shown):
        wrapped = textwrap.fill(text, 18)
        write(1 - (i + 0.5) * step, f"{i + 1}  {wrapped}", size)
    if hidden > 0:
        write(0.5 * step, f"+ {hidden} more line(s)", 22, SECONDARY)

    right = figure.add_axes((0.6, 0.1, 0.38, 0.8))
    right.imshow(_marked_photo(color, shown))
    right.axis("off")
    right.set_title("Regions read", color=SECONDARY, fontsize=20)
    figure.savefig(path, dpi=80, facecolor=BACKGROUND)

import cv2
import numpy as np
import pytest

from street_text_reader.detection import (
    detect_text,
    group_letters,
    merge_boxes,
    reading_order,
    split_lines,
)
from street_text_reader.types import Box


def test_box_geometry() -> None:
    a, b = Box(0, 0, 10, 10), Box(5, 0, 10, 10)
    assert a.iou(b) == pytest.approx(50 / 150)
    assert a.share_inside(b) == pytest.approx(0.5)
    assert Box(2, 2, 10, 20).grow(0.5, (25, 100)) == Box(0, 0, 22, 25)


def test_merge_keeps_the_largest_box() -> None:
    line, letter, other = Box(0, 0, 100, 20), Box(10, 2, 10, 16), Box(0, 50, 30, 20)
    assert merge_boxes([letter, other, line]) == [line, other]


def test_reading_order_follows_rows() -> None:
    a, b, c = Box(0, 3, 40, 20), Box(100, 0, 40, 20), Box(0, 60, 40, 20)
    assert reading_order([c, b, a]) == [a, b, c]


def test_letters_of_one_line_are_joined() -> None:
    letters = [Box(0, 0, 10, 20), Box(15, 0, 10, 20), Box(30, 1, 10, 20)]
    far_away = Box(300, 0, 10, 20)
    assert group_letters([*letters, far_away]) == [Box(0, 0, 40, 21)]


def test_a_taller_neighbour_is_found_behind_a_smaller_object() -> None:
    # The dot is too far for the first letter, the tall letter behind it is not.
    first, dot, tall = Box(0, 10, 10, 20), Box(36, 10, 2, 4), Box(38, 2, 15, 28)
    assert group_letters([first, dot, tall]) == [Box(0, 2, 53, 28)]


@pytest.mark.parametrize("detector", ["mser", "morphology", "union"])
@pytest.mark.parametrize("sign", ["dark_sign", "light_sign"])
def test_text_is_found(
    detector: str, sign: str, request: pytest.FixtureRequest
) -> None:
    image = request.getfixturevalue(sign)
    boxes = detect_text(image, detector).boxes
    covered = np.zeros((400, 900), dtype=bool)
    for box in boxes:  # one box for the line, or one for each word
        covered[box.y : box.bottom, box.x : box.right] = True
    ink = np.abs(image.astype(int) - int(image[0, 0])) > 100
    assert covered[ink].mean() > 0.9


def test_no_text_in_a_flat_image() -> None:
    assert detect_text(np.full((400, 600), 128, dtype=np.uint8)).boxes == []


def test_number_of_regions_is_limited() -> None:
    image = np.full((900, 700), 235, dtype=np.uint8)
    for y in range(80, 900, 100):
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(image, "RUE NECKER", (40, y), font, 1.5, (20,), 4)
    assert len(detect_text(image).boxes) > 3
    assert len(detect_text(image, max_regions=3).boxes) == 3


def test_split_lines_finds_two_lines_inside_a_frame() -> None:
    image = np.full((200, 400), 235, dtype=np.uint8)
    for y in (75, 155):
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(image, "RANDAN", (60, y), font, 1.8, (20,), 5)
    cv2.rectangle(image, (3, 3), (396, 196), (20,), 3)
    lines = split_lines(image, Box(0, 0, 400, 200))
    assert len(lines) == 2
    assert lines[0].bottom < lines[1].y

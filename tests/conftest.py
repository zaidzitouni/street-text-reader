import cv2
import numpy as np
import pytest

from street_text_reader.types import Image


def draw_sign(text: str, light_on_dark: bool = False) -> Image:
    """A gray sign with one line of text."""
    ground, ink = (30, 235) if light_on_dark else (235, 30)
    image = np.full((400, 900), ground, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, text, (60, 220), font, 2.5, (ink,), 8, cv2.LINE_AA)
    return image


@pytest.fixture
def dark_sign() -> Image:
    return draw_sign("RUE LAGRANGE")


@pytest.fixture
def light_sign() -> Image:
    return draw_sign("RUE LAGRANGE", light_on_dark=True)

import numpy as np
import pytest

from street_text_reader import binarization
from street_text_reader.types import Image


def test_polarity(dark_sign: Image, light_sign: Image) -> None:
    assert not binarization.is_light_on_dark(dark_sign)
    assert binarization.is_light_on_dark(light_sign)


@pytest.mark.parametrize("method", binarization.METHODS)
def test_result_has_only_black_and_white(method: str, dark_sign: Image) -> None:
    result = binarization.binarize(dark_sign, method)
    assert result.shape == dark_sign.shape
    assert set(np.unique(result)) == {0, 255}


def test_otsu_separates_two_gray_values() -> None:
    image = np.array([[10, 10, 200], [10, 200, 200]], dtype=np.uint8)
    expected = [[0, 0, 255], [0, 255, 255]]
    assert binarization.otsu(image).tolist() == expected


def test_sauvola_keeps_a_flat_ground_white() -> None:
    rng = np.random.default_rng(0)
    wall = rng.normal(150, 3, (100, 100)).clip(0, 255).astype(np.uint8)
    assert (binarization.sauvola(wall) == 0).mean() == 0
    assert (binarization.niblack(wall) == 0).mean() > 0.3


def test_remove_non_text_keeps_letters_and_drops_frame_and_grain() -> None:
    image = np.full((200, 400), 255, dtype=np.uint8)
    image[5:195, 5:8] = image[5:195, 392:395] = 0
    image[5:8, 5:395] = image[192:195, 5:395] = 0  # frame
    image[80:120, 100:115] = 0  # letter
    image[50, 200] = 0  # grain
    result = binarization.remove_non_text(image)
    # The 2x2 opening moves the text by one pixel.
    assert (result[81:121, 101:116] == 0).all()
    assert (result == 0).sum() == 40 * 15

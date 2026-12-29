import pytest

from street_text_reader.evaluation import evaluate, levenshtein, words


@pytest.mark.parametrize(
    ("a", "b", "distance"),
    [("", "", 0), ("abc", "", 3), ("chat", "chats", 1), ("kitten", "sitting", 3)],
)
def test_levenshtein(a: str, b: str, distance: int) -> None:
    assert levenshtein(a, b) == levenshtein(b, a) == distance


def test_words_ignore_punctuation_but_keep_accents() -> None:
    assert words("(1768 - 1814) & D’Arcole, Café") == [
        "1768",
        "1814",
        "d'arcole",
        "café",
    ]


def test_words_treat_both_unicode_forms_as_equal() -> None:
    assert words("CAFE\u0301") == words("CAFÉ")


def test_scores_of_a_partly_correct_text() -> None:
    scores = evaluate("RUE DU PRÉVÔT", "RUE PREVOT")
    assert scores.word_precision == pytest.approx(1 / 2)
    assert scores.word_recall == pytest.approx(1 / 3)
    assert scores.word_f1 == pytest.approx(0.4)
    assert scores.wer == pytest.approx(2 / 3)


def test_order_matters_only_for_the_error_rates() -> None:
    scores = evaluate("GANNAT VICHY", "VICHY GANNAT")
    assert scores.word_f1 == 1
    assert scores.wer == 1


def test_repeated_words_are_counted() -> None:
    assert evaluate("RUE A RUE B", "RUE").word_recall == pytest.approx(1 / 4)


def test_nothing_read() -> None:
    scores = evaluate("RUE", "")
    assert (scores.cer, scores.word_f1, scores.word_recall) == (1, 0, 0)

"""Scores for a text that was read, compared with the text on the sign.

Before the comparison, both texts are brought to one form: lower case, one
form of accents and apostrophes, no punctuation around words. Words without
any letter or digit do not count, because the pipeline never returns them.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import astuple, dataclass, fields

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'"})
_AROUND_WORD = re.compile(r"^[\W_]+|[\W_]+$")


@dataclass(frozen=True)
class Scores:
    """The names are the columns of the result files."""

    cer: float
    wer: float
    word_precision: float
    word_recall: float
    word_f1: float

    def formatted(self) -> list[str]:
        return [f"{value:.3f}" for value in astuple(self)]


METRICS = tuple(f.name for f in fields(Scores))


def words(text: str) -> list[str]:
    """Split a text into comparable words."""
    text = unicodedata.normalize("NFKC", text).translate(_APOSTROPHES).lower()
    stripped = (_AROUND_WORD.sub("", word) for word in text.split())
    return [word for word in stripped if word]


def levenshtein[T](a: Sequence[T], b: Sequence[T]) -> int:
    """Smallest number of insertions, deletions and substitutions."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, 1):
        current = [i]
        for j, item_b in enumerate(b, 1):
            substitution = previous[j - 1] + (item_a != item_b)
            current.append(min(previous[j] + 1, current[j - 1] + 1, substitution))
        previous = current
    return previous[-1]


def _error_rate(reference: Sequence[str], found: Sequence[str]) -> float:
    if not reference:
        return 1.0 if found else 0.0
    return levenshtein(reference, found) / len(reference)


def evaluate(reference: str, found: str) -> Scores:
    """Error rates (order matters) and word scores (order does not matter)."""
    expected, read = words(reference), words(found)
    common = (Counter(expected) & Counter(read)).total()
    precision = common / len(read) if read else float(not expected)
    recall = common / len(expected) if expected else 1.0
    f1 = 2 * precision * recall / (precision + recall) if common else 0.0
    if not expected and not read:
        f1 = 1.0
    cer = _error_rate(" ".join(expected), " ".join(read))
    return Scores(cer, _error_rate(expected, read), precision, recall, f1)

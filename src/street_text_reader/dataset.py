"""The photos with their hand-written texts."""

from dataclasses import dataclass
from pathlib import Path

from street_text_reader.acquisition import list_images


@dataclass(frozen=True)
class Sample:
    image: Path
    reference: str

    @property
    def category(self) -> str:
        """`signs_004.jpg` belongs to the category `signs`."""
        return self.image.stem.split("_")[0]


def load_samples(images: Path, texts: Path, limit: int | None = None) -> list[Sample]:
    """Photos that have a text; raises ValueError if there are none."""
    samples = []
    for image in list_images(images):
        file = texts / f"{image.stem}.txt"
        reference = file.read_text(encoding="utf-8").strip() if file.is_file() else ""
        if reference:
            samples.append(Sample(image, reference))
    if not samples:
        raise ValueError(f"No photo with a reference text in {images}")
    return samples[:limit]


def create_missing_texts(images: Path, texts: Path) -> list[Path]:
    """Create an empty text file for each new photo; never overwrite one."""
    texts.mkdir(parents=True, exist_ok=True)
    created = []
    for image in list_images(images):
        file = texts / f"{image.stem}.txt"
        if not file.exists():
            file.touch()
            created.append(file)
    return created

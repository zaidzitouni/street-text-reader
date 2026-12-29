"""Types shared by all steps."""

from __future__ import annotations

from typing import NamedTuple

from cv2.typing import MatLike

# Array of uint8: (height, width) in gray, (height, width, 3) in BGR colour.
type Image = MatLike


class Box(NamedTuple):
    """Rectangle in pixels; (x, y) is the top left corner."""

    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @property
    def center_y(self) -> float:
        return self.y + self.height / 2

    def crop(self, image: Image) -> Image:
        return image[self.y : self.bottom, self.x : self.right]

    def intersection(self, other: Box) -> int:
        width = min(self.right, other.right) - max(self.x, other.x)
        height = min(self.bottom, other.bottom) - max(self.y, other.y)
        return max(0, width) * max(0, height)

    def iou(self, other: Box) -> float:
        """Intersection over union: 1 for equal boxes, 0 for separate ones."""
        shared = self.intersection(other)
        union = self.area + other.area - shared
        return shared / union if union else 0.0

    def share_inside(self, other: Box) -> float:
        """Part of this box that lies inside `other`."""
        return self.intersection(other) / self.area if self.area else 0.0

    def grow(self, margin: float, shape: tuple[int, ...]) -> Box:
        """Add a margin (fraction of the height) without leaving the image."""
        pixels = int(margin * self.height)
        x, y = max(0, self.x - pixels), max(0, self.y - pixels)
        right = min(shape[1], self.right + pixels)
        bottom = min(shape[0], self.bottom + pixels)
        return Box(x, y, right - x, bottom - y)

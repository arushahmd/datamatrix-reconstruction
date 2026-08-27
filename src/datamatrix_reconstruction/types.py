"""Small, dependency-free data structures for future image-processing stages."""

from dataclasses import dataclass
from math import isfinite
from typing import TypeAlias

Coordinate: TypeAlias = int | float


def _validate_integer(name: str, value: int, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _validate_coordinate(name: str, value: Coordinate) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True, slots=True)
class Point:
    """A finite two-dimensional point."""

    x: Coordinate
    y: Coordinate

    def __post_init__(self) -> None:
        _validate_coordinate("x", self.x)
        _validate_coordinate("y", self.y)


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """An axis-aligned pixel box with exclusive right and bottom bounds."""

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        _validate_integer("x", self.x, minimum=0)
        _validate_integer("y", self.y, minimum=0)
        _validate_integer("width", self.width, minimum=1)
        _validate_integer("height", self.height, minimum=1)

    @property
    def right(self) -> int:
        """Return the exclusive horizontal bound."""
        return self.x + self.width

    @property
    def bottom(self) -> int:
        """Return the exclusive vertical bound."""
        return self.y + self.height

    @property
    def area(self) -> int:
        """Return the box area in pixels."""
        return self.width * self.height


@dataclass(frozen=True, slots=True)
class ImageShape:
    """The positive height and width of a two-dimensional image."""

    height: int
    width: int

    def __post_init__(self) -> None:
        _validate_integer("height", self.height, minimum=1)
        _validate_integer("width", self.width, minimum=1)

    @property
    def area(self) -> int:
        """Return the number of spatial pixels."""
        return self.height * self.width

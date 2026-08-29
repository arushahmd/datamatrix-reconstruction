from dataclasses import FrozenInstanceError

import pytest

import datamatrix_reconstruction as package
from datamatrix_reconstruction import BoundingBox, ImageShape, Point


def test_package_imports_with_expected_public_api() -> None:
    assert package.__version__ == "0.1.0"
    assert package.__all__ == (
        "BoundingBox",
        "ImageShape",
        "Point",
        "RecoveryConfig",
        "RecoveryError",
        "RecoveryResult",
        "__version__",
        "recover_rectified",
        "recover_with_known_corners",
    )


def test_bounding_box_exposes_exclusive_bounds_and_area() -> None:
    box = BoundingBox(x=4, y=7, width=10, height=6)

    assert box.right == 14
    assert box.bottom == 13
    assert box.area == 60


def test_bounding_box_is_immutable() -> None:
    box = BoundingBox(x=0, y=0, width=1, height=1)

    with pytest.raises(FrozenInstanceError):
        box.width = 2  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field", "value"),
    (("x", -1), ("y", -1), ("width", 0), ("height", 0)),
)
def test_bounding_box_rejects_invalid_ranges(field: str, value: int) -> None:
    values = {"x": 0, "y": 0, "width": 1, "height": 1}
    values[field] = value

    with pytest.raises(ValueError):
        BoundingBox(**values)


@pytest.mark.parametrize("value", (True, 1.5, "1"))
def test_bounding_box_rejects_non_integer_dimensions(value: object) -> None:
    with pytest.raises(TypeError):
        BoundingBox(x=0, y=0, width=value, height=1)  # type: ignore[arg-type]


def test_point_accepts_finite_coordinates() -> None:
    assert Point(x=-1.5, y=2) == Point(x=-1.5, y=2)


@pytest.mark.parametrize("value", (float("inf"), float("-inf"), float("nan")))
def test_point_rejects_non_finite_coordinates(value: float) -> None:
    with pytest.raises(ValueError):
        Point(x=value, y=0)


@pytest.mark.parametrize("value", (True, "0"))
def test_point_rejects_non_numeric_coordinates(value: object) -> None:
    with pytest.raises(TypeError):
        Point(x=value, y=0)  # type: ignore[arg-type]


def test_image_shape_exposes_area() -> None:
    assert ImageShape(height=12, width=8).area == 96


@pytest.mark.parametrize(
    ("height", "width"),
    ((0, 1), (1, 0), (-1, 1), (1, -1)),
)
def test_image_shape_rejects_non_positive_dimensions(height: int, width: int) -> None:
    with pytest.raises(ValueError):
        ImageShape(height=height, width=width)

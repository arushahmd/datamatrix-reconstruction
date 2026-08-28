"""Known-transform geometry for deterministic synthetic experiments.

Corners use the canonical order top-left, top-right, bottom-right, bottom-left.
This module applies explicit transforms and rectifies images only when ground-
truth corners are supplied; it does not locate DataMatrix symbols or corners.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from math import atan2, ceil, floor, isfinite, sqrt
from typing import TypeAlias, cast

import cv2
import numpy as np
import numpy.typing as npt

from ._images import ImageArray, validated_grayscale_copy
from .types import Coordinate, ImageShape, Point

AffineMatrix: TypeAlias = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
]
HomographyMatrix: TypeAlias = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]
PointInput: TypeAlias = Point | tuple[Coordinate, Coordinate]
TransformMatrix: TypeAlias = AffineMatrix | HomographyMatrix

MAX_NORMALIZED_DISPLACEMENT = 0.45
_GEOMETRY_EPSILON = 1e-9

__all__ = (
    "MAX_NORMALIZED_DISPLACEMENT",
    "AffineMatrix",
    "GeometricTransformResult",
    "HomographyMatrix",
    "InterpolationMode",
    "NormalizedCornerDisplacements",
    "OrderedCorners",
    "PerspectiveDistortionConfig",
    "PerspectiveTransform",
    "RectificationResult",
    "RotationTransform",
    "TransformMatrix",
    "apply_perspective_distortion",
    "corner_rmse",
    "order_corners",
    "rectify_perspective",
    "rotate_image",
    "transform_points",
)


class InterpolationMode(StrEnum):
    """Explicit interpolation choices for geometry operations."""

    LINEAR = "linear"
    NEAREST = "nearest"

    @property
    def cv2_flag(self) -> int:
        """Return the corresponding OpenCV interpolation flag."""
        if self is InterpolationMode.LINEAR:
            return cv2.INTER_LINEAR
        return cv2.INTER_NEAREST


def _finite_float(name: str, value: Coordinate) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    normalized = float(value)
    if not isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def _validate_fill_value(fill_value: int) -> None:
    if isinstance(fill_value, bool) or not isinstance(fill_value, int):
        raise TypeError("fill_value must be an integer")
    if not 0 <= fill_value <= 255:
        raise ValueError("fill_value must be between 0 and 255")


def _validate_interpolation(interpolation: InterpolationMode) -> None:
    if not isinstance(interpolation, InterpolationMode):
        raise TypeError("interpolation must be an InterpolationMode")


def _signed_area(points: Sequence[Point]) -> float:
    return 0.5 * sum(
        float(current.x) * float(following.y) - float(following.x) * float(current.y)
        for current, following in zip(points, (*points[1:], points[0]), strict=True)
    )


def _cross(origin: Point, first: Point, second: Point) -> float:
    return (float(first.x) - float(origin.x)) * (float(second.y) - float(origin.y)) - (
        float(first.y) - float(origin.y)
    ) * (float(second.x) - float(origin.x))


def _geometry_tolerance(points: Sequence[Point]) -> float:
    x_values = [float(point.x) for point in points]
    y_values = [float(point.y) for point in points]
    extent = max(max(x_values) - min(x_values), max(y_values) - min(y_values), 1.0)
    return _GEOMETRY_EPSILON * extent * extent


@dataclass(frozen=True, slots=True)
class OrderedCorners:
    """A convex quadrilateral in TL, TR, BR, BL correspondence order."""

    top_left: Point
    top_right: Point
    bottom_right: Point
    bottom_left: Point

    def __post_init__(self) -> None:
        points = self.as_tuple()
        if any(not isinstance(point, Point) for point in points):
            raise TypeError("corners must contain only Point values")
        coordinates = {(float(point.x), float(point.y)) for point in points}
        if len(coordinates) != 4:
            raise ValueError("corners must be four distinct points")
        tolerance = _geometry_tolerance(points)
        crosses = tuple(
            _cross(points[index], points[(index + 1) % 4], points[(index + 2) % 4])
            for index in range(4)
        )
        if any(value <= tolerance for value in crosses):
            raise ValueError(
                "corners must form a non-degenerate convex quadrilateral "
                "in TL, TR, BR, BL order"
            )
        if _signed_area(points) <= tolerance:
            raise ValueError("corner quadrilateral must have positive area")

    def __iter__(self) -> Iterator[Point]:
        return iter(self.as_tuple())

    def as_tuple(self) -> tuple[Point, Point, Point, Point]:
        """Return corners in canonical correspondence order."""
        return (
            self.top_left,
            self.top_right,
            self.bottom_right,
            self.bottom_left,
        )

    def as_array(
        self,
        *,
        dtype: npt.DTypeLike = np.float64,
    ) -> npt.NDArray[np.floating[object]]:
        """Return a new 4x2 numeric array in canonical order."""
        return np.asarray(
            [(float(point.x), float(point.y)) for point in self],
            dtype=dtype,
        )

    @property
    def area(self) -> float:
        """Return quadrilateral area in square pixels."""
        return _signed_area(self.as_tuple())


def _coerce_point(value: PointInput) -> Point:
    if isinstance(value, Point):
        return Point(float(value.x), float(value.y))
    if not isinstance(value, tuple):
        raise TypeError("each corner must be a Point or coordinate tuple")
    if len(value) != 2:
        raise ValueError("coordinate tuples must contain exactly two values")
    return Point(
        _finite_float("corner x", value[0]),
        _finite_float("corner y", value[1]),
    )


def order_corners(points: Sequence[PointInput]) -> OrderedCorners:
    """Order four convex points as top-left, top-right, bottom-right, bottom-left.

    The points are sorted around their centroid, oriented clockwise in image
    coordinates, and rotated to begin at the minimum ``x + y`` corner. Ties are
    resolved by ``y`` then ``x`` for deterministic diamond-shaped inputs.
    """
    if not isinstance(points, Sequence) or isinstance(points, (str, bytes)):
        raise TypeError("points must be a sequence of four points")
    if len(points) != 4:
        raise ValueError("exactly four points are required")
    normalized = tuple(_coerce_point(point) for point in points)
    if len({(point.x, point.y) for point in normalized}) != 4:
        raise ValueError("corners must be four distinct points")

    centroid_x = sum(float(point.x) for point in normalized) / 4.0
    centroid_y = sum(float(point.y) for point in normalized) / 4.0
    cyclic = sorted(
        normalized,
        key=lambda point: atan2(
            float(point.y) - centroid_y,
            float(point.x) - centroid_x,
        ),
    )
    if _signed_area(cyclic) < 0:
        cyclic.reverse()
    start = min(
        range(4),
        key=lambda index: (
            float(cyclic[index].x) + float(cyclic[index].y),
            float(cyclic[index].y),
            float(cyclic[index].x),
        ),
    )
    ordered = (*cyclic[start:], *cyclic[:start])
    return OrderedCorners(*ordered)


@dataclass(frozen=True, slots=True)
class NormalizedCornerDisplacements:
    """Normalized ``(dx, dy)`` offsets in canonical corner order."""

    top_left: Point
    top_right: Point
    bottom_right: Point
    bottom_left: Point

    def __post_init__(self) -> None:
        for name, displacement in zip(
            ("top_left", "top_right", "bottom_right", "bottom_left"),
            self.as_tuple(),
            strict=True,
        ):
            if not isinstance(displacement, Point):
                raise TypeError(f"{name} displacement must be a Point")
            if (
                abs(float(displacement.x)) > MAX_NORMALIZED_DISPLACEMENT
                or abs(float(displacement.y)) > MAX_NORMALIZED_DISPLACEMENT
            ):
                raise ValueError(
                    f"{name} displacement must stay within "
                    f"±{MAX_NORMALIZED_DISPLACEMENT}"
                )

    def as_tuple(self) -> tuple[Point, Point, Point, Point]:
        """Return normalized offsets in canonical order."""
        return (
            self.top_left,
            self.top_right,
            self.bottom_right,
            self.bottom_left,
        )


@dataclass(frozen=True, slots=True)
class PerspectiveDistortionConfig:
    """Controlled perspective offsets and explicit rasterization policy."""

    displacements: NormalizedCornerDisplacements
    interpolation: InterpolationMode
    fill_value: int = 255

    def __post_init__(self) -> None:
        if not isinstance(self.displacements, NormalizedCornerDisplacements):
            raise TypeError("displacements must be NormalizedCornerDisplacements")
        _validate_interpolation(self.interpolation)
        _validate_fill_value(self.fill_value)


def _validate_matrix(
    matrix: TransformMatrix | Sequence[Sequence[Coordinate]],
) -> npt.NDArray[np.float64]:
    try:
        normalized = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError("matrix must contain numeric values") from error
    if normalized.shape not in ((2, 3), (3, 3)):
        raise ValueError("matrix must have shape 2x3 or 3x3")
    if not np.isfinite(normalized).all():
        raise ValueError("matrix values must be finite")
    return normalized


def _affine_tuple(matrix: npt.NDArray[np.float64]) -> AffineMatrix:
    return cast(
        AffineMatrix,
        tuple(tuple(float(value) for value in row) for row in matrix),
    )


def _homography_tuple(matrix: npt.NDArray[np.float64]) -> HomographyMatrix:
    return cast(
        HomographyMatrix,
        tuple(tuple(float(value) for value in row) for row in matrix),
    )


def transform_points(
    points: Sequence[Point],
    matrix: TransformMatrix | Sequence[Sequence[Coordinate]],
) -> tuple[Point, ...]:
    """Transform finite points with an affine matrix or homography."""
    if not isinstance(points, Sequence) or isinstance(points, (str, bytes)):
        raise TypeError("points must be a non-empty sequence of Point values")
    if not points:
        raise ValueError("points must not be empty")
    if any(not isinstance(point, Point) for point in points):
        raise TypeError("points must contain only Point values")
    transform = _validate_matrix(matrix)
    coordinates = np.asarray(
        [(float(point.x), float(point.y), 1.0) for point in points],
        dtype=np.float64,
    )
    transformed = coordinates @ transform.T
    if transform.shape == (3, 3):
        denominators = transformed[:, 2]
        if np.any(np.abs(denominators) <= _GEOMETRY_EPSILON):
            raise ValueError("homography maps a point to infinity")
        transformed = transformed[:, :2] / denominators[:, np.newaxis]
    else:
        transformed = transformed[:, :2]
    if not np.isfinite(transformed).all():
        raise ValueError("transformed point coordinates must be finite")
    return tuple(Point(float(x), float(y)) for x, y in transformed)


def _transform_corners(
    corners: OrderedCorners,
    matrix: TransformMatrix,
) -> OrderedCorners:
    transformed = transform_points(corners.as_tuple(), matrix)
    return OrderedCorners(*transformed)


def _image_corners(shape: ImageShape) -> OrderedCorners:
    if shape.width < 2 or shape.height < 2:
        raise ValueError("geometry operations require image dimensions of at least 2x2")
    return OrderedCorners(
        top_left=Point(0.0, 0.0),
        top_right=Point(float(shape.width - 1), 0.0),
        bottom_right=Point(float(shape.width - 1), float(shape.height - 1)),
        bottom_left=Point(0.0, float(shape.height - 1)),
    )


def _shape_from_image(image: ImageArray) -> ImageShape:
    return ImageShape(height=int(image.shape[0]), width=int(image.shape[1]))


def _expanded_bounds(
    corners: OrderedCorners,
    *,
    include_shape: ImageShape | None = None,
) -> tuple[int, int, int, int]:
    x_values = [float(point.x) for point in corners]
    y_values = [float(point.y) for point in corners]
    if include_shape is not None:
        x_values.extend((0.0, float(include_shape.width - 1)))
        y_values.extend((0.0, float(include_shape.height - 1)))
    return (
        floor(min(x_values)),
        floor(min(y_values)),
        ceil(max(x_values)),
        ceil(max(y_values)),
    )


def _immutable_image_result(
    image: ImageArray,
) -> tuple[bytes, str]:
    pixel_bytes = np.ascontiguousarray(image).tobytes()
    return pixel_bytes, sha256(pixel_bytes).hexdigest()


@dataclass(frozen=True, slots=True)
class RotationTransform:
    """Exact affine rotation metadata and tracked corner correspondence."""

    angle_degrees: float
    expand_canvas: bool
    interpolation: InterpolationMode
    fill_value: int
    input_shape: ImageShape
    output_shape: ImageShape
    center: Point
    canvas_offset: Point
    matrix: AffineMatrix
    source_corners: OrderedCorners
    destination_corners: OrderedCorners


@dataclass(frozen=True, slots=True)
class PerspectiveTransform:
    """Exact perspective-distortion metadata for full-image corners."""

    config: PerspectiveDistortionConfig
    input_shape: ImageShape
    output_shape: ImageShape
    canvas_offset: Point
    source_corners: OrderedCorners
    destination_corners: OrderedCorners
    homography: HomographyMatrix


@dataclass(frozen=True, slots=True)
class GeometricTransformResult:
    """Immutable warped pixels and their affine or perspective transform."""

    transform: RotationTransform | PerspectiveTransform
    pixel_sha256: str
    _pixel_bytes: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.transform, (RotationTransform, PerspectiveTransform)):
            raise TypeError("transform must be rotation or perspective metadata")
        expected_length = self.transform.output_shape.area
        if not isinstance(self._pixel_bytes, bytes):
            raise TypeError("result pixels must be bytes")
        if len(self._pixel_bytes) != expected_length:
            raise ValueError("result pixel length does not match output shape")
        if sha256(self._pixel_bytes).hexdigest() != self.pixel_sha256:
            raise ValueError("result pixels do not match pixel_sha256")

    @property
    def image(self) -> ImageArray:
        """Return a read-only view of the transformed grayscale pixels."""
        pixels = np.frombuffer(self._pixel_bytes, dtype=np.uint8)
        shape = self.transform.output_shape
        return pixels.reshape((shape.height, shape.width))


@dataclass(frozen=True, slots=True)
class RectificationResult:
    """Immutable known-corner rectification and reprojection metadata."""

    source_corners: OrderedCorners
    destination_corners: OrderedCorners
    output_shape: ImageShape
    interpolation: InterpolationMode
    fill_value: int
    homography: HomographyMatrix
    corner_reprojection_rmse: float
    pixel_sha256: str
    _pixel_bytes: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.source_corners, OrderedCorners):
            raise TypeError("source_corners must be OrderedCorners")
        if not isinstance(self.destination_corners, OrderedCorners):
            raise TypeError("destination_corners must be OrderedCorners")
        if not isinstance(self.output_shape, ImageShape):
            raise TypeError("output_shape must be an ImageShape")
        _validate_interpolation(self.interpolation)
        _validate_fill_value(self.fill_value)
        error = _finite_float(
            "corner_reprojection_rmse",
            self.corner_reprojection_rmse,
        )
        if error < 0:
            raise ValueError("corner_reprojection_rmse must be non-negative")
        expected_length = self.output_shape.area
        if not isinstance(self._pixel_bytes, bytes):
            raise TypeError("rectified pixels must be bytes")
        if len(self._pixel_bytes) != expected_length:
            raise ValueError("rectified pixel length does not match output shape")
        if sha256(self._pixel_bytes).hexdigest() != self.pixel_sha256:
            raise ValueError("rectified pixels do not match pixel_sha256")
        object.__setattr__(self, "corner_reprojection_rmse", error)

    @property
    def image(self) -> ImageArray:
        """Return a read-only view of the rectified grayscale pixels."""
        pixels = np.frombuffer(self._pixel_bytes, dtype=np.uint8)
        return pixels.reshape((self.output_shape.height, self.output_shape.width))


def rotate_image(
    image: ImageArray,
    angle_degrees: Coordinate,
    *,
    interpolation: InterpolationMode,
    fill_value: int = 255,
    expand_canvas: bool = True,
    tracked_corners: OrderedCorners | None = None,
) -> GeometricTransformResult:
    """Rotate an image and tracked corners using the exact returned affine matrix.

    Positive angles are counter-clockwise in OpenCV image coordinates. Canvas
    expansion uses transformed pixel-center bounds to prevent corner clipping.
    """
    source = validated_grayscale_copy(image)
    angle = _finite_float("angle_degrees", angle_degrees)
    _validate_interpolation(interpolation)
    _validate_fill_value(fill_value)
    if not isinstance(expand_canvas, bool):
        raise TypeError("expand_canvas must be a boolean")
    input_shape = _shape_from_image(source)
    image_corners = _image_corners(input_shape)
    if tracked_corners is None:
        tracked = image_corners
    elif isinstance(tracked_corners, OrderedCorners):
        tracked = tracked_corners
    else:
        raise TypeError("tracked_corners must be OrderedCorners or None")

    center = Point((input_shape.width - 1) / 2.0, (input_shape.height - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(
        (float(center.x), float(center.y)),
        angle,
        1.0,
    ).astype(np.float64)
    canvas_offset = Point(0.0, 0.0)
    output_shape = input_shape
    if expand_canvas:
        raw_image_corners = _transform_corners(image_corners, _affine_tuple(matrix))
        minimum_x, minimum_y, maximum_x, maximum_y = _expanded_bounds(raw_image_corners)
        offset_x = 0.0 if minimum_x == 0 else -float(minimum_x)
        offset_y = 0.0 if minimum_y == 0 else -float(minimum_y)
        matrix[0, 2] += offset_x
        matrix[1, 2] += offset_y
        canvas_offset = Point(offset_x, offset_y)
        output_shape = ImageShape(
            height=maximum_y - minimum_y + 1,
            width=maximum_x - minimum_x + 1,
        )

    affine = _affine_tuple(matrix)
    destination_corners = _transform_corners(tracked, affine)
    warped = cv2.warpAffine(
        source,
        matrix,
        (output_shape.width, output_shape.height),
        flags=interpolation.cv2_flag,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill_value,
    )
    output = np.array(warped, dtype=np.uint8, copy=True, order="C")
    pixel_bytes, pixel_hash = _immutable_image_result(output)
    transform = RotationTransform(
        angle_degrees=angle,
        expand_canvas=expand_canvas,
        interpolation=interpolation,
        fill_value=fill_value,
        input_shape=input_shape,
        output_shape=output_shape,
        center=center,
        canvas_offset=canvas_offset,
        matrix=affine,
        source_corners=tracked,
        destination_corners=destination_corners,
    )
    return GeometricTransformResult(
        transform=transform,
        pixel_sha256=pixel_hash,
        _pixel_bytes=pixel_bytes,
    )


def _displaced_corners(
    source_corners: OrderedCorners,
    displacements: NormalizedCornerDisplacements,
    shape: ImageShape,
) -> OrderedCorners:
    x_scale = float(shape.width - 1)
    y_scale = float(shape.height - 1)
    displaced = tuple(
        Point(
            float(source.x) + float(offset.x) * x_scale,
            float(source.y) + float(offset.y) * y_scale,
        )
        for source, offset in zip(
            source_corners,
            displacements.as_tuple(),
            strict=True,
        )
    )
    return OrderedCorners(*displaced)


def apply_perspective_distortion(
    image: ImageArray,
    config: PerspectiveDistortionConfig,
) -> GeometricTransformResult:
    """Warp full-image corners using bounded normalized displacements.

    The output canvas includes both original canvas bounds and displaced corner
    bounds, then translates negative coordinates into the returned image.
    """
    source = validated_grayscale_copy(image)
    if not isinstance(config, PerspectiveDistortionConfig):
        raise TypeError("config must be a PerspectiveDistortionConfig")
    input_shape = _shape_from_image(source)
    source_corners = _image_corners(input_shape)
    raw_destination = _displaced_corners(
        source_corners,
        config.displacements,
        input_shape,
    )
    minimum_x, minimum_y, maximum_x, maximum_y = _expanded_bounds(
        raw_destination,
        include_shape=input_shape,
    )
    offset_x = 0.0 if minimum_x == 0 else -float(minimum_x)
    offset_y = 0.0 if minimum_y == 0 else -float(minimum_y)
    canvas_offset = Point(offset_x, offset_y)
    destination_corners = OrderedCorners(
        *tuple(
            Point(float(point.x) + offset_x, float(point.y) + offset_y)
            for point in raw_destination
        )
    )
    output_shape = ImageShape(
        height=maximum_y - minimum_y + 1,
        width=maximum_x - minimum_x + 1,
    )
    homography_array = cv2.getPerspectiveTransform(
        source_corners.as_array(dtype=np.float32),
        destination_corners.as_array(dtype=np.float32),
    ).astype(np.float64)
    homography = _homography_tuple(homography_array)
    warped = cv2.warpPerspective(
        source,
        homography_array,
        (output_shape.width, output_shape.height),
        flags=config.interpolation.cv2_flag,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=config.fill_value,
    )
    output = np.array(warped, dtype=np.uint8, copy=True, order="C")
    pixel_bytes, pixel_hash = _immutable_image_result(output)
    transform = PerspectiveTransform(
        config=config,
        input_shape=input_shape,
        output_shape=output_shape,
        canvas_offset=canvas_offset,
        source_corners=source_corners,
        destination_corners=destination_corners,
        homography=homography,
    )
    return GeometricTransformResult(
        transform=transform,
        pixel_sha256=pixel_hash,
        _pixel_bytes=pixel_bytes,
    )


def corner_rmse(expected: OrderedCorners, observed: OrderedCorners) -> float:
    """Return root-mean-square Euclidean corner error in pixels."""
    if not isinstance(expected, OrderedCorners) or not isinstance(
        observed,
        OrderedCorners,
    ):
        raise TypeError("expected and observed must be OrderedCorners")
    expected_array = expected.as_array(dtype=np.float64)
    observed_array = observed.as_array(dtype=np.float64)
    squared_distances = np.sum(np.square(expected_array - observed_array), axis=1)
    return float(sqrt(float(np.mean(squared_distances))))


def rectify_perspective(
    image: ImageArray,
    source_corners: OrderedCorners,
    output_shape: ImageShape,
    *,
    interpolation: InterpolationMode,
    fill_value: int = 255,
) -> RectificationResult:
    """Rectify an image from explicitly supplied ground-truth corners."""
    source = validated_grayscale_copy(image)
    if not isinstance(source_corners, OrderedCorners):
        raise TypeError("source_corners must be OrderedCorners")
    if not isinstance(output_shape, ImageShape):
        raise TypeError("output_shape must be an ImageShape")
    if output_shape.width < 2 or output_shape.height < 2:
        raise ValueError("rectified output dimensions must be at least 2x2")
    _validate_interpolation(interpolation)
    _validate_fill_value(fill_value)
    destination_corners = _image_corners(output_shape)
    homography_array = cv2.getPerspectiveTransform(
        source_corners.as_array(dtype=np.float32),
        destination_corners.as_array(dtype=np.float32),
    ).astype(np.float64)
    homography = _homography_tuple(homography_array)
    warped = cv2.warpPerspective(
        source,
        homography_array,
        (output_shape.width, output_shape.height),
        flags=interpolation.cv2_flag,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill_value,
    )
    output = np.array(warped, dtype=np.uint8, copy=True, order="C")
    reprojected = _transform_corners(source_corners, homography)
    reprojection_rmse = corner_rmse(destination_corners, reprojected)
    pixel_bytes, pixel_hash = _immutable_image_result(output)
    return RectificationResult(
        source_corners=source_corners,
        destination_corners=destination_corners,
        output_shape=output_shape,
        interpolation=interpolation,
        fill_value=fill_value,
        homography=homography,
        corner_reprojection_rmse=reprojection_rmse,
        pixel_sha256=pixel_hash,
        _pixel_bytes=pixel_bytes,
    )

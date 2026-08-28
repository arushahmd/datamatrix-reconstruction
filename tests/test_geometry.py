from __future__ import annotations

import json
import re
from collections.abc import Callable
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from datamatrix_reconstruction.geometry import (
    MAX_NORMALIZED_DISPLACEMENT,
    GeometricTransformResult,
    InterpolationMode,
    NormalizedCornerDisplacements,
    OrderedCorners,
    PerspectiveDistortionConfig,
    PerspectiveTransform,
    RectificationResult,
    RotationTransform,
    apply_perspective_distortion,
    corner_rmse,
    order_corners,
    rectify_perspective,
    rotate_image,
    transform_points,
)
from datamatrix_reconstruction.types import ImageShape, Point

ImageOperation = Callable[[npt.NDArray[np.uint8]], object]
SAMPLE_ROOT = Path(__file__).parents[1] / "data" / "sample"
GEOMETRIC_STEMS = (
    "portfolio-fixture-003-combined",
    "synthetic-dm-001-rotation-45",
    "synthetic-dm-002-perspective-skew",
)


def _binary_fixture(height: int = 32, width: int = 48) -> npt.NDArray[np.uint8]:
    image = np.full((height, width), 255, dtype=np.uint8)
    image[5:-5, 8:-8] = 0
    image[9:-9, 12:-12] = 255
    image[13:-13, 16:-16] = 0
    return image


def _grayscale_fixture(height: int = 32, width: int = 48) -> npt.NDArray[np.uint8]:
    rows, columns = np.indices((height, width))
    return ((rows * 5 + columns * 3) % 256).astype(np.uint8)


def _image_corners(image: npt.NDArray[np.uint8]) -> OrderedCorners:
    height, width = image.shape
    return OrderedCorners(
        Point(0, 0),
        Point(width - 1, 0),
        Point(width - 1, height - 1),
        Point(0, height - 1),
    )


def _perspective_config(
    interpolation: InterpolationMode = InterpolationMode.NEAREST,
) -> PerspectiveDistortionConfig:
    return PerspectiveDistortionConfig(
        displacements=NormalizedCornerDisplacements(
            top_left=Point(0.08, 0.10),
            top_right=Point(-0.06, 0.04),
            bottom_right=Point(-0.04, -0.08),
            bottom_left=Point(0.06, -0.03),
        ),
        interpolation=interpolation,
        fill_value=255,
    )


BASE_CORNERS = (
    Point(2, 3),
    Point(20, 4),
    Point(19, 15),
    Point(1, 14),
)


@pytest.mark.parametrize(
    "permuted",
    list(permutations(BASE_CORNERS)),
    ids=[f"permutation-{index:02d}" for index in range(24)],
)
def test_corner_permutations_resolve_to_canonical_order(
    permuted: tuple[Point, ...],
) -> None:
    assert order_corners(permuted).as_tuple() == BASE_CORNERS


def test_corner_ordering_accepts_coordinate_tuples() -> None:
    ordered = order_corners(((20, 4), (1, 14), (2, 3), (19, 15)))

    assert ordered == OrderedCorners(*BASE_CORNERS)


@pytest.mark.parametrize(
    "points",
    (
        (),
        ((0, 0), (1, 0), (1, 1)),
        ((0, 0), (1, 0), (2, 0), (2, 1), (0, 1)),
    ),
)
def test_corner_ordering_requires_exactly_four_points(
    points: tuple[object, ...],
) -> None:
    with pytest.raises(ValueError):
        order_corners(points)  # type: ignore[arg-type]


def test_corner_ordering_rejects_duplicates() -> None:
    with pytest.raises(ValueError):
        order_corners(((0, 0), (10, 0), (10, 10), (0, 0)))


@pytest.mark.parametrize("value", (float("nan"), float("inf"), float("-inf")))
def test_corner_ordering_rejects_non_finite_coordinates(value: float) -> None:
    with pytest.raises(ValueError):
        order_corners(((value, 0), (10, 0), (10, 10), (0, 10)))


@pytest.mark.parametrize(
    "points",
    (
        ((0, 0), (1, 0), (2, 0), (3, 0)),
        ((0, 0), (4, 0), (1, 1), (0, 4)),
        ((0, 0), (5, 0), (5, 0.00000000001), (0, 0.00000000001)),
    ),
)
def test_corner_ordering_rejects_degenerate_quadrilaterals(
    points: tuple[tuple[float, float], ...],
) -> None:
    with pytest.raises(ValueError):
        order_corners(points)


def test_ordered_corners_reject_self_crossing_correspondence() -> None:
    with pytest.raises(ValueError):
        OrderedCorners(Point(0, 0), Point(10, 10), Point(10, 0), Point(0, 10))


def test_ordered_corners_reports_area() -> None:
    corners = OrderedCorners(Point(0, 0), Point(10, 0), Point(10, 5), Point(0, 5))

    assert corners.area == pytest.approx(50.0)


PUBLIC_IMAGE_OPERATIONS: tuple[pytest.ParameterSet, ...] = (
    pytest.param(
        lambda image: rotate_image(
            image,
            20,
            interpolation=InterpolationMode.NEAREST,
        ),
        id="rotation",
    ),
    pytest.param(
        lambda image: apply_perspective_distortion(image, _perspective_config()),
        id="perspective",
    ),
    pytest.param(
        lambda image: rectify_perspective(
            image,
            _image_corners(image),
            ImageShape(height=image.shape[0], width=image.shape[1]),
            interpolation=InterpolationMode.NEAREST,
        ),
        id="rectification",
    ),
)


@pytest.mark.parametrize("operation", PUBLIC_IMAGE_OPERATIONS)
def test_geometry_operations_reject_non_uint8_dtype(operation: ImageOperation) -> None:
    with pytest.raises(TypeError):
        operation(np.zeros((8, 8), dtype=np.float32))  # type: ignore[arg-type]


@pytest.mark.parametrize("operation", PUBLIC_IMAGE_OPERATIONS)
@pytest.mark.parametrize(
    "image",
    (
        np.zeros(8, dtype=np.uint8),
        np.zeros((4, 4, 1), dtype=np.uint8),
        np.zeros((0, 8), dtype=np.uint8),
    ),
    ids=("one-dimensional", "three-dimensional", "empty"),
)
def test_geometry_operations_reject_invalid_dimensions(
    operation: ImageOperation,
    image: npt.NDArray[np.uint8],
) -> None:
    with pytest.raises(ValueError):
        operation(image)


@pytest.mark.parametrize("operation", PUBLIC_IMAGE_OPERATIONS)
def test_geometry_operations_do_not_mutate_input(operation: ImageOperation) -> None:
    image = _binary_fixture()
    original = image.copy()

    operation(image)

    assert np.array_equal(image, original)


@pytest.mark.parametrize("angle", (45, -45, 20, -20))
def test_rotation_scenarios_preserve_signed_angle(angle: int) -> None:
    result = rotate_image(
        _binary_fixture(),
        angle,
        interpolation=InterpolationMode.NEAREST,
    )

    assert isinstance(result.transform, RotationTransform)
    assert result.transform.angle_degrees == float(angle)
    assert result.image.ndim == 2
    assert result.image.dtype == np.uint8


def test_positive_and_negative_rotation_are_distinct() -> None:
    image = _binary_fixture()

    positive = rotate_image(image, 45, interpolation=InterpolationMode.NEAREST)
    negative = rotate_image(image, -45, interpolation=InterpolationMode.NEAREST)

    assert positive.transform.matrix != negative.transform.matrix
    assert positive.transform.destination_corners != (
        negative.transform.destination_corners
    )
    assert not np.array_equal(positive.image, negative.image)


def test_rotation_transforms_known_points_with_returned_matrix() -> None:
    tracked = OrderedCorners(
        Point(8, 6),
        Point(38, 6),
        Point(38, 24),
        Point(8, 24),
    )
    result = rotate_image(
        _binary_fixture(),
        20,
        interpolation=InterpolationMode.NEAREST,
        tracked_corners=tracked,
    )
    matrix = np.asarray(result.transform.matrix, dtype=np.float64)
    expected = []
    for point in tracked:
        vector = np.array([float(point.x), float(point.y), 1.0])
        x, y = matrix @ vector
        expected.append(Point(float(x), float(y)))

    assert (
        corner_rmse(
            result.transform.destination_corners,
            OrderedCorners(*expected),
        )
        < 1e-12
    )


def test_expanded_rotation_keeps_full_image_corners_inside_canvas() -> None:
    image = _binary_fixture(height=30, width=50)

    expanded = rotate_image(
        image,
        45,
        interpolation=InterpolationMode.NEAREST,
        expand_canvas=True,
    )
    clipped = rotate_image(
        image,
        45,
        interpolation=InterpolationMode.NEAREST,
        expand_canvas=False,
    )

    expanded_shape = expanded.transform.output_shape
    assert expanded_shape.width > image.shape[1]
    assert expanded_shape.height > image.shape[0]
    assert all(
        0 <= point.x <= expanded_shape.width - 1
        and 0 <= point.y <= expanded_shape.height - 1
        for point in expanded.transform.destination_corners
    )
    assert any(
        point.x < 0
        or point.x > clipped.transform.output_shape.width - 1
        or point.y < 0
        or point.y > clipped.transform.output_shape.height - 1
        for point in clipped.transform.destination_corners
    )


def test_rotation_is_deterministic() -> None:
    image = _grayscale_fixture()

    first = rotate_image(image, -20, interpolation=InterpolationMode.LINEAR)
    second = rotate_image(image, -20, interpolation=InterpolationMode.LINEAR)

    assert first == second
    assert first.image.tobytes() == second.image.tobytes()


def test_nearest_rotation_preserves_binary_values() -> None:
    result = rotate_image(
        _binary_fixture(),
        20,
        interpolation=InterpolationMode.NEAREST,
    )

    assert set(np.unique(result.image)).issubset({0, 255})


def test_linear_rotation_retains_uint8_grayscale() -> None:
    result = rotate_image(
        _grayscale_fixture(),
        20,
        interpolation=InterpolationMode.LINEAR,
    )

    assert result.image.dtype == np.uint8
    assert len(np.unique(result.image)) > 2


@pytest.mark.parametrize("angle", (float("nan"), float("inf"), float("-inf")))
def test_rotation_rejects_non_finite_angle(angle: float) -> None:
    with pytest.raises(ValueError):
        rotate_image(
            _binary_fixture(),
            angle,
            interpolation=InterpolationMode.NEAREST,
        )


@pytest.mark.parametrize("fill_value", (-1, 256))
def test_rotation_rejects_out_of_range_fill(fill_value: int) -> None:
    with pytest.raises(ValueError):
        rotate_image(
            _binary_fixture(),
            20,
            interpolation=InterpolationMode.NEAREST,
            fill_value=fill_value,
        )


def test_rotation_rejects_invalid_policy_types() -> None:
    with pytest.raises(TypeError):
        rotate_image(
            _binary_fixture(),
            20,
            interpolation="nearest",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        rotate_image(
            _binary_fixture(),
            20,
            interpolation=InterpolationMode.NEAREST,
            expand_canvas=1,  # type: ignore[arg-type]
        )


def test_rotation_tracks_symbol_inside_neutral_canvas() -> None:
    symbol = _binary_fixture(height=20, width=28)
    canvas = np.full((70, 90), 255, dtype=np.uint8)
    x, y = 31, 22
    canvas[y : y + symbol.shape[0], x : x + symbol.shape[1]] = symbol
    symbol_corners = OrderedCorners(
        Point(x, y),
        Point(x + symbol.shape[1] - 1, y),
        Point(x + symbol.shape[1] - 1, y + symbol.shape[0] - 1),
        Point(x, y + symbol.shape[0] - 1),
    )

    result = rotate_image(
        canvas,
        45,
        interpolation=InterpolationMode.NEAREST,
        tracked_corners=symbol_corners,
    )

    assert result.transform.source_corners == symbol_corners
    assert (
        corner_rmse(
            result.transform.destination_corners,
            OrderedCorners(
                *transform_points(symbol_corners.as_tuple(), result.transform.matrix)
            ),
        )
        < 1e-12
    )


def test_perspective_maps_exact_source_corners_to_destinations() -> None:
    result = apply_perspective_distortion(_binary_fixture(), _perspective_config())

    assert isinstance(result.transform, PerspectiveTransform)
    mapped = OrderedCorners(
        *transform_points(
            result.transform.source_corners.as_tuple(),
            result.transform.homography,
        )
    )
    assert corner_rmse(mapped, result.transform.destination_corners) < 1e-4


def test_perspective_distortion_is_deterministic() -> None:
    image = _grayscale_fixture()
    config = _perspective_config(InterpolationMode.LINEAR)

    first = apply_perspective_distortion(image, config)
    second = apply_perspective_distortion(image, config)

    assert first == second
    assert first.image.tobytes() == second.image.tobytes()


def test_perspective_metadata_matches_configuration_and_pixels() -> None:
    config = _perspective_config()
    result = apply_perspective_distortion(_binary_fixture(), config)

    assert result.transform.config == config
    assert result.transform.input_shape == ImageShape(height=32, width=48)
    assert result.transform.output_shape.area == result.image.size
    assert result.pixel_sha256 == sha256(result.image.tobytes()).hexdigest()
    assert not result.image.flags.writeable


def test_perspective_rejects_invalid_destination_quadrilateral() -> None:
    config = PerspectiveDistortionConfig(
        displacements=NormalizedCornerDisplacements(
            Point(-0.45, -0.45),
            Point(-0.45, -0.45),
            Point(-0.45, 0.0),
            Point(0.45, -0.45),
        ),
        interpolation=InterpolationMode.NEAREST,
    )

    with pytest.raises(ValueError):
        apply_perspective_distortion(_binary_fixture(), config)


@pytest.mark.parametrize(
    "displacement",
    (
        Point(MAX_NORMALIZED_DISPLACEMENT + 0.01, 0),
        Point(0, -MAX_NORMALIZED_DISPLACEMENT - 0.01),
    ),
)
def test_perspective_rejects_unbounded_displacements(displacement: Point) -> None:
    with pytest.raises(ValueError):
        NormalizedCornerDisplacements(
            displacement,
            Point(0, 0),
            Point(0, 0),
            Point(0, 0),
        )


def test_perspective_config_rejects_invalid_types() -> None:
    with pytest.raises(TypeError):
        PerspectiveDistortionConfig(  # type: ignore[arg-type]
            displacements=object(),
            interpolation=InterpolationMode.NEAREST,
        )
    with pytest.raises(TypeError):
        PerspectiveDistortionConfig(
            displacements=_perspective_config().displacements,
            interpolation="nearest",  # type: ignore[arg-type]
        )


def test_nearest_perspective_preserves_binary_values() -> None:
    result = apply_perspective_distortion(_binary_fixture(), _perspective_config())

    assert result.image.dtype == np.uint8
    assert set(np.unique(result.image)).issubset({0, 255})


def test_rectification_returns_requested_shape_and_low_reprojection_error() -> None:
    image = _grayscale_fixture()
    distorted = apply_perspective_distortion(
        image,
        _perspective_config(InterpolationMode.LINEAR),
    )

    result = rectify_perspective(
        distorted.image,
        distorted.transform.destination_corners,
        ImageShape(height=image.shape[0], width=image.shape[1]),
        interpolation=InterpolationMode.LINEAR,
    )

    assert isinstance(result, RectificationResult)
    assert result.image.shape == image.shape
    assert result.image.dtype == np.uint8
    assert result.corner_reprojection_rmse < 1e-4


def test_nearest_rectification_preserves_binary_values() -> None:
    image = _binary_fixture()
    distorted = apply_perspective_distortion(image, _perspective_config())

    result = rectify_perspective(
        distorted.image,
        distorted.transform.destination_corners,
        ImageShape(height=image.shape[0], width=image.shape[1]),
        interpolation=InterpolationMode.NEAREST,
    )

    assert set(np.unique(result.image)).issubset({0, 255})


def test_linear_rectification_retains_grayscale_uint8() -> None:
    image = _grayscale_fixture()
    distorted = rotate_image(image, 20, interpolation=InterpolationMode.LINEAR)

    result = rectify_perspective(
        distorted.image,
        distorted.transform.destination_corners,
        ImageShape(height=image.shape[0], width=image.shape[1]),
        interpolation=InterpolationMode.LINEAR,
    )

    assert result.image.dtype == np.uint8
    assert len(np.unique(result.image)) > 2


def test_rectification_rejects_invalid_output_extent() -> None:
    image = _binary_fixture()

    with pytest.raises(ValueError):
        rectify_perspective(
            image,
            _image_corners(image),
            ImageShape(height=1, width=image.shape[1]),
            interpolation=InterpolationMode.NEAREST,
        )


def test_corner_rmse_is_defined_in_pixels() -> None:
    expected = OrderedCorners(Point(0, 0), Point(10, 0), Point(10, 10), Point(0, 10))
    observed = OrderedCorners(Point(3, 4), Point(13, 4), Point(13, 14), Point(3, 14))

    assert corner_rmse(expected, observed) == pytest.approx(5.0)
    assert corner_rmse(expected, expected) == 0.0


def test_corner_rmse_rejects_unknown_types() -> None:
    with pytest.raises(TypeError):
        corner_rmse(object(), object())  # type: ignore[arg-type]


@pytest.mark.parametrize("angle", (45, -45, 20, -20))
def test_rotation_rectification_round_trip_has_bounded_alignment_error(
    angle: int,
) -> None:
    image = _binary_fixture()
    distorted = rotate_image(
        image,
        angle,
        interpolation=InterpolationMode.NEAREST,
    )
    rectified = rectify_perspective(
        distorted.image,
        distorted.transform.destination_corners,
        ImageShape(height=image.shape[0], width=image.shape[1]),
        interpolation=InterpolationMode.NEAREST,
    )

    mismatch_fraction = float(np.mean(rectified.image != image))
    assert rectified.corner_reprojection_rmse < 1e-4
    assert mismatch_fraction < 0.08


def test_perspective_rectification_round_trip_has_bounded_alignment_error() -> None:
    image = _binary_fixture()
    distorted = apply_perspective_distortion(image, _perspective_config())
    rectified = rectify_perspective(
        distorted.image,
        distorted.transform.destination_corners,
        ImageShape(height=image.shape[0], width=image.shape[1]),
        interpolation=InterpolationMode.NEAREST,
    )

    assert float(np.mean(rectified.image != image)) < 0.05


def test_combined_rotation_and_perspective_round_trip() -> None:
    image = _binary_fixture()
    rotated = rotate_image(
        image,
        -20,
        interpolation=InterpolationMode.NEAREST,
    )
    distorted = apply_perspective_distortion(rotated.image, _perspective_config())
    final_corners = OrderedCorners(
        *transform_points(
            rotated.transform.destination_corners.as_tuple(),
            distorted.transform.homography,
        )
    )
    rectified = rectify_perspective(
        distorted.image,
        final_corners,
        ImageShape(height=image.shape[0], width=image.shape[1]),
        interpolation=InterpolationMode.NEAREST,
    )

    assert rectified.corner_reprojection_rmse < 1e-4
    assert float(np.mean(rectified.image != image)) < 0.12


def test_neutral_canvas_symbol_round_trip_uses_known_corners() -> None:
    source_path = SAMPLE_ROOT / "clean" / "portfolio-fixture-003.png"
    with Image.open(source_path) as image:
        symbol = np.array(image, dtype=np.uint8, copy=True)
    canvas = np.full((140, 180), 255, dtype=np.uint8)
    x, y = 48, 30
    canvas[y : y + symbol.shape[0], x : x + symbol.shape[1]] = symbol
    symbol_corners = OrderedCorners(
        Point(x, y),
        Point(x + symbol.shape[1] - 1, y),
        Point(x + symbol.shape[1] - 1, y + symbol.shape[0] - 1),
        Point(x, y + symbol.shape[0] - 1),
    )
    rotated = rotate_image(
        canvas,
        20,
        interpolation=InterpolationMode.NEAREST,
        tracked_corners=symbol_corners,
    )
    distorted = apply_perspective_distortion(rotated.image, _perspective_config())
    final_corners = OrderedCorners(
        *transform_points(
            rotated.transform.destination_corners.as_tuple(),
            distorted.transform.homography,
        )
    )
    rectified = rectify_perspective(
        distorted.image,
        final_corners,
        ImageShape(height=symbol.shape[0], width=symbol.shape[1]),
        interpolation=InterpolationMode.NEAREST,
    )

    assert rectified.corner_reprojection_rmse < 1e-4
    assert float(np.mean(rectified.image != symbol)) < 0.15


def _point(value: list[float]) -> Point:
    return Point(value[0], value[1])


def _displacements_from_metadata(
    values: dict[str, list[float]],
) -> NormalizedCornerDisplacements:
    return NormalizedCornerDisplacements(
        top_left=_point(values["top_left"]),
        top_right=_point(values["top_right"]),
        bottom_right=_point(values["bottom_right"]),
        bottom_left=_point(values["bottom_left"]),
    )


def _regenerate_geometric_sample(
    metadata: dict[str, object],
    source: npt.NDArray[np.uint8],
) -> tuple[GeometricTransformResult, RectificationResult, OrderedCorners]:
    transform_data = metadata["transform"]  # type: ignore[assignment]
    scenario = metadata["scenario"]
    original_shape = ImageShape(height=source.shape[0], width=source.shape[1])
    if scenario == "rotation":
        rotation_data = transform_data["rotation"]  # type: ignore[index]
        distorted = rotate_image(
            source,
            rotation_data["angle_degrees"],  # type: ignore[index]
            interpolation=InterpolationMode(rotation_data["interpolation"]),  # type: ignore[index]
            fill_value=rotation_data["fill_value"],  # type: ignore[index]
            expand_canvas=rotation_data["expand_canvas"],  # type: ignore[index]
        )
        final_corners = distorted.transform.destination_corners
    elif scenario == "perspective":
        perspective_data = transform_data["perspective"]  # type: ignore[index]
        config = PerspectiveDistortionConfig(
            displacements=_displacements_from_metadata(
                perspective_data["normalized_displacements"]  # type: ignore[index,arg-type]
            ),
            interpolation=InterpolationMode(
                perspective_data["interpolation"]  # type: ignore[index,arg-type]
            ),
            fill_value=perspective_data["fill_value"],  # type: ignore[index,arg-type]
        )
        distorted = apply_perspective_distortion(source, config)
        final_corners = distorted.transform.destination_corners
    else:
        rotation_data = transform_data["rotation"]  # type: ignore[index]
        rotated = rotate_image(
            source,
            rotation_data["angle_degrees"],  # type: ignore[index]
            interpolation=InterpolationMode(rotation_data["interpolation"]),  # type: ignore[index]
            fill_value=rotation_data["fill_value"],  # type: ignore[index]
            expand_canvas=rotation_data["expand_canvas"],  # type: ignore[index]
        )
        perspective_data = transform_data["perspective"]  # type: ignore[index]
        config = PerspectiveDistortionConfig(
            displacements=_displacements_from_metadata(
                perspective_data["normalized_displacements"]  # type: ignore[index,arg-type]
            ),
            interpolation=InterpolationMode(
                perspective_data["interpolation"]  # type: ignore[index,arg-type]
            ),
            fill_value=perspective_data["fill_value"],  # type: ignore[index,arg-type]
        )
        distorted = apply_perspective_distortion(rotated.image, config)
        final_corners = OrderedCorners(
            *transform_points(
                rotated.transform.destination_corners.as_tuple(),
                distorted.transform.homography,
            )
        )
    rectification_data = metadata["rectification"]  # type: ignore[assignment]
    rectified = rectify_perspective(
        distorted.image,
        final_corners,
        original_shape,
        interpolation=InterpolationMode(
            rectification_data["interpolation"]  # type: ignore[index,arg-type]
        ),
        fill_value=rectification_data["fill_value"],  # type: ignore[index,arg-type]
    )
    return distorted, rectified, final_corners


@pytest.mark.parametrize("stem", GEOMETRIC_STEMS)
def test_committed_geometric_fixture_reproduces_from_public_source(stem: str) -> None:
    metadata_path = SAMPLE_ROOT / "geometric" / f"{stem}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source_path = SAMPLE_ROOT / "clean" / f"{metadata['source_fixture']}.png"
    distorted_path = SAMPLE_ROOT / "geometric" / f"{stem}-distorted.png"
    rectified_path = SAMPLE_ROOT / "geometric" / f"{stem}-rectified.png"
    with Image.open(source_path) as image:
        source = np.array(image, dtype=np.uint8, copy=True)
    assert sha256(source.tobytes()).hexdigest() == metadata["source_pixel_sha256"]

    distorted, rectified, final_corners = _regenerate_geometric_sample(
        metadata,
        source,
    )

    expected_corners = OrderedCorners(
        *tuple(_point(point) for point in metadata["transformed_corners"])
    )
    assert corner_rmse(final_corners, expected_corners) < 1e-8
    if metadata["scenario"] == "rotation":
        assert isinstance(distorted.transform, RotationTransform)
        assert np.allclose(
            distorted.transform.matrix,
            metadata["transform"]["rotation"]["matrix"],
            rtol=1e-7,
            atol=1e-7,
        )
    else:
        assert isinstance(distorted.transform, PerspectiveTransform)
        assert np.allclose(
            distorted.transform.homography,
            metadata["transform"]["perspective"]["homography"],
            rtol=1e-7,
            atol=1e-7,
        )
    assert np.allclose(
        rectified.homography,
        metadata["rectification"]["homography"],
        rtol=1e-7,
        atol=1e-7,
    )
    for path, regenerated, expected_hash in (
        (
            distorted_path,
            distorted.image,
            metadata["distorted"]["pixel_sha256"],
        ),
        (
            rectified_path,
            rectified.image,
            metadata["rectification"]["pixel_sha256"],
        ),
    ):
        with Image.open(path) as image:
            committed = np.asarray(image, dtype=np.uint8)
            assert image.mode == "L"
            assert not image.getexif()
            assert image.info == {}
        assert sha256(committed.tobytes()).hexdigest() == expected_hash
        assert committed.shape == regenerated.shape
        absolute_difference = np.abs(
            committed.astype(np.int16) - regenerated.astype(np.int16)
        )
        assert float(np.mean(absolute_difference)) < 2.0

    serialized = json.dumps(metadata, sort_keys=True)
    assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", serialized)
    assert not any(
        forbidden in key.lower()
        for key in metadata
        for forbidden in ("path", "user", "machine", "timestamp", "environment")
    )


def test_geometric_sample_set_is_small_and_complete() -> None:
    directory = SAMPLE_ROOT / "geometric"

    assert {path.stem for path in directory.glob("*.json")} == set(GEOMETRIC_STEMS)
    assert len(list(directory.glob("*.png"))) == 6

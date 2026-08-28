from __future__ import annotations

import json
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from datamatrix_reconstruction.grid import (
    DEFAULT_GRID_SAMPLING_CONFIG,
    GridSamplingConfig,
    GridShape,
    ModuleGrid,
    ModuleSample,
    cell_boundaries,
    extract_reference_grid,
    module_error_rate,
    reconstruct_known_grid,
    render_module_grid,
    sample_module_grid,
)
from datamatrix_reconstruction.preprocessing import (
    PolarityMode,
    normalize_binary_polarity,
    threshold_image,
)

SAMPLE_ROOT = Path(__file__).parents[1] / "data" / "sample"
CLEAN_FIXTURES = (
    "synthetic-dm-001",
    "synthetic-dm-002",
    "portfolio-fixture-003",
)
CONTROLLED_INPUTS = (
    ("synthetic-dm-001", "clean", "synthetic-dm-001"),
    (
        "synthetic-dm-002",
        "geometric",
        "synthetic-dm-002-perspective-skew-rectified",
    ),
    (
        "portfolio-fixture-003",
        "geometric",
        "portfolio-fixture-003-combined-rectified",
    ),
)
RECONSTRUCTED_SAMPLES = (
    "synthetic-dm-001-clean-known-grid",
    "synthetic-dm-002-perspective-known-grid",
    "portfolio-fixture-003-combined-known-grid",
)


def _load_grayscale(path: Path) -> npt.NDArray[np.uint8]:
    with Image.open(path) as image:
        return np.array(image.convert("L"), dtype=np.uint8, copy=True)


def _logical(values: list[list[int]]) -> ModuleGrid:
    return ModuleGrid.from_array(np.asarray(values, dtype=np.uint8))


def _rasterize_to_size(
    module_grid: ModuleGrid,
    height: int,
    width: int,
) -> npt.NDArray[np.uint8]:
    """Assign each pixel center to its normalized logical cell."""
    y_indices = np.minimum(
        (
            (np.arange(height, dtype=np.float64) + 0.5)
            * module_grid.shape.rows
            / height
        ).astype(np.int64),
        module_grid.shape.rows - 1,
    )
    x_indices = np.minimum(
        (
            (np.arange(width, dtype=np.float64) + 0.5)
            * module_grid.shape.columns
            / width
        ).astype(np.int64),
        module_grid.shape.columns - 1,
    )
    logical_pixels = module_grid.values[y_indices[:, np.newaxis], x_indices]
    return np.where(logical_pixels, 0, 255).astype(np.uint8)


def _clean_reference(stem: str) -> tuple[dict[str, object], ModuleGrid]:
    metadata = json.loads(
        (SAMPLE_ROOT / "clean" / f"{stem}.json").read_text(encoding="utf-8")
    )
    image = _load_grayscale(SAMPLE_ROOT / "clean" / f"{stem}.png")
    return metadata, extract_reference_grid(image, metadata["scale"])


def _prepare_sampling_input(
    image: npt.NDArray[np.uint8],
) -> tuple[npt.NDArray[np.uint8], float | None]:
    if set(np.unique(image)).issubset({0, 255}):
        return image.copy(), None
    binary, selected_threshold = threshold_image(image)
    normalized, _ = normalize_binary_polarity(
        binary,
        PolarityMode.DARK_ON_LIGHT,
    )
    return normalized, selected_threshold


def test_grid_shape_supports_rectangular_grids_and_reports_cell_count() -> None:
    shape = GridShape(rows=3, columns=7)

    assert shape.rows == 3
    assert shape.columns == 7
    assert shape.total_cells == 21


@pytest.mark.parametrize("rows", [0, -1, True, 2.5, "2"])
def test_grid_shape_rejects_invalid_rows(rows: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        GridShape(rows=rows, columns=2)  # type: ignore[arg-type]


@pytest.mark.parametrize("columns", [0, -1, True, 2.5, "2"])
def test_grid_shape_rejects_invalid_columns(columns: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        GridShape(rows=2, columns=columns)  # type: ignore[arg-type]


def test_sampling_defaults_are_explicit_and_immutable() -> None:
    assert DEFAULT_GRID_SAMPLING_CONFIG == GridSamplingConfig(
        central_fraction=0.65,
        dark_threshold=0.5,
    )


@pytest.mark.parametrize("value", [0, 1, -0.1, 1.1, float("nan"), float("inf")])
def test_sampling_config_rejects_invalid_central_fraction(value: float) -> None:
    with pytest.raises(ValueError):
        GridSamplingConfig(central_fraction=value)


@pytest.mark.parametrize("value", [0, 1, -0.1, 1.1, float("nan"), float("inf")])
def test_sampling_config_rejects_invalid_dark_threshold(value: float) -> None:
    with pytest.raises(ValueError):
        GridSamplingConfig(dark_threshold=value)


@pytest.mark.parametrize("field", ["central_fraction", "dark_threshold"])
def test_sampling_config_rejects_non_numeric_values(field: str) -> None:
    with pytest.raises(TypeError):
        GridSamplingConfig(**{field: "0.5"})  # type: ignore[arg-type]


def test_module_grid_is_immutable_bool_matrix_with_canonical_hash() -> None:
    source = np.array([[0, 1, 0], [1, 1, 0]], dtype=np.uint8)
    grid = ModuleGrid.from_array(source)
    source[:, :] = 0

    assert grid.shape == GridShape(2, 3)
    assert grid.values.dtype == np.bool_
    assert grid.values.tolist() == [[False, True, False], [True, True, False]]
    assert not grid.values.flags.writeable
    assert grid.logical_sha256 == sha256(bytes((0, 1, 0, 1, 1, 0))).hexdigest()
    with pytest.raises(ValueError):
        grid.values[0, 0] = True


@pytest.mark.parametrize(
    "values",
    [
        np.array([], dtype=np.uint8),
        np.empty((0, 2), dtype=np.uint8),
        np.zeros((2, 2, 1), dtype=np.uint8),
        np.array([[0.0, 1.0]], dtype=np.float64),
        np.array([[0, 2]], dtype=np.uint8),
    ],
)
def test_module_grid_rejects_malformed_arrays(values: npt.NDArray[np.generic]) -> None:
    with pytest.raises((TypeError, ValueError)):
        ModuleGrid.from_array(values)


@pytest.mark.parametrize("stem", CLEAN_FIXTURES)
def test_clean_fixture_extracts_exact_deterministic_full_raster_grid(stem: str) -> None:
    metadata, reference = _clean_reference(stem)
    image = _load_grayscale(SAMPLE_ROOT / "clean" / f"{stem}.png")
    repeated = extract_reference_grid(image, metadata["scale"])

    assert reference.shape.rows == metadata["height"] // metadata["scale"]
    assert reference.shape.columns == metadata["width"] // metadata["scale"]
    assert reference.logical_sha256 == repeated.logical_sha256
    assert np.array_equal(reference.values, repeated.values)
    assert np.array_equal(
        render_module_grid(reference, pixels_per_cell=metadata["scale"]),
        image,
    )


def test_reference_extraction_explicitly_thresholds_uniform_grayscale_cells() -> None:
    expected = _logical([[1, 0], [0, 1]])
    grayscale = render_module_grid(expected, pixels_per_cell=3)
    grayscale = np.where(grayscale == 0, 40, 210).astype(np.uint8)

    observed = extract_reference_grid(grayscale, scale=3, threshold=127)

    assert np.array_equal(observed.values, expected.values)


def test_reference_extraction_rejects_scale_incompatible_dimensions() -> None:
    image = np.full((8, 10), 255, dtype=np.uint8)

    with pytest.raises(ValueError, match="divisible"):
        extract_reference_grid(image, scale=3)


def test_reference_extraction_rejects_nonuniform_clean_cells() -> None:
    image = np.full((4, 4), 255, dtype=np.uint8)
    image[0, 0] = 0

    with pytest.raises(ValueError, match="uniform"):
        extract_reference_grid(image, scale=2)


@pytest.mark.parametrize("scale", [0, -1, True, 1.5])
def test_reference_extraction_rejects_invalid_scale(scale: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        extract_reference_grid(
            np.full((4, 4), 255, dtype=np.uint8),
            scale,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("threshold", [-1, 255, True, 127.5])
def test_reference_extraction_rejects_invalid_threshold(threshold: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        extract_reference_grid(
            np.full((4, 4), 255, dtype=np.uint8),
            scale=2,
            threshold=threshold,  # type: ignore[arg-type]
        )


def test_ideal_binary_grid_is_sampled_exactly() -> None:
    expected = _logical([[1, 0, 1], [0, 1, 0]])
    image = render_module_grid(expected, pixels_per_cell=7)

    result = sample_module_grid(image, expected.shape)

    assert np.array_equal(result.module_grid.values, expected.values)
    assert np.array_equal(result.black_fractions, expected.values.astype(np.float64))
    assert np.array_equal(result.confidences, np.ones(expected.values.shape))


def test_rectangular_nondivisible_raster_is_sampled_without_alignment_drift() -> None:
    expected = _logical([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])
    image = _rasterize_to_size(expected, height=17, width=23)

    result = sample_module_grid(image, expected.shape)

    assert result.shape == GridShape(3, 4)
    assert np.array_equal(result.module_grid.values, expected.values)


def test_black_fraction_and_default_confidence_are_exact() -> None:
    image = np.array(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [255, 255, 255, 255],
        ],
        dtype=np.uint8,
    )
    result = sample_module_grid(
        image,
        GridShape(1, 1),
        GridSamplingConfig(central_fraction=0.99),
    )

    assert result.module_grid.values[0, 0]
    assert result.black_fractions[0, 0] == pytest.approx(0.75)
    assert result.confidences[0, 0] == pytest.approx(0.5)


def test_confidence_is_normalized_relative_to_configured_threshold() -> None:
    image = np.array(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [255, 255, 255, 255],
        ],
        dtype=np.uint8,
    )
    result = sample_module_grid(
        image,
        GridShape(1, 1),
        GridSamplingConfig(central_fraction=0.99, dark_threshold=0.25),
    )

    assert result.confidences[0, 0] == pytest.approx(2 / 3)


def test_fraction_at_decision_threshold_has_zero_confidence() -> None:
    image = np.array([[0, 0], [255, 255]], dtype=np.uint8)
    result = sample_module_grid(
        image,
        GridShape(1, 1),
        GridSamplingConfig(central_fraction=0.99, dark_threshold=0.5),
    )

    assert result.module_grid.values[0, 0]
    assert result.black_fractions[0, 0] == 0.5
    assert result.confidences[0, 0] == 0.0


def test_central_sampling_excludes_cell_boundary_contamination() -> None:
    expected = _logical([[1, 0, 1], [0, 1, 0]])
    pixels_per_cell = 8
    contaminated = render_module_grid(expected, pixels_per_cell=pixels_per_cell)
    for row in range(expected.shape.rows):
        top = row * pixels_per_cell
        bottom = (row + 1) * pixels_per_cell
        contaminated[top : top + 2, :] = 255 - contaminated[top : top + 2, :]
        contaminated[bottom - 2 : bottom, :] = (
            255 - contaminated[bottom - 2 : bottom, :]
        )
    for column in range(expected.shape.columns):
        left = column * pixels_per_cell
        right = (column + 1) * pixels_per_cell
        contaminated[:, left : left + 2] = 255 - contaminated[:, left : left + 2]
        contaminated[:, right - 2 : right] = 255 - contaminated[:, right - 2 : right]

    result = sample_module_grid(
        contaminated,
        expected.shape,
        GridSamplingConfig(central_fraction=0.5),
    )

    assert np.array_equal(result.module_grid.values, expected.values)


def test_sampling_does_not_mutate_caller_input() -> None:
    image = render_module_grid(_logical([[1, 0], [0, 1]]), pixels_per_cell=4)
    original = image.copy()

    sample_module_grid(image, GridShape(2, 2))

    assert np.array_equal(image, original)


def test_sampling_rejects_non_binary_input() -> None:
    image = np.full((8, 8), 127, dtype=np.uint8)

    with pytest.raises(ValueError, match="only 0 and 255"):
        sample_module_grid(image, GridShape(2, 2))


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((2, 2), dtype=np.float32),
        np.zeros((2, 2, 1), dtype=np.uint8),
        np.empty((0, 2), dtype=np.uint8),
    ],
)
def test_sampling_rejects_invalid_image_contract(
    image: npt.NDArray[np.generic],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        sample_module_grid(image, GridShape(2, 2))  # type: ignore[arg-type]


def test_sampling_rejects_impossible_cell_dimensions() -> None:
    image = np.full((3, 5), 255, dtype=np.uint8)

    with pytest.raises(ValueError, match="one pixel"):
        sample_module_grid(image, GridShape(4, 5))


def test_sampling_rejects_empty_central_pixel_region() -> None:
    image = np.full((1, 3), 255, dtype=np.uint8)

    with pytest.raises(ValueError, match="no pixel centers"):
        sample_module_grid(
            image,
            GridShape(1, 2),
            GridSamplingConfig(central_fraction=0.1),
        )


def test_sampling_rejects_unknown_grid_or_config_types() -> None:
    image = np.full((4, 4), 255, dtype=np.uint8)

    with pytest.raises(TypeError, match="GridShape"):
        sample_module_grid(image, (2, 2))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="GridSamplingConfig"):
        sample_module_grid(image, GridShape(2, 2), object())  # type: ignore[arg-type]


def test_sampling_evidence_is_read_only_and_addressable() -> None:
    result = sample_module_grid(
        render_module_grid(_logical([[1, 0]]), pixels_per_cell=4),
        GridShape(1, 2),
    )

    assert result.sample(0, 0) == ModuleSample(0, 0, True, 1.0, 1.0)
    assert result.sample(0, 1) == ModuleSample(0, 1, False, 0.0, 1.0)
    assert not result.black_fractions.flags.writeable
    assert not result.confidences.flags.writeable
    with pytest.raises(ValueError):
        result.confidences[0, 0] = 0.0
    with pytest.raises(IndexError):
        result.sample(1, 0)


def test_divisible_cell_boundaries_cover_extent_without_gaps_or_overlaps() -> None:
    boundaries = cell_boundaries(12, 3)

    assert boundaries == (0.0, 4.0, 8.0, 12.0)
    assert sum(stop - start for start, stop in pairwise(boundaries)) == 12


def test_nondivisible_cell_boundaries_follow_normalized_formula() -> None:
    boundaries = cell_boundaries(10, 3)

    assert boundaries[0] == 0.0
    assert boundaries[-1] == 10.0
    assert boundaries == pytest.approx((0.0, 10 / 3, 20 / 3, 10.0))
    assert all(stop > start for start, stop in pairwise(boundaries))
    assert sum(stop - start for start, stop in pairwise(boundaries)) == 10


@pytest.mark.parametrize("extent, count", [(0, 2), (2, 0), (-1, 2), (2, True)])
def test_cell_boundaries_reject_invalid_dimensions(extent: int, count: int) -> None:
    with pytest.raises((TypeError, ValueError)):
        cell_boundaries(extent, count)


def test_rendering_uses_exact_square_blocks_without_antialiasing() -> None:
    grid = _logical([[1, 0], [0, 1]])

    image = render_module_grid(grid, pixels_per_cell=3)

    assert image.shape == (6, 6)
    assert image.dtype == np.uint8
    assert set(np.unique(image)) == {0, 255}
    assert np.all(image[:3, :3] == 0)
    assert np.all(image[:3, 3:] == 255)
    assert np.all(image[3:, :3] == 255)
    assert np.all(image[3:, 3:] == 0)


def test_rendering_supports_rectangular_grid_and_explicit_padding() -> None:
    grid = _logical([[1, 0, 1], [0, 1, 0]])

    image = render_module_grid(grid, pixels_per_cell=2, padding_cells=1)

    assert image.shape == (8, 10)
    assert np.all(image[:2, :] == 255)
    assert np.all(image[-2:, :] == 255)
    assert np.all(image[:, :2] == 255)
    assert np.all(image[:, -2:] == 255)


@pytest.mark.parametrize("pixels_per_cell", [0, -1, True, 1.5])
def test_rendering_rejects_invalid_pixels_per_cell(pixels_per_cell: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        render_module_grid(
            _logical([[1]]),
            pixels_per_cell=pixels_per_cell,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("padding_cells", [-1, True, 1.5])
def test_rendering_rejects_invalid_padding(padding_cells: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        render_module_grid(
            _logical([[1]]),
            padding_cells=padding_cells,  # type: ignore[arg-type]
        )


def test_identical_module_grids_have_zero_error() -> None:
    grid = _logical([[1, 0], [0, 1]])

    assert module_error_rate(grid, grid) == 0.0


def test_one_changed_cell_has_exact_module_error_rate() -> None:
    reference = _logical([[1, 0], [0, 1]])
    observed = _logical([[0, 0], [0, 1]])

    assert module_error_rate(reference, observed) == 0.25


def test_completely_inverted_grid_has_unit_module_error_rate() -> None:
    reference = _logical([[1, 0, 1], [0, 1, 0]])
    observed = ModuleGrid.from_array(np.logical_not(reference.values))

    assert module_error_rate(reference, observed) == 1.0


def test_module_error_rate_rejects_shape_mismatch_and_unknown_types() -> None:
    with pytest.raises(ValueError, match="shapes"):
        module_error_rate(_logical([[1]]), _logical([[1, 0]]))
    with pytest.raises(TypeError):
        module_error_rate(_logical([[1]]), np.array([[True]]))  # type: ignore[arg-type]


def test_known_grid_result_is_immutable_and_hashes_canonical_pixels() -> None:
    image = render_module_grid(_logical([[1, 0], [0, 1]]), pixels_per_cell=4)
    result = reconstruct_known_grid(
        image,
        GridShape(2, 2),
        pixels_per_cell=3,
        padding_cells=1,
    )

    assert result.grid_shape == GridShape(2, 2)
    assert result.reconstructed_image.shape == (12, 12)
    assert (
        result.reconstructed_pixel_sha256
        == sha256(result.reconstructed_image.tobytes()).hexdigest()
    )
    assert result.logical_grid_sha256 == result.module_grid.logical_sha256
    assert result.mean_sampling_confidence == 1.0
    assert not result.reconstructed_image.flags.writeable
    with pytest.raises(ValueError):
        result.reconstructed_image[0, 0] = 0


@pytest.mark.parametrize(
    "source_stem,input_category,input_stem",
    CONTROLLED_INPUTS,
)
def test_controlled_known_grid_pipeline_measures_synthetic_result(
    source_stem: str,
    input_category: str,
    input_stem: str,
) -> None:
    clean_metadata, reference = _clean_reference(source_stem)
    image = _load_grayscale(SAMPLE_ROOT / input_category / f"{input_stem}.png")
    binary, _ = _prepare_sampling_input(image)

    first = reconstruct_known_grid(
        binary,
        reference.shape,
        pixels_per_cell=clean_metadata["scale"],
    )
    second = reconstruct_known_grid(
        binary,
        reference.shape,
        pixels_per_cell=clean_metadata["scale"],
    )

    assert module_error_rate(reference, first.module_grid) == 0.0
    assert first.mean_sampling_confidence == 1.0
    assert first.logical_grid_sha256 == second.logical_grid_sha256
    assert np.array_equal(first.black_fractions, second.black_fractions)
    assert np.array_equal(first.reconstructed_image, second.reconstructed_image)


@pytest.mark.parametrize("stem", RECONSTRUCTED_SAMPLES)
def test_committed_reconstruction_reproduces_from_public_synthetic_input(
    stem: str,
) -> None:
    metadata_path = SAMPLE_ROOT / "reconstructed" / f"{stem}.json"
    png_path = SAMPLE_ROOT / "reconstructed" / f"{stem}.png"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    clean_metadata, reference = _clean_reference(metadata["source_fixture"])
    input_metadata = metadata["input"]
    input_path = (
        SAMPLE_ROOT / input_metadata["category"] / f"{input_metadata['fixture']}.png"
    )
    input_pixels = _load_grayscale(input_path)
    binary, selected_threshold = _prepare_sampling_input(input_pixels)
    config = GridSamplingConfig(**metadata["sampling"])
    result = reconstruct_known_grid(
        binary,
        GridShape(metadata["grid"]["rows"], metadata["grid"]["columns"]),
        config,
        pixels_per_cell=metadata["reconstructed"]["pixels_per_cell"],
        padding_cells=metadata["reconstructed"]["padding_cells"],
    )
    committed = _load_grayscale(png_path)

    assert metadata["source_pixel_sha256"] == clean_metadata["pixel_sha256"]
    assert sha256(input_pixels.tobytes()).hexdigest() == input_metadata["pixel_sha256"]
    assert (
        sha256(binary.tobytes()).hexdigest()
        == metadata["preprocessing"]["binary_pixel_sha256"]
    )
    assert selected_threshold == metadata["preprocessing"]["selected_threshold"]
    assert metadata["grid"]["scope"] == "full_raster"
    assert metadata["grid"]["includes_generator_quiet_zone"] is True
    assert reference.logical_sha256 == metadata["reference_logical_grid_sha256"]
    assert result.logical_grid_sha256 == metadata["logical_grid_sha256"]
    assert (
        result.reconstructed_pixel_sha256 == metadata["reconstructed"]["pixel_sha256"]
    )
    assert (
        sha256(png_path.read_bytes()).hexdigest()
        == metadata["reconstructed"]["png_sha256"]
    )
    assert (
        module_error_rate(reference, result.module_grid)
        == metadata["module_error_rate"]
    )
    assert result.mean_sampling_confidence == metadata["mean_sampling_confidence"]
    assert np.array_equal(committed, result.reconstructed_image)
    assert set(np.unique(committed)).issubset({0, 255})
    assert committed.shape == (
        metadata["reconstructed"]["height"],
        metadata["reconstructed"]["width"],
    )
    with Image.open(png_path) as image:
        assert not image.info
        assert not image.getexif()
    serialized = json.dumps(metadata, sort_keys=True)
    assert ":\\" not in serialized
    assert not any("path" in key.lower() for key in metadata)


def test_reconstructed_sample_set_is_small_and_complete() -> None:
    metadata_files = sorted((SAMPLE_ROOT / "reconstructed").glob("*.json"))
    image_files = sorted((SAMPLE_ROOT / "reconstructed").glob("*.png"))

    assert {path.stem for path in metadata_files} == set(RECONSTRUCTED_SAMPLES)
    assert {path.stem for path in image_files} == set(RECONSTRUCTED_SAMPLES)
    assert len(metadata_files) == len(image_files) == 3

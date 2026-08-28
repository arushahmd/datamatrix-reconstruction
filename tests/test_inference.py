from __future__ import annotations

import inspect
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

import datamatrix_reconstruction.inference as inference_module
from datamatrix_reconstruction.grid import (
    GridShape,
    ModuleGrid,
    extract_reference_grid,
    module_error_rate,
    render_module_grid,
)
from datamatrix_reconstruction.inference import (
    DEFAULT_GRID_INFERENCE_CONFIG,
    FinderPatternScore,
    GridInferenceConfig,
    GridInferenceError,
    SymbolExtent,
    find_symbol_extent,
    infer_module_grid,
    score_finder_pattern,
)
from datamatrix_reconstruction.preprocessing import (
    PolarityMode,
    normalize_binary_polarity,
    threshold_image,
)
from datamatrix_reconstruction.synthetic import generate_fixture

SAMPLE_ROOT = Path(__file__).parents[1] / "data" / "sample"
CLEAN_FIXTURES = (
    "synthetic-dm-001",
    "synthetic-dm-002",
    "portfolio-fixture-003",
)
INFERRED_SAMPLES = (
    "synthetic-dm-001-preprocessed-inferred",
    "portfolio-fixture-003-clean-inferred",
    "portfolio-fixture-003-combined-rotated-inferred",
)


def _load_grayscale(path: Path) -> npt.NDArray[np.uint8]:
    with Image.open(path) as image:
        return np.array(image.convert("L"), dtype=np.uint8, copy=True)


def _clean_fixture(stem: str) -> tuple[dict[str, object], npt.NDArray[np.uint8]]:
    metadata = json.loads(
        (SAMPLE_ROOT / "clean" / f"{stem}.json").read_text(encoding="utf-8")
    )
    return metadata, _load_grayscale(SAMPLE_ROOT / "clean" / f"{stem}.png")


def _trim_reference_raster(full_raster: ModuleGrid) -> ModuleGrid:
    """Independently remove only all-light outer raster rows and columns."""
    values = full_raster.values
    active_rows = np.flatnonzero(np.any(values, axis=1))
    active_columns = np.flatnonzero(np.any(values, axis=0))
    if active_rows.size == 0 or active_columns.size == 0:
        raise ValueError("reference raster has no dark symbol cells")
    top, bottom = int(active_rows[0]), int(active_rows[-1]) + 1
    left, right = int(active_columns[0]), int(active_columns[-1]) + 1
    assert not np.any(values[:top, :])
    assert not np.any(values[bottom:, :])
    assert not np.any(values[:, :left])
    assert not np.any(values[:, right:])
    return ModuleGrid.from_array(values[top:bottom, left:right])


def _reference_symbol(stem: str) -> tuple[dict[str, object], ModuleGrid]:
    metadata, clean = _clean_fixture(stem)
    full_raster = extract_reference_grid(clean, metadata["scale"])
    return metadata, _trim_reference_raster(full_raster)


def _expected_clean_extent(stem: str) -> SymbolExtent:
    metadata, clean = _clean_fixture(stem)
    full_raster = extract_reference_grid(clean, metadata["scale"]).values
    active_rows = np.flatnonzero(np.any(full_raster, axis=1))
    active_columns = np.flatnonzero(np.any(full_raster, axis=0))
    scale = metadata["scale"]
    return SymbolExtent(
        top=int(active_rows[0]) * scale,
        left=int(active_columns[0]) * scale,
        bottom=(int(active_rows[-1]) + 1) * scale,
        right=(int(active_columns[-1]) + 1) * scale,
    )


def _canonical_structure(rows: int = 12, columns: int = 18) -> ModuleGrid:
    rng = np.random.default_rng(17)
    values = rng.integers(0, 2, size=(rows, columns), dtype=np.uint8).astype(np.bool_)
    values[:, 0] = True
    values[-1, :] = True
    values[0, :] = np.arange(columns) % 2 == 0
    values[:, -1] = np.arange(rows) % 2 == 1
    return ModuleGrid.from_array(values)


def _with_quiet_zone(
    module_grid: ModuleGrid, pixels_per_module: int = 4
) -> npt.NDArray[np.uint8]:
    return render_module_grid(
        module_grid,
        pixels_per_cell=pixels_per_module,
        padding_cells=1,
    )


def _otsu_canonical(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    binary, _ = threshold_image(image)
    normalized, _ = normalize_binary_polarity(binary, PolarityMode.DARK_ON_LIGHT)
    return normalized


@pytest.mark.parametrize("stem", ("synthetic-dm-001", "portfolio-fixture-003"))
def test_symbol_extent_matches_independent_clean_reference(stem: str) -> None:
    _, clean = _clean_fixture(stem)

    extent = find_symbol_extent(clean)

    assert extent == _expected_clean_extent(stem)


def test_symbol_extent_preserves_rectangular_geometry() -> None:
    _, clean = _clean_fixture("synthetic-dm-001")

    extent = find_symbol_extent(clean)

    assert extent.width > extent.height
    assert extent.width == _expected_clean_extent("synthetic-dm-001").width
    assert extent.height == _expected_clean_extent("synthetic-dm-001").height


@pytest.mark.parametrize("stem", CLEAN_FIXTURES)
def test_symbol_extent_excludes_all_light_quiet_zone(stem: str) -> None:
    _, clean = _clean_fixture(stem)
    extent = find_symbol_extent(clean)
    outside = np.ones(clean.shape, dtype=np.bool_)
    outside[extent.top : extent.bottom, extent.left : extent.right] = False

    assert np.all(clean[outside] == 255)
    assert extent.top > 0
    assert extent.left > 0
    assert extent.bottom < clean.shape[0]
    assert extent.right < clean.shape[1]


def test_symbol_extent_does_not_mutate_input() -> None:
    _, clean = _clean_fixture("synthetic-dm-001")
    original = clean.copy()

    find_symbol_extent(clean)

    assert np.array_equal(clean, original)


def test_symbol_extent_rejects_blank_input() -> None:
    with pytest.raises(GridInferenceError, match="dark foreground"):
        find_symbol_extent(np.full((32, 48), 255, dtype=np.uint8))


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((8, 8), dtype=np.float32),
        np.zeros((8, 8, 1), dtype=np.uint8),
        np.empty((0, 8), dtype=np.uint8),
        np.full((8, 8), 127, dtype=np.uint8),
    ],
)
def test_inference_rejects_invalid_binary_contract(
    image: npt.NDArray[np.generic],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        infer_module_grid(image)  # type: ignore[arg-type]


def test_correct_finder_structure_has_unit_component_scores() -> None:
    score = score_finder_pattern(_canonical_structure())

    assert score == FinderPatternScore(1.0, 1.0, 1.0, 1.0)
    assert score.overall == 1.0


def test_broken_solid_border_lowers_finder_score() -> None:
    correct = _canonical_structure()
    broken = correct.values.copy()
    broken[1:6, 0] = False

    correct_score = score_finder_pattern(correct)
    broken_score = score_finder_pattern(ModuleGrid.from_array(broken))

    assert broken_score.solid_left < correct_score.solid_left
    assert broken_score.overall < correct_score.overall


def test_broken_timing_border_lowers_finder_score() -> None:
    correct = _canonical_structure()
    broken = correct.values.copy()
    broken[0, 1:-1] = True

    correct_score = score_finder_pattern(correct)
    broken_score = score_finder_pattern(ModuleGrid.from_array(broken))

    assert broken_score.alternating_top < correct_score.alternating_top
    assert broken_score.overall < correct_score.overall


def test_wrong_orientation_scores_below_canonical_orientation() -> None:
    canonical = _canonical_structure()
    rotated = ModuleGrid.from_array(np.rot90(canonical.values, k=1))

    assert (
        score_finder_pattern(rotated).overall < score_finder_pattern(canonical).overall
    )


@pytest.mark.parametrize("expected_orientation", (0, 90, 180, 270))
def test_exact_quarter_turn_orientation_is_inferred(
    expected_orientation: int,
) -> None:
    _, canonical = _clean_fixture("synthetic-dm-001")
    input_image = np.rot90(canonical, k=-(expected_orientation // 90)).copy()

    result = infer_module_grid(input_image)

    assert result.orientation_degrees == expected_orientation
    assert result.orientation_scores[expected_orientation // 90][1] == pytest.approx(
        1.0
    )
    assert result.orientation_scores[expected_orientation // 90][1] > max(
        score
        for orientation, score in result.orientation_scores
        if orientation != expected_orientation
    )


@pytest.mark.parametrize("stem", ("synthetic-dm-001", "portfolio-fixture-003"))
def test_clean_grid_shape_and_modules_match_independent_reference(stem: str) -> None:
    _, clean = _clean_fixture(stem)
    _, reference = _reference_symbol(stem)

    result = infer_module_grid(clean)

    assert result.grid_shape == reference.shape
    assert module_error_rate(reference, result.module_grid) == 0.0


def test_novel_generated_fixture_does_not_depend_on_sample_shape_lookup() -> None:
    fixture = generate_fixture(
        "SYNTHETIC-INFERENCE-NOVEL",
        scale=5,
        add_quiet_zone=True,
    )
    full_raster = extract_reference_grid(fixture.pixels, fixture.metadata.scale)
    reference = _trim_reference_raster(full_raster)

    result = infer_module_grid(fixture.pixels)

    assert result.grid_shape == reference.shape
    assert module_error_rate(reference, result.module_grid) == 0.0


def test_perspective_rectified_input_infers_exact_symbol() -> None:
    image = _load_grayscale(
        SAMPLE_ROOT / "geometric" / "synthetic-dm-002-perspective-skew-rectified.png"
    )
    binary = _otsu_canonical(image)
    _, reference = _reference_symbol("synthetic-dm-002")

    result = infer_module_grid(binary)

    assert result.grid_shape == reference.shape
    assert result.orientation_degrees == 0
    assert module_error_rate(reference, result.module_grid) == 0.0


def test_combined_rotation_perspective_rectified_input_infers_exact_symbol() -> None:
    image = _load_grayscale(
        SAMPLE_ROOT / "geometric" / "portfolio-fixture-003-combined-rectified.png"
    )
    binary = _otsu_canonical(image)
    _, reference = _reference_symbol("portfolio-fixture-003")

    result = infer_module_grid(binary)

    assert result.grid_shape == reference.shape
    assert result.orientation_degrees == 0
    assert module_error_rate(reference, result.module_grid) == 0.0


def test_preprocessed_degraded_input_reports_actual_module_error() -> None:
    binary = _load_grayscale(
        SAMPLE_ROOT
        / "preprocessed"
        / "synthetic-dm-001-controlled-preprocessed-binary.png"
    )
    _, reference = _reference_symbol("synthetic-dm-001")

    result = infer_module_grid(binary)

    assert result.grid_shape == reference.shape
    assert result.orientation_degrees == 0
    assert module_error_rate(reference, result.module_grid) == pytest.approx(
        6 / reference.shape.total_cells
    )
    assert result.mean_sampling_confidence < 1.0


def test_inference_is_deterministic_and_does_not_mutate_input() -> None:
    _, clean = _clean_fixture("synthetic-dm-001")
    original = clean.copy()

    first = infer_module_grid(clean)
    second = infer_module_grid(clean)

    assert np.array_equal(clean, original)
    assert first.symbol_extent == second.symbol_extent
    assert first.orientation_degrees == second.orientation_degrees
    assert first.grid_shape == second.grid_shape
    assert first.candidates == second.candidates
    assert np.array_equal(first.module_grid.values, second.module_grid.values)
    assert np.array_equal(first.reconstructed_image, second.reconstructed_image)


def test_candidate_score_and_margin_match_documented_formula() -> None:
    _, clean = _clean_fixture("synthetic-dm-001")
    result = infer_module_grid(clean)
    selected = result.candidates[0]
    config = DEFAULT_GRID_INFERENCE_CONFIG
    expected_score = (
        config.finder_weight * selected.finder_pattern.overall
        + config.sampling_weight * selected.mean_sampling_confidence
        + config.pitch_weight * selected.pitch_consistency
    )

    assert result.candidate_score == pytest.approx(expected_score)
    assert result.candidate_score == selected.score
    assert result.second_best_score == result.candidates[1].score
    assert result.candidate_margin == pytest.approx(
        result.candidate_score - result.second_best_score
    )
    assert result.finder_pattern.overall == pytest.approx(
        sum(
            (
                result.finder_pattern.solid_left,
                result.finder_pattern.solid_bottom,
                result.finder_pattern.alternating_top,
                result.finder_pattern.alternating_right,
            )
        )
        / 4
    )


def test_inference_result_arrays_are_read_only() -> None:
    _, clean = _clean_fixture("portfolio-fixture-003")
    result = infer_module_grid(clean)

    assert not result.module_grid.values.flags.writeable
    assert not result.sampling.black_fractions.flags.writeable
    assert not result.sampling.confidences.flags.writeable
    assert not result.reconstructed_image.flags.writeable


def test_all_black_image_is_rejected_for_missing_background() -> None:
    with pytest.raises(GridInferenceError, match="surrounding background"):
        infer_module_grid(np.zeros((80, 80), dtype=np.uint8))


def test_checkerboard_structure_is_rejected() -> None:
    image = np.full((80, 80), 255, dtype=np.uint8)
    rows, columns = np.indices((72, 72))
    image[4:76, 4:76] = np.where(
        (rows // 4 + columns // 4) % 2,
        0,
        255,
    ).astype(np.uint8)

    with pytest.raises(GridInferenceError, match="finder structure"):
        infer_module_grid(image)


def test_seeded_random_binary_noise_is_rejected() -> None:
    rng = np.random.default_rng(7)
    image = np.full((80, 80), 255, dtype=np.uint8)
    image[4:76, 4:76] = np.where(rng.random((72, 72)) < 0.5, 0, 255)

    with pytest.raises(GridInferenceError, match="finder structure"):
        infer_module_grid(image)


def test_extremely_low_resolution_structure_is_rejected() -> None:
    low_resolution = _with_quiet_zone(
        _canonical_structure(rows=8, columns=8),
        pixels_per_module=1,
    )

    with pytest.raises(GridInferenceError, match="plausible grid candidates"):
        infer_module_grid(low_resolution)


def test_deliberately_broken_finder_borders_are_rejected() -> None:
    metadata, clean = _clean_fixture("synthetic-dm-001")
    extent = _expected_clean_extent("synthetic-dm-001")
    scale = metadata["scale"]
    broken = clean.copy()
    broken[extent.top : extent.bottom, extent.left : extent.left + scale] = 255
    broken[extent.bottom - scale : extent.bottom, extent.left : extent.right] = 255

    with pytest.raises(GridInferenceError, match="finder structure"):
        infer_module_grid(broken)


def test_ambiguous_candidate_margin_is_rejected() -> None:
    _, clean = _clean_fixture("synthetic-dm-001")
    strict_margin = GridInferenceConfig(minimum_candidate_margin=0.10)

    with pytest.raises(GridInferenceError, match="ambiguous"):
        infer_module_grid(clean, strict_margin)


@pytest.mark.parametrize(
    "overrides",
    [
        {"projection_fraction": 0.0},
        {"minimum_projection_pixels": 0},
        {"minimum_background_fraction": 0.0},
        {"minimum_modules_per_axis": 20, "maximum_modules_per_axis": 10},
        {"minimum_pixels_per_module": 0.5},
        {"maximum_pitch_relative_difference": 1.0},
        {"finder_weight": 0.5},
        {"maximum_reported_candidates": 0},
    ],
)
def test_invalid_inference_configuration_is_rejected(
    overrides: dict[str, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        GridInferenceConfig(**overrides)  # type: ignore[arg-type]


def test_inference_source_contains_no_fixture_or_payload_lookup() -> None:
    source = inspect.getsource(inference_module)

    assert "synthetic-dm" not in source.lower()
    assert "portfolio-fixture" not in source.lower()
    assert "payload" not in source.lower()
    assert ".json" not in source.lower()
    assert "14, 28" not in source
    assert "20, 20" not in source


def test_result_configuration_is_portable_data() -> None:
    configuration = asdict(DEFAULT_GRID_INFERENCE_CONFIG)
    serialized = json.dumps(configuration, sort_keys=True)

    assert ":\\" not in serialized
    assert not any("path" in key.lower() for key in configuration)


def _prepare_inferred_sample_input(
    metadata: dict[str, object],
) -> tuple[npt.NDArray[np.uint8], float | None]:
    input_metadata = metadata["input"]
    image = _load_grayscale(
        SAMPLE_ROOT / input_metadata["category"] / f"{input_metadata['fixture']}.png"
    )
    selected_threshold: float | None = None
    if not set(np.unique(image)).issubset({0, 255}):
        image, selected_threshold = threshold_image(image)
        image, _ = normalize_binary_polarity(image, PolarityMode.DARK_ON_LIGHT)
    rotation = input_metadata["clockwise_rotation_degrees"]
    return np.rot90(image, k=-(rotation // 90)).copy(), selected_threshold


@pytest.mark.parametrize("stem", INFERRED_SAMPLES)
def test_committed_inference_reproduces_from_public_pixels(stem: str) -> None:
    metadata_path = SAMPLE_ROOT / "inferred" / f"{stem}.json"
    png_path = SAMPLE_ROOT / "inferred" / f"{stem}.png"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    input_image, selected_threshold = _prepare_inferred_sample_input(metadata)
    _, reference = _reference_symbol(metadata["source_fixture"])

    result = infer_module_grid(input_image)
    committed = _load_grayscale(png_path)

    assert (
        sha256(input_image.tobytes()).hexdigest()
        == metadata["input"]["inference_pixel_sha256"]
    )
    assert selected_threshold == metadata["input"]["selected_threshold"]
    assert result.symbol_extent == SymbolExtent(**metadata["symbol_extent"])
    assert result.orientation_degrees == metadata["orientation_degrees"]
    assert result.grid_shape == GridShape(**metadata["grid_shape"])
    assert result.finder_pattern.overall == metadata["finder_pattern"]["overall"]
    assert result.candidate_score == metadata["candidate_score"]
    assert result.second_best_score == metadata["second_best_score"]
    assert result.candidate_margin == metadata["candidate_margin"]
    assert result.mean_sampling_confidence == metadata["mean_sampling_confidence"]
    assert result.module_grid.logical_sha256 == metadata["logical_grid_sha256"]
    assert (
        module_error_rate(reference, result.module_grid)
        == metadata["module_error_rate"]
    )
    assert np.array_equal(result.reconstructed_image, committed)
    assert sha256(committed.tobytes()).hexdigest() == metadata["output"]["pixel_sha256"]
    assert sha256(png_path.read_bytes()).hexdigest() == metadata["output"]["png_sha256"]
    assert set(np.unique(committed)).issubset({0, 255})
    with Image.open(png_path) as image:
        assert not image.info
        assert not image.getexif()
    serialized = json.dumps(metadata, sort_keys=True)
    assert ":\\" not in serialized
    assert not any("path" in key.lower() for key in metadata)


def test_inferred_sample_set_is_small_and_complete() -> None:
    metadata_files = sorted((SAMPLE_ROOT / "inferred").glob("*.json"))
    image_files = sorted((SAMPLE_ROOT / "inferred").glob("*.png"))

    assert {path.stem for path in metadata_files} == set(INFERRED_SAMPLES)
    assert {path.stem for path in image_files} == set(INFERRED_SAMPLES)
    assert len(metadata_files) == len(image_files) == 3

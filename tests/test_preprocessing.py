from __future__ import annotations

import json
import re
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from datamatrix_reconstruction.preprocessing import (
    PREPROCESSING_ORDER,
    AdaptiveGaussianThresholdConfig,
    ClaheConfig,
    MedianDenoiseConfig,
    OtsuThresholdConfig,
    PolarityMode,
    PreprocessingConfig,
    ThresholdMethod,
    apply_clahe,
    apply_median_denoise,
    normalize_binary_polarity,
    preprocess,
    threshold_image,
)

ImageOperation = Callable[[npt.NDArray[np.uint8]], object]
SAMPLE_ROOT = Path(__file__).parents[1] / "data" / "sample"
PREPROCESSED_STEMS = (
    "portfolio-fixture-003-controlled-preprocessed",
    "synthetic-dm-001-controlled-preprocessed",
    "synthetic-dm-002-controlled-preprocessed",
)


def _low_contrast_image(size: int = 24) -> npt.NDArray[np.uint8]:
    row = np.linspace(105, 135, size, dtype=np.uint8)
    return np.tile(row, (size, 1))


def _canonical_binary(size: int = 7) -> npt.NDArray[np.uint8]:
    image = np.full((size, size), 255, dtype=np.uint8)
    image[2:-2, 2:-2] = 0
    return image


PUBLIC_OPERATIONS: tuple[pytest.ParameterSet, ...] = (
    pytest.param(lambda image: apply_clahe(image), id="clahe"),
    pytest.param(lambda image: apply_median_denoise(image), id="median"),
    pytest.param(lambda image: threshold_image(image), id="threshold"),
    pytest.param(
        lambda image: normalize_binary_polarity(image),
        id="polarity",
    ),
    pytest.param(lambda image: preprocess(image), id="pipeline"),
)


@pytest.mark.parametrize("operation", PUBLIC_OPERATIONS)
def test_public_operations_reject_non_uint8_dtype(operation: ImageOperation) -> None:
    with pytest.raises(TypeError):
        operation(np.zeros((4, 4), dtype=np.float32))  # type: ignore[arg-type]


@pytest.mark.parametrize("operation", PUBLIC_OPERATIONS)
@pytest.mark.parametrize(
    "image",
    (
        np.zeros(4, dtype=np.uint8),
        np.zeros((2, 2, 1), dtype=np.uint8),
        np.zeros((0, 4), dtype=np.uint8),
    ),
    ids=("one-dimensional", "three-dimensional", "empty"),
)
def test_public_operations_reject_invalid_dimensions(
    operation: ImageOperation,
    image: npt.NDArray[np.uint8],
) -> None:
    with pytest.raises(ValueError):
        operation(image)


@pytest.mark.parametrize("operation", PUBLIC_OPERATIONS)
def test_public_operations_reject_non_arrays(operation: ImageOperation) -> None:
    with pytest.raises(TypeError):
        operation([[0, 255], [255, 0]])  # type: ignore[arg-type]


@pytest.mark.parametrize("operation", PUBLIC_OPERATIONS)
def test_public_operations_do_not_mutate_input(operation: ImageOperation) -> None:
    image = _canonical_binary()
    original = image.copy()

    operation(image)

    assert np.array_equal(image, original)


def test_clahe_preserves_shape_and_dtype_and_changes_low_contrast_image() -> None:
    image = _low_contrast_image()

    enhanced = apply_clahe(image, clip_limit=2.0, tile_grid_size=(4, 4))

    assert enhanced.shape == image.shape
    assert enhanced.dtype == np.uint8
    assert not np.array_equal(enhanced, image)


@pytest.mark.parametrize("clip_limit", (0, -1, float("inf"), float("nan")))
def test_clahe_rejects_invalid_clip_limit(clip_limit: float) -> None:
    with pytest.raises(ValueError):
        apply_clahe(_low_contrast_image(), clip_limit=clip_limit)


@pytest.mark.parametrize("clip_limit", (True, "2"))
def test_clahe_rejects_non_numeric_clip_limit(clip_limit: object) -> None:
    with pytest.raises(TypeError):
        apply_clahe(
            _low_contrast_image(),
            clip_limit=clip_limit,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "tile_grid_size",
    ((0, 8), (8, 0), (-1, 8), (8,), (8, 8, 8)),
)
def test_clahe_rejects_invalid_tile_grid_dimensions(
    tile_grid_size: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError):
        apply_clahe(
            _low_contrast_image(),
            tile_grid_size=tile_grid_size,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("tile_grid_size", ([8, 8], (True, 8), (2.5, 8)))
def test_clahe_rejects_invalid_tile_grid_types(tile_grid_size: object) -> None:
    with pytest.raises(TypeError):
        apply_clahe(
            _low_contrast_image(),
            tile_grid_size=tile_grid_size,  # type: ignore[arg-type]
        )


def test_median_denoising_removes_isolated_impulse() -> None:
    image = np.zeros((7, 7), dtype=np.uint8)
    image[3, 3] = 255

    denoised = apply_median_denoise(image, kernel_size=3)

    assert denoised[3, 3] == 0
    assert np.count_nonzero(denoised) == 0


def test_median_denoising_preserves_shape_and_dtype() -> None:
    image = _low_contrast_image()

    denoised = apply_median_denoise(image, kernel_size=5)

    assert denoised.shape == image.shape
    assert denoised.dtype == np.uint8


@pytest.mark.parametrize("kernel_size", (-3, 0, 1, 2, 4))
def test_median_denoising_rejects_invalid_kernel(kernel_size: int) -> None:
    with pytest.raises(ValueError):
        apply_median_denoise(_low_contrast_image(), kernel_size=kernel_size)


@pytest.mark.parametrize("kernel_size", (True, 3.0, "3"))
def test_median_denoising_rejects_non_integer_kernel(kernel_size: object) -> None:
    with pytest.raises(TypeError):
        apply_median_denoise(
            _low_contrast_image(),
            kernel_size=kernel_size,  # type: ignore[arg-type]
        )


def test_otsu_is_binary_and_returns_global_threshold() -> None:
    image = np.vstack(
        (
            np.full((8, 16), 30, dtype=np.uint8),
            np.full((8, 16), 220, dtype=np.uint8),
        )
    )

    binary, threshold = threshold_image(image, OtsuThresholdConfig())

    assert set(np.unique(binary)).issubset({0, 255})
    assert threshold is not None
    assert 0 <= threshold <= 255


def test_otsu_is_deterministic() -> None:
    image = _low_contrast_image()

    first = threshold_image(image, OtsuThresholdConfig())
    second = threshold_image(image, OtsuThresholdConfig())

    assert first[1] == second[1]
    assert first[0].tobytes() == second[0].tobytes()


def test_adaptive_gaussian_is_binary_and_deterministic() -> None:
    image = _low_contrast_image()
    config = AdaptiveGaussianThresholdConfig(block_size=7, constant=1.5)

    first = threshold_image(image, config)
    second = threshold_image(image, config)

    assert first[1] is None
    assert second[1] is None
    assert set(np.unique(first[0])).issubset({0, 255})
    assert first[0].tobytes() == second[0].tobytes()


@pytest.mark.parametrize("block_size", (-3, 0, 1, 2, 10))
def test_adaptive_gaussian_rejects_invalid_block_size(block_size: int) -> None:
    with pytest.raises(ValueError):
        AdaptiveGaussianThresholdConfig(block_size=block_size)


@pytest.mark.parametrize("block_size", (True, 3.0, "3"))
def test_adaptive_gaussian_rejects_non_integer_block_size(
    block_size: object,
) -> None:
    with pytest.raises(TypeError):
        AdaptiveGaussianThresholdConfig(block_size=block_size)  # type: ignore[arg-type]


@pytest.mark.parametrize("constant", (float("inf"), float("-inf"), float("nan")))
def test_adaptive_gaussian_rejects_non_finite_constant(constant: float) -> None:
    with pytest.raises(ValueError):
        AdaptiveGaussianThresholdConfig(constant=constant)


def test_threshold_rejects_unknown_configuration() -> None:
    with pytest.raises(TypeError):
        threshold_image(_low_contrast_image(), object())  # type: ignore[arg-type]


def test_explicit_dark_on_light_preserves_canonical_binary() -> None:
    canonical = _canonical_binary()

    normalized, resolved = normalize_binary_polarity(
        canonical,
        PolarityMode.DARK_ON_LIGHT,
    )

    assert resolved is PolarityMode.DARK_ON_LIGHT
    assert np.array_equal(normalized, canonical)
    assert normalized is not canonical


def test_explicit_light_on_dark_inverts_to_canonical_binary() -> None:
    canonical = _canonical_binary()
    inverted = np.subtract(255, canonical, dtype=np.uint8)

    normalized, resolved = normalize_binary_polarity(
        inverted,
        PolarityMode.LIGHT_ON_DARK,
    )

    assert resolved is PolarityMode.LIGHT_ON_DARK
    assert np.array_equal(normalized, canonical)


def test_auto_polarity_preserves_light_border() -> None:
    canonical = _canonical_binary()

    normalized, resolved = normalize_binary_polarity(canonical)

    assert resolved is PolarityMode.DARK_ON_LIGHT
    assert np.array_equal(normalized, canonical)


def test_auto_polarity_inverts_dark_border() -> None:
    canonical = _canonical_binary()
    inverted = np.subtract(255, canonical, dtype=np.uint8)

    normalized, resolved = normalize_binary_polarity(inverted)

    assert resolved is PolarityMode.LIGHT_ON_DARK
    assert np.array_equal(normalized, canonical)


def test_auto_polarity_tie_defaults_to_light_background() -> None:
    tied_border = np.array([[0, 255]], dtype=np.uint8)

    normalized, resolved = normalize_binary_polarity(tied_border)

    assert resolved is PolarityMode.DARK_ON_LIGHT
    assert np.array_equal(normalized, tied_border)


def test_auto_polarity_documents_tightly_cropped_limitation() -> None:
    assert normalize_binary_polarity.__doc__ is not None
    assert "tightly cropped" in normalize_binary_polarity.__doc__


def test_polarity_rejects_non_binary_pixels() -> None:
    with pytest.raises(ValueError):
        normalize_binary_polarity(np.array([[0, 127, 255]], dtype=np.uint8))


def test_polarity_rejects_unknown_mode() -> None:
    with pytest.raises(TypeError):
        normalize_binary_polarity(
            _canonical_binary(),
            "auto",  # type: ignore[arg-type]
        )


def test_preprocessing_config_rejects_invalid_component_types() -> None:
    with pytest.raises(TypeError):
        PreprocessingConfig(clahe=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PreprocessingConfig(median=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PreprocessingConfig(threshold=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PreprocessingConfig(polarity="auto")  # type: ignore[arg-type]


def _nondefault_pipeline_config() -> PreprocessingConfig:
    return PreprocessingConfig(
        clahe=ClaheConfig(clip_limit=1.5, tile_grid_size=(4, 4)),
        median=MedianDenoiseConfig(kernel_size=3),
        threshold=AdaptiveGaussianThresholdConfig(block_size=7, constant=1.0),
        polarity=PolarityMode.DARK_ON_LIGHT,
    )


def test_pipeline_is_deterministic() -> None:
    image = _low_contrast_image()
    config = _nondefault_pipeline_config()

    first = preprocess(image, config)
    second = preprocess(image, config)

    assert first == second
    assert first.enhanced_grayscale.tobytes() == second.enhanced_grayscale.tobytes()
    assert first.binary_mask.tobytes() == second.binary_mask.tobytes()


def test_pipeline_uses_explicit_operation_order() -> None:
    image = _low_contrast_image()
    config = _nondefault_pipeline_config()
    expected_enhanced = apply_clahe(
        image,
        clip_limit=config.clahe.clip_limit,  # type: ignore[union-attr]
        tile_grid_size=config.clahe.tile_grid_size,  # type: ignore[union-attr]
    )
    expected_enhanced = apply_median_denoise(
        expected_enhanced,
        kernel_size=config.median.kernel_size,  # type: ignore[union-attr]
    )
    expected_binary, _ = threshold_image(expected_enhanced, config.threshold)
    expected_binary, _ = normalize_binary_polarity(
        expected_binary,
        config.polarity,
    )

    result = preprocess(image, config)

    assert np.array_equal(result.enhanced_grayscale, expected_enhanced)
    assert np.array_equal(result.binary_mask, expected_binary)
    assert tuple(operation.name for operation in result.operations) == (
        PREPROCESSING_ORDER
    )


def test_pipeline_metadata_matches_execution() -> None:
    result = preprocess(_low_contrast_image(), _nondefault_pipeline_config())

    assert result.threshold_method is ThresholdMethod.ADAPTIVE_GAUSSIAN
    assert result.selected_threshold is None
    assert result.requested_polarity is PolarityMode.DARK_ON_LIGHT
    assert result.resolved_polarity is PolarityMode.DARK_ON_LIGHT
    assert result.operations[0].parameter_dict() == {
        "clip_limit": 1.5,
        "tile_grid_size": (4, 4),
    }
    assert result.operations[2].parameter_dict() == {
        "method": "adaptive_gaussian",
        "block_size": 7,
        "constant": 1.0,
    }
    assert (
        result.enhanced_pixel_sha256
        == sha256(result.enhanced_grayscale.tobytes()).hexdigest()
    )
    assert (
        result.binary_pixel_sha256 == sha256(result.binary_mask.tobytes()).hexdigest()
    )


def test_pipeline_preserves_shape_dtype_and_input() -> None:
    image = _low_contrast_image()
    original = image.copy()

    result = preprocess(image)

    assert result.enhanced_grayscale.shape == image.shape
    assert result.binary_mask.shape == image.shape
    assert result.enhanced_grayscale.dtype == np.uint8
    assert result.binary_mask.dtype == np.uint8
    assert set(np.unique(result.binary_mask)).issubset({0, 255})
    assert np.array_equal(image, original)


def test_pipeline_can_disable_optional_enhancement_stages() -> None:
    image = _low_contrast_image()
    config = PreprocessingConfig(clahe=None, median=None)

    result = preprocess(image, config)

    assert np.array_equal(result.enhanced_grayscale, image)
    assert tuple(operation.name for operation in result.operations) == (
        "threshold",
        "polarity_normalization",
    )


def test_default_pipeline_records_otsu_threshold_and_auto_polarity() -> None:
    result = preprocess(_canonical_binary())

    assert result.threshold_method is ThresholdMethod.OTSU
    assert result.selected_threshold is not None
    assert result.requested_polarity is PolarityMode.AUTO
    assert result.resolved_polarity is PolarityMode.DARK_ON_LIGHT


def test_result_arrays_are_read_only() -> None:
    result = preprocess(_canonical_binary())

    assert not result.enhanced_grayscale.flags.writeable
    assert not result.binary_mask.flags.writeable
    with pytest.raises(ValueError):
        result.enhanced_grayscale[0, 0] = 0
    with pytest.raises(ValueError):
        result.binary_mask[0, 0] = 0


@pytest.mark.parametrize("stem", PREPROCESSED_STEMS)
def test_committed_preprocessed_fixture_has_safe_provenance(stem: str) -> None:
    metadata_path = SAMPLE_ROOT / "preprocessed" / f"{stem}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source_stem = metadata["source_degraded_fixture"]
    source_png_path = SAMPLE_ROOT / "degraded" / f"{source_stem}.png"
    source_metadata_path = source_png_path.with_suffix(".json")
    gray_path = SAMPLE_ROOT / "preprocessed" / f"{stem}-gray.png"
    binary_path = SAMPLE_ROOT / "preprocessed" / f"{stem}-binary.png"

    assert source_png_path.is_file()
    assert source_metadata_path.is_file()
    source_metadata = json.loads(source_metadata_path.read_text(encoding="utf-8"))
    with Image.open(source_png_path) as source_image:
        source = np.asarray(source_image, dtype=np.uint8)
    assert sha256(source.tobytes()).hexdigest() == metadata["source_pixel_sha256"]
    assert metadata["source_pixel_sha256"] == source_metadata["pixel_sha256"]

    with Image.open(gray_path) as gray_image:
        gray = np.asarray(gray_image, dtype=np.uint8)
        assert gray_image.mode == "L"
        assert not gray_image.getexif()
        assert gray_image.info == {}
    with Image.open(binary_path) as binary_image:
        binary = np.asarray(binary_image, dtype=np.uint8)
        assert binary_image.mode == "L"
        assert not binary_image.getexif()
        assert binary_image.info == {}

    expected_shape = (metadata["height"], metadata["width"])
    assert gray.shape == expected_shape
    assert binary.shape == expected_shape
    assert sha256(gray.tobytes()).hexdigest() == metadata["enhanced_pixel_sha256"]
    assert sha256(binary.tobytes()).hexdigest() == metadata["binary_pixel_sha256"]
    assert set(np.unique(binary)).issubset({0, 255})
    assert [operation["name"] for operation in metadata["operations"]] == list(
        PREPROCESSING_ORDER
    )
    serialized = json.dumps(metadata, sort_keys=True)
    assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", serialized)
    assert not any(
        forbidden in key.lower()
        for key in metadata
        for forbidden in ("path", "user", "machine", "timestamp", "environment")
    )


def test_preprocessed_sample_set_matches_controlled_degraded_sources() -> None:
    metadata_files = sorted((SAMPLE_ROOT / "preprocessed").glob("*.json"))
    degraded_sources = {path.stem for path in (SAMPLE_ROOT / "degraded").glob("*.png")}
    recorded_sources = {
        json.loads(path.read_text(encoding="utf-8"))["source_degraded_fixture"]
        for path in metadata_files
    }

    assert len(metadata_files) == 3
    assert recorded_sources == degraded_sources

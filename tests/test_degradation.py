from __future__ import annotations

import json
from collections.abc import Callable
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from datamatrix_reconstruction.degradation import (
    OPERATION_ORDER,
    BrightnessConfig,
    ContrastConfig,
    DegradationConfig,
    GaussianBlurConfig,
    GaussianNoiseConfig,
    OcclusionConfig,
    adjust_brightness,
    adjust_contrast,
    apply_degradations,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_occlusion,
)
from datamatrix_reconstruction.types import BoundingBox

ImageOperation = Callable[[npt.NDArray[np.uint8]], object]
SAMPLE_ROOT = Path(__file__).parents[1] / "data" / "sample"
DEGRADED_STEMS = (
    "portfolio-fixture-003-controlled",
    "synthetic-dm-001-controlled",
    "synthetic-dm-002-controlled",
)


def _checkerboard(size: int = 12) -> npt.NDArray[np.uint8]:
    rows, columns = np.indices((size, size))
    return ((rows + columns) % 2 * 255).astype(np.uint8)


PUBLIC_OPERATIONS: tuple[pytest.ParameterSet, ...] = (
    pytest.param(lambda image: apply_gaussian_blur(image), id="blur"),
    pytest.param(
        lambda image: apply_gaussian_noise(
            image,
            standard_deviation=2,
            seed=1,
        ),
        id="noise",
    ),
    pytest.param(lambda image: adjust_contrast(image, factor=0.8), id="contrast"),
    pytest.param(lambda image: adjust_brightness(image, shift=5), id="brightness"),
    pytest.param(
        lambda image: apply_occlusion(image, BoundingBox(0, 0, 1, 1)),
        id="occlusion",
    ),
    pytest.param(
        lambda image: apply_degradations(image, DegradationConfig()),
        id="composition",
    ),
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
def test_public_operations_do_not_mutate_input(operation: ImageOperation) -> None:
    image = _checkerboard(6)
    original = image.copy()

    operation(image)

    assert np.array_equal(image, original)


def test_blur_preserves_shape_and_dtype_and_changes_edges() -> None:
    image = _checkerboard()

    blurred = apply_gaussian_blur(image, kernel_size=5, sigma=1.1)

    assert blurred.shape == image.shape
    assert blurred.dtype == np.uint8
    assert not np.array_equal(blurred, image)


@pytest.mark.parametrize("kernel_size", (0, 2, -3))
def test_blur_rejects_invalid_kernel(kernel_size: int) -> None:
    with pytest.raises(ValueError):
        apply_gaussian_blur(_checkerboard(), kernel_size=kernel_size)


def test_blur_rejects_negative_sigma() -> None:
    with pytest.raises(ValueError):
        apply_gaussian_blur(_checkerboard(), sigma=-0.1)


def test_noise_same_seed_is_byte_identical() -> None:
    image = np.full((20, 20), 128, dtype=np.uint8)

    first = apply_gaussian_noise(image, standard_deviation=12, seed=1234)
    second = apply_gaussian_noise(image, standard_deviation=12, seed=1234)

    assert first.tobytes() == second.tobytes()


def test_noise_different_seeds_change_nonzero_noise() -> None:
    image = np.full((20, 20), 128, dtype=np.uint8)

    first = apply_gaussian_noise(image, standard_deviation=12, seed=1)
    second = apply_gaussian_noise(image, standard_deviation=12, seed=2)

    assert not np.array_equal(first, second)


def test_zero_noise_is_an_exact_copy() -> None:
    image = _checkerboard()

    output = apply_gaussian_noise(image, standard_deviation=0, seed=123)

    assert np.array_equal(output, image)
    assert output is not image


def test_noise_rejects_negative_standard_deviation() -> None:
    with pytest.raises(ValueError):
        apply_gaussian_noise(_checkerboard(), standard_deviation=-1, seed=1)


def test_noise_clips_without_overflow_or_underflow() -> None:
    image = np.array([[0, 250]], dtype=np.uint8)

    darker = apply_gaussian_noise(image, standard_deviation=0, mean=-20)
    brighter = apply_gaussian_noise(image, standard_deviation=0, mean=20)

    assert darker.tolist() == [[0, 230]]
    assert brighter.tolist() == [[20, 255]]


def test_noise_does_not_pollute_legacy_global_rng() -> None:
    before = np.random.get_state()

    apply_gaussian_noise(_checkerboard(), standard_deviation=4, seed=99)

    after = np.random.get_state()
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_contrast_factor_one_is_identical() -> None:
    image = _checkerboard()

    output = adjust_contrast(image, factor=1)

    assert np.array_equal(output, image)
    assert output is not image


def test_reduced_contrast_reduces_intensity_spread() -> None:
    image = np.array([[0, 64, 192, 255]], dtype=np.uint8)

    output = adjust_contrast(image, factor=0.5)

    assert np.ptp(output) < np.ptp(image)


def test_contrast_rejects_negative_factor() -> None:
    with pytest.raises(ValueError):
        adjust_contrast(_checkerboard(), factor=-0.1)


def test_brightness_supports_positive_and_negative_shifts() -> None:
    image = np.array([[20, 100, 240]], dtype=np.uint8)

    assert adjust_brightness(image, shift=15).tolist() == [[35, 115, 255]]
    assert adjust_brightness(image, shift=-30).tolist() == [[0, 70, 210]]


def test_occlusion_changes_exact_region_only() -> None:
    image = np.arange(36, dtype=np.uint8).reshape((6, 6))
    box = BoundingBox(x=2, y=1, width=3, height=2)

    output = apply_occlusion(image, box, fill_value=200)
    expected = image.copy()
    expected[1:3, 2:5] = 200

    assert np.array_equal(output, expected)


def test_multiple_occlusions_are_supported() -> None:
    image = np.zeros((5, 5), dtype=np.uint8)
    boxes = (BoundingBox(0, 0, 2, 2), BoundingBox(3, 3, 2, 2))

    output = apply_occlusion(image, boxes)

    assert np.all(output[0:2, 0:2] == 255)
    assert np.all(output[3:5, 3:5] == 255)
    assert output[2, 2] == 0


def test_occlusion_rejects_out_of_bounds_box() -> None:
    with pytest.raises(ValueError):
        apply_occlusion(
            np.zeros((5, 5), dtype=np.uint8),
            BoundingBox(x=4, y=4, width=2, height=1),
        )


@pytest.mark.parametrize("fill_value", (-1, 256))
def test_occlusion_rejects_out_of_range_fill(fill_value: int) -> None:
    with pytest.raises(ValueError):
        apply_occlusion(
            np.zeros((5, 5), dtype=np.uint8),
            BoundingBox(0, 0, 1, 1),
            fill_value=fill_value,
        )


def test_occlusion_rejects_non_integer_fill() -> None:
    with pytest.raises(TypeError):
        apply_occlusion(
            np.zeros((5, 5), dtype=np.uint8),
            BoundingBox(0, 0, 1, 1),
            fill_value=1.5,  # type: ignore[arg-type]
        )


def _full_config() -> DegradationConfig:
    return DegradationConfig(
        contrast=ContrastConfig(factor=0.7),
        brightness=BrightnessConfig(shift=-8),
        blur=GaussianBlurConfig(kernel_size=3, sigma=0.8),
        noise=GaussianNoiseConfig(standard_deviation=5),
        occlusion=OcclusionConfig(
            boxes=(BoundingBox(2, 2, 3, 3),),
            fill_value=255,
        ),
    )


def test_composition_is_deterministic_for_same_config_and_seed() -> None:
    image = _checkerboard()

    first = apply_degradations(image, _full_config(), seed=700)
    second = apply_degradations(image, _full_config(), seed=700)

    assert first == second
    assert first.image.tobytes() == second.image.tobytes()


def test_composition_uses_explicit_operation_order() -> None:
    image = _checkerboard()
    config = _full_config()

    expected = adjust_contrast(
        image,
        factor=config.contrast.factor,  # type: ignore[union-attr]
        midpoint=config.contrast.midpoint,  # type: ignore[union-attr]
    )
    expected = adjust_brightness(
        expected,
        shift=config.brightness.shift,  # type: ignore[union-attr]
    )
    expected = apply_gaussian_blur(
        expected,
        kernel_size=config.blur.kernel_size,  # type: ignore[union-attr]
        sigma=config.blur.sigma,  # type: ignore[union-attr]
    )
    expected = apply_gaussian_noise(
        expected,
        standard_deviation=config.noise.standard_deviation,  # type: ignore[union-attr]
        mean=config.noise.mean,  # type: ignore[union-attr]
        seed=700,
    )
    expected = apply_occlusion(
        expected,
        config.occlusion.boxes,  # type: ignore[union-attr]
        fill_value=config.occlusion.fill_value,  # type: ignore[union-attr]
    )

    result = apply_degradations(image, config, seed=700)

    assert np.array_equal(result.image, expected)
    assert tuple(operation.name for operation in result.operations) == OPERATION_ORDER


def test_composition_metadata_matches_operations_and_pixels() -> None:
    result = apply_degradations(_checkerboard(), _full_config(), seed=51)

    assert result.seed == 51
    assert result.width == 12
    assert result.height == 12
    assert result.pixel_sha256 == sha256(result.image.tobytes()).hexdigest()
    assert result.operations[0].parameter_dict() == {
        "factor": 0.7,
        "midpoint": 127.5,
    }
    assert result.operations[3].parameter_dict()["bit_generator"] == "PCG64"


def test_seed_is_ignored_without_stochastic_operation() -> None:
    config = DegradationConfig(contrast=ContrastConfig(factor=0.8))

    first = apply_degradations(_checkerboard(), config, seed=1)
    second = apply_degradations(_checkerboard(), config, seed=2)

    assert first == second
    assert first.seed is None
    assert second.seed is None


def _config_from_metadata(metadata: dict[str, object]) -> DegradationConfig:
    operation_data = {
        operation["name"]: operation["parameters"]
        for operation in metadata["operations"]  # type: ignore[union-attr]
    }
    contrast = operation_data.get("contrast")
    brightness = operation_data.get("brightness")
    blur = operation_data.get("gaussian_blur")
    noise = operation_data.get("gaussian_noise")
    occlusion = operation_data.get("occlusion")
    return DegradationConfig(
        contrast=ContrastConfig(**contrast) if contrast else None,  # type: ignore[arg-type]
        brightness=(
            BrightnessConfig(**brightness) if brightness else None  # type: ignore[arg-type]
        ),
        blur=GaussianBlurConfig(**blur) if blur else None,  # type: ignore[arg-type]
        noise=GaussianNoiseConfig(
            standard_deviation=noise["standard_deviation"],  # type: ignore[index]
            mean=noise["mean"],  # type: ignore[index]
        )
        if noise
        else None,
        occlusion=OcclusionConfig(
            boxes=tuple(
                BoundingBox(*box)
                for box in occlusion["boxes"]  # type: ignore[index]
            ),
            fill_value=occlusion["fill_value"],  # type: ignore[index]
        )
        if occlusion
        else None,
    )


def _serialized_operations(result: object) -> list[dict[str, object]]:
    operations = result.operations  # type: ignore[attr-defined]
    return [
        {
            "name": operation.name,
            "parameters": json.loads(
                json.dumps(operation.parameter_dict(), sort_keys=True)
            ),
        }
        for operation in operations
    ]


@pytest.mark.parametrize("stem", DEGRADED_STEMS)
def test_committed_degraded_fixture_reproduces_exact_pixels(stem: str) -> None:
    metadata_path = SAMPLE_ROOT / "degraded" / f"{stem}.json"
    png_path = metadata_path.with_suffix(".png")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source_path = SAMPLE_ROOT / "clean" / f"{metadata['source_fixture']}.png"
    with Image.open(source_path) as source_image:
        source = np.asarray(source_image, dtype=np.uint8)
    config = _config_from_metadata(metadata)

    result = apply_degradations(source, config, seed=metadata["seed"])

    with Image.open(png_path) as degraded_image:
        committed = np.asarray(degraded_image, dtype=np.uint8)
        assert degraded_image.mode == "L"
        assert not degraded_image.getexif()
        assert degraded_image.info == {}
    assert np.array_equal(result.image, committed)
    assert result.image.tobytes() == committed.tobytes()
    regenerated_png = BytesIO()
    with Image.fromarray(result.image) as regenerated_image:
        regenerated_image.save(
            regenerated_png,
            format="PNG",
            optimize=False,
            compress_level=9,
        )
    assert regenerated_png.getvalue() == png_path.read_bytes()
    assert result.pixel_sha256 == metadata["pixel_sha256"]
    assert sha256(source.tobytes()).hexdigest() == metadata["source_pixel_sha256"]
    assert _serialized_operations(result) == metadata["operations"]
    assert result.seed == metadata["seed"]

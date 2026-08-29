from __future__ import annotations

import inspect

import numpy as np
import pytest

import datamatrix_reconstruction.pipeline as pipeline_module
from datamatrix_reconstruction.degradation import (
    DegradationConfig,
    GaussianBlurConfig,
    GaussianNoiseConfig,
    apply_degradations,
)
from datamatrix_reconstruction.geometry import (
    InterpolationMode,
    OrderedCorners,
    rotate_image,
)
from datamatrix_reconstruction.grid import extract_reference_grid, module_error_rate
from datamatrix_reconstruction.pipeline import (
    RecoveryConfig,
    RecoveryError,
    RecoveryStage,
    recover_rectified,
    recover_with_known_corners,
)
from datamatrix_reconstruction.synthetic import generate_fixture
from datamatrix_reconstruction.types import ImageShape, Point


def _reference(fixture: object) -> object:
    full = extract_reference_grid(fixture.pixels, fixture.metadata.scale).values
    active_rows = np.flatnonzero(np.any(full, axis=1))
    active_columns = np.flatnonzero(np.any(full, axis=0))
    return type(
        extract_reference_grid(fixture.pixels, fixture.metadata.scale)
    ).from_array(
        full[
            int(active_rows[0]) : int(active_rows[-1]) + 1,
            int(active_columns[0]) : int(active_columns[-1]) + 1,
        ]
    )


def _corners(image: np.ndarray) -> OrderedCorners:
    height, width = image.shape
    return OrderedCorners(
        Point(0.0, 0.0),
        Point(float(width - 1), 0.0),
        Point(float(width - 1), float(height - 1)),
        Point(0.0, float(height - 1)),
    )


def test_clean_rectified_recovery_is_exact_and_traceable() -> None:
    fixture = generate_fixture("PIPELINE-CLEAN-001", scale=6)

    result = recover_rectified(
        fixture.pixels,
        RecoveryConfig(validate_with_decoder=True),
    )

    assert result.inference.grid_shape == _reference(fixture).shape
    assert module_error_rate(_reference(fixture), result.module_grid) == 0.0
    assert result.inference.orientation_degrees == 0
    assert result.inference.finder_pattern.overall == 1.0
    assert (
        result.decode_at(RecoveryStage.RECONSTRUCTED).text == fixture.metadata.payload
    )
    assert not result.reconstructed_image.flags.writeable


def test_degraded_rectified_recovery_is_exact() -> None:
    fixture = generate_fixture("PIPELINE-DEGRADED-001", scale=6)
    degraded = apply_degradations(
        fixture.pixels,
        DegradationConfig(
            blur=GaussianBlurConfig(kernel_size=3, sigma=0.8),
            noise=GaussianNoiseConfig(standard_deviation=8.0),
        ),
        seed=7701,
    )

    result = recover_rectified(degraded.image)

    assert result.inference.grid_shape == _reference(fixture).shape
    assert module_error_rate(_reference(fixture), result.module_grid) == 0.0


def test_known_corner_geometry_path_requires_and_uses_caller_corners() -> None:
    fixture = generate_fixture("PIPELINE-GEOMETRY-001", scale=6)
    transformed = rotate_image(
        fixture.pixels,
        23.0,
        interpolation=InterpolationMode.LINEAR,
        tracked_corners=_corners(fixture.pixels),
    )

    result = recover_with_known_corners(
        transformed.image,
        transformed.transform.destination_corners,
        ImageShape(
            height=fixture.metadata.height,
            width=fixture.metadata.width,
        ),
    )

    assert result.rectification is not None
    assert (
        result.rectification.source_corners == transformed.transform.destination_corners
    )
    assert result.inference.grid_shape == _reference(fixture).shape
    assert module_error_rate(_reference(fixture), result.module_grid) == 0.0


def test_inference_rejection_propagates_with_preprocessing_evidence() -> None:
    blank = np.full((64, 64), 255, dtype=np.uint8)

    with pytest.raises(RecoveryError) as caught:
        recover_rectified(blank)

    assert caught.value.stage is RecoveryStage.GRID_INFERENCE
    assert caught.value.preprocessing is not None
    assert "dark foreground" in str(caught.value)


def test_pipeline_never_supplies_expected_grid_or_orientation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = generate_fixture("PIPELINE-NO-HINTS-001", scale=6)
    original = pipeline_module.infer_module_grid
    calls: list[tuple[np.ndarray, object]] = []

    def observed(binary: np.ndarray, config: object) -> object:
        calls.append((binary, config))
        return original(binary, config)

    monkeypatch.setattr(pipeline_module, "infer_module_grid", observed)

    recover_rectified(fixture.pixels)

    assert len(calls) == 1
    assert len(inspect.signature(observed).parameters) == 2
    assert not hasattr(RecoveryConfig(), "expected_grid")
    assert not hasattr(RecoveryConfig(), "expected_orientation")

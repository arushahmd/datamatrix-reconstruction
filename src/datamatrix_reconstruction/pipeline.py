"""Integrated, traceable recovery paths for one approximately rectified symbol."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256

from ._images import ImageArray, validated_grayscale_copy
from .decoding import DecodeResult, decode_datamatrix
from .geometry import (
    InterpolationMode,
    OrderedCorners,
    RectificationResult,
    rectify_perspective,
)
from .grid import ModuleGrid, render_module_grid
from .inference import (
    DEFAULT_GRID_INFERENCE_CONFIG,
    GridInferenceConfig,
    GridInferenceError,
    GridInferenceResult,
    infer_module_grid,
)
from .preprocessing import (
    PreprocessingConfig,
    PreprocessingResult,
    preprocess,
)
from .types import ImageShape

DECODE_QUIET_ZONE_MODULES = 1

__all__ = (
    "DECODE_QUIET_ZONE_MODULES",
    "RecoveryConfig",
    "RecoveryError",
    "RecoveryResult",
    "RecoveryStage",
    "StageDecodeResult",
    "recover_rectified",
    "recover_with_known_corners",
)


class RecoveryStage(StrEnum):
    """Named recovery outputs and failure boundaries."""

    INPUT = "input"
    RECTIFIED = "rectified"
    PREPROCESSED = "preprocessed"
    GRID_INFERENCE = "grid_inference"
    RECONSTRUCTED = "reconstructed"
    DECODING = "decoding"


@dataclass(frozen=True, slots=True)
class RecoveryConfig:
    """Composition configuration with no expected grid or orientation hints."""

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    inference: GridInferenceConfig = field(
        default_factory=lambda: DEFAULT_GRID_INFERENCE_CONFIG
    )
    validate_with_decoder: bool = False
    decode_quiet_zone_modules: int = DECODE_QUIET_ZONE_MODULES

    def __post_init__(self) -> None:
        if not isinstance(self.preprocessing, PreprocessingConfig):
            raise TypeError("preprocessing must be a PreprocessingConfig")
        if not isinstance(self.inference, GridInferenceConfig):
            raise TypeError("inference must be a GridInferenceConfig")
        if not isinstance(self.validate_with_decoder, bool):
            raise TypeError("validate_with_decoder must be a boolean")
        if isinstance(self.decode_quiet_zone_modules, bool) or not isinstance(
            self.decode_quiet_zone_modules, int
        ):
            raise TypeError("decode_quiet_zone_modules must be an integer")
        if self.decode_quiet_zone_modules < DECODE_QUIET_ZONE_MODULES:
            raise ValueError("DataMatrix decode padding must be at least one module")


@dataclass(frozen=True, slots=True)
class StageDecodeResult:
    """External decode outcome tied to an exact pipeline stage."""

    stage: RecoveryStage
    result: DecodeResult

    def __post_init__(self) -> None:
        if self.stage not in (
            RecoveryStage.INPUT,
            RecoveryStage.PREPROCESSED,
            RecoveryStage.RECONSTRUCTED,
        ):
            raise ValueError(
                "decode stage must be input, preprocessed, or reconstructed"
            )
        if not isinstance(self.result, DecodeResult):
            raise TypeError("result must be a DecodeResult")


class RecoveryError(RuntimeError):
    """Failure with its exact stage and any safe partial recovery evidence."""

    def __init__(
        self,
        stage: RecoveryStage,
        message: str,
        *,
        rectification: RectificationResult | None = None,
        preprocessing: PreprocessingResult | None = None,
        decode_results: tuple[StageDecodeResult, ...] = (),
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.rectification = rectification
        self.preprocessing = preprocessing
        self.decode_results = decode_results


@dataclass(frozen=True, slots=True)
class RecoveryResult:
    """Immutable recovery output and the evidence supporting it."""

    input_pixel_sha256: str
    rectification: RectificationResult | None
    preprocessing: PreprocessingResult
    inference: GridInferenceResult
    decode_results: tuple[StageDecodeResult, ...]

    def __post_init__(self) -> None:
        if len(self.input_pixel_sha256) != 64:
            raise ValueError("input_pixel_sha256 must be a SHA-256 digest")
        if self.rectification is not None and not isinstance(
            self.rectification, RectificationResult
        ):
            raise TypeError("rectification must be a RectificationResult or None")
        if not isinstance(self.preprocessing, PreprocessingResult):
            raise TypeError("preprocessing must be a PreprocessingResult")
        if not isinstance(self.inference, GridInferenceResult):
            raise TypeError("inference must be a GridInferenceResult")
        if any(not isinstance(item, StageDecodeResult) for item in self.decode_results):
            raise TypeError("decode_results must contain StageDecodeResult values")

    @property
    def module_grid(self) -> ModuleGrid:
        """Return the inferred and reconstructed symbol cells."""
        return self.inference.module_grid

    @property
    def reconstructed_image(self) -> ImageArray:
        """Return the symbol rendering without decoder-only quiet-zone padding."""
        return self.inference.reconstructed_image

    def decode_at(self, stage: RecoveryStage) -> DecodeResult | None:
        """Return the optional decode result for a named output stage."""
        for item in self.decode_results:
            if item.stage is stage:
                return item.result
        return None


def _decode_stage(
    stage: RecoveryStage,
    image: ImageArray,
    *,
    is_pure: bool,
) -> StageDecodeResult:
    return StageDecodeResult(
        stage=stage,
        result=decode_datamatrix(image, is_pure=is_pure),
    )


def _recover_prepared(
    original: ImageArray,
    prepared: ImageArray,
    config: RecoveryConfig,
    *,
    rectification: RectificationResult | None,
) -> RecoveryResult:
    decode_results: list[StageDecodeResult] = []
    if config.validate_with_decoder:
        decode_results.append(
            _decode_stage(RecoveryStage.INPUT, original, is_pure=False)
        )
    try:
        preprocessing = preprocess(prepared, config.preprocessing)
    except Exception as error:
        raise RecoveryError(
            RecoveryStage.PREPROCESSED,
            f"preprocessing failed: {error}",
            rectification=rectification,
            decode_results=tuple(decode_results),
        ) from error
    if config.validate_with_decoder:
        decode_results.append(
            _decode_stage(
                RecoveryStage.PREPROCESSED,
                preprocessing.binary_mask,
                is_pure=False,
            )
        )
    try:
        inference = infer_module_grid(preprocessing.binary_mask, config.inference)
    except GridInferenceError as error:
        raise RecoveryError(
            RecoveryStage.GRID_INFERENCE,
            str(error),
            rectification=rectification,
            preprocessing=preprocessing,
            decode_results=tuple(decode_results),
        ) from error
    if config.validate_with_decoder:
        padded = render_module_grid(
            inference.module_grid,
            pixels_per_cell=config.inference.render_pixels_per_module,
            padding_cells=config.decode_quiet_zone_modules,
        )
        decode_results.append(
            _decode_stage(RecoveryStage.RECONSTRUCTED, padded, is_pure=True)
        )
    input_bytes = original.tobytes(order="C")
    return RecoveryResult(
        input_pixel_sha256=sha256(input_bytes).hexdigest(),
        rectification=rectification,
        preprocessing=preprocessing,
        inference=inference,
        decode_results=tuple(decode_results),
    )


def recover_rectified(
    image: ImageArray,
    config: RecoveryConfig | None = None,
) -> RecoveryResult:
    """Recover one approximately fronto-parallel grayscale DataMatrix symbol."""
    original = validated_grayscale_copy(image)
    selected = RecoveryConfig() if config is None else config
    if not isinstance(selected, RecoveryConfig):
        raise TypeError("config must be a RecoveryConfig")
    return _recover_prepared(original, original, selected, rectification=None)


def recover_with_known_corners(
    image: ImageArray,
    source_corners: OrderedCorners,
    output_shape: ImageShape,
    config: RecoveryConfig | None = None,
    *,
    interpolation: InterpolationMode = InterpolationMode.LINEAR,
    fill_value: int = 255,
) -> RecoveryResult:
    """Recover after rectifying a caller-supplied four-corner region.

    The function does not locate the symbol or estimate corners.  The supplied
    region should rectify to one symbol plus its surrounding light quiet zone.
    """
    original = validated_grayscale_copy(image)
    selected = RecoveryConfig() if config is None else config
    if not isinstance(selected, RecoveryConfig):
        raise TypeError("config must be a RecoveryConfig")
    try:
        rectification = rectify_perspective(
            original,
            source_corners,
            output_shape,
            interpolation=interpolation,
            fill_value=fill_value,
        )
    except Exception as error:
        raise RecoveryError(
            RecoveryStage.RECTIFIED,
            f"known-corner rectification failed: {error}",
        ) from error
    return _recover_prepared(
        original,
        rectification.image,
        selected,
        rectification=rectification,
    )

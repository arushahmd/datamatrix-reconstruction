"""Deterministic preprocessing for two-dimensional grayscale images.

The default pipeline applies CLAHE, median denoising, Otsu thresholding, and
border-based polarity normalization in that explicit order. Auto polarity
assumes the image border represents background or quiet-zone pixels; it can be
wrong for tightly cropped symbols or arbitrary scenes without such a border.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from math import isfinite
from typing import ClassVar, Literal, TypeAlias

import cv2
import numpy as np

from ._images import ImageArray, validated_grayscale_copy

PreprocessingOperationName: TypeAlias = Literal[
    "clahe",
    "median_denoise",
    "threshold",
    "polarity_normalization",
]
PreprocessingParameterValue: TypeAlias = int | float | str | tuple[int, int]

PREPROCESSING_ORDER: tuple[PreprocessingOperationName, ...] = (
    "clahe",
    "median_denoise",
    "threshold",
    "polarity_normalization",
)

__all__ = (
    "PREPROCESSING_ORDER",
    "AdaptiveGaussianThresholdConfig",
    "AppliedPreprocessing",
    "ClaheConfig",
    "ImageArray",
    "MedianDenoiseConfig",
    "OtsuThresholdConfig",
    "PolarityMode",
    "PreprocessingConfig",
    "PreprocessingResult",
    "ThresholdConfig",
    "ThresholdMethod",
    "apply_clahe",
    "apply_median_denoise",
    "normalize_binary_polarity",
    "preprocess",
    "threshold_image",
)


class ThresholdMethod(StrEnum):
    """Supported thresholding algorithms."""

    OTSU = "otsu"
    ADAPTIVE_GAUSSIAN = "adaptive_gaussian"


class PolarityMode(StrEnum):
    """Expected source polarity before canonical normalization."""

    DARK_ON_LIGHT = "dark_on_light"
    LIGHT_ON_DARK = "light_on_dark"
    AUTO = "auto"


def _finite_float(name: str, value: int | float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    normalized = float(value)
    if not isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


@dataclass(frozen=True, slots=True)
class ClaheConfig:
    """CLAHE parameters; grid size is ``(columns, rows)``."""

    clip_limit: float = 2.0
    tile_grid_size: tuple[int, int] = (8, 8)

    def __post_init__(self) -> None:
        clip_limit = _finite_float("clip_limit", self.clip_limit)
        if clip_limit <= 0:
            raise ValueError("clip_limit must be positive")
        if not isinstance(self.tile_grid_size, tuple):
            raise TypeError("tile_grid_size must be a tuple of two integers")
        if len(self.tile_grid_size) != 2:
            raise ValueError("tile_grid_size must contain two dimensions")
        columns = _positive_integer("tile_grid_size[0]", self.tile_grid_size[0])
        rows = _positive_integer("tile_grid_size[1]", self.tile_grid_size[1])
        object.__setattr__(self, "clip_limit", clip_limit)
        object.__setattr__(self, "tile_grid_size", (columns, rows))


@dataclass(frozen=True, slots=True)
class MedianDenoiseConfig:
    """Median-filter parameters; kernel size must be odd and greater than one."""

    kernel_size: int = 3

    def __post_init__(self) -> None:
        kernel_size = _positive_integer("kernel_size", self.kernel_size)
        if kernel_size <= 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd and greater than one")


@dataclass(frozen=True, slots=True)
class OtsuThresholdConfig:
    """Global Otsu thresholding configuration."""

    method: ClassVar[ThresholdMethod] = ThresholdMethod.OTSU


@dataclass(frozen=True, slots=True)
class AdaptiveGaussianThresholdConfig:
    """Adaptive Gaussian thresholding configuration."""

    block_size: int = 11
    constant: float = 2.0
    method: ClassVar[ThresholdMethod] = ThresholdMethod.ADAPTIVE_GAUSSIAN

    def __post_init__(self) -> None:
        block_size = _positive_integer("block_size", self.block_size)
        if block_size <= 1 or block_size % 2 == 0:
            raise ValueError("block_size must be odd and greater than one")
        object.__setattr__(self, "constant", _finite_float("constant", self.constant))


ThresholdConfig: TypeAlias = OtsuThresholdConfig | AdaptiveGaussianThresholdConfig


@dataclass(frozen=True, slots=True)
class PreprocessingConfig:
    """Operations applied in ``PREPROCESSING_ORDER``.

    Defaults enable CLAHE with clip limit 2.0 and an 8x8 tile grid, median
    denoising with a 3x3 kernel, Otsu thresholding, and auto polarity.
    Set ``clahe`` or ``median`` to ``None`` to disable that optional stage.
    """

    clahe: ClaheConfig | None = field(default_factory=ClaheConfig)
    median: MedianDenoiseConfig | None = field(default_factory=MedianDenoiseConfig)
    threshold: ThresholdConfig = field(default_factory=OtsuThresholdConfig)
    polarity: PolarityMode = PolarityMode.AUTO

    def __post_init__(self) -> None:
        if self.clahe is not None and not isinstance(self.clahe, ClaheConfig):
            raise TypeError("clahe has an invalid configuration type")
        if self.median is not None and not isinstance(
            self.median,
            MedianDenoiseConfig,
        ):
            raise TypeError("median has an invalid configuration type")
        if not isinstance(
            self.threshold,
            (OtsuThresholdConfig, AdaptiveGaussianThresholdConfig),
        ):
            raise TypeError("threshold has an invalid configuration type")
        if not isinstance(self.polarity, PolarityMode):
            raise TypeError("polarity must be a PolarityMode")


@dataclass(frozen=True, slots=True)
class AppliedPreprocessing:
    """Portable metadata for one preprocessing operation."""

    name: PreprocessingOperationName
    parameters: tuple[tuple[str, PreprocessingParameterValue], ...]

    def parameter_dict(self) -> dict[str, PreprocessingParameterValue]:
        """Return a new dictionary representation of the parameters."""
        return dict(self.parameters)


@dataclass(frozen=True, slots=True)
class PreprocessingResult:
    """Immutable enhanced and binary pixels with portable operation metadata."""

    width: int
    height: int
    operations: tuple[AppliedPreprocessing, ...]
    threshold_method: ThresholdMethod
    selected_threshold: float | None
    requested_polarity: PolarityMode
    resolved_polarity: PolarityMode
    enhanced_pixel_sha256: str
    binary_pixel_sha256: str
    _enhanced_bytes: bytes = field(repr=False)
    _binary_bytes: bytes = field(repr=False)

    def __post_init__(self) -> None:
        for name, dimension in (("width", self.width), ("height", self.height)):
            if isinstance(dimension, bool) or not isinstance(dimension, int):
                raise TypeError(f"result {name} must be an integer")
            if dimension <= 0:
                raise ValueError(f"result {name} must be positive")
        if not isinstance(self.operations, tuple) or any(
            not isinstance(operation, AppliedPreprocessing)
            for operation in self.operations
        ):
            raise TypeError("operations must be a tuple of AppliedPreprocessing values")
        if not isinstance(self.threshold_method, ThresholdMethod):
            raise TypeError("threshold_method must be a ThresholdMethod")
        if not isinstance(self.requested_polarity, PolarityMode):
            raise TypeError("requested_polarity must be a PolarityMode")
        if not isinstance(self.resolved_polarity, PolarityMode):
            raise TypeError("resolved_polarity must be a PolarityMode")
        expected_length = self.width * self.height
        for name, pixels in (
            ("enhanced", self._enhanced_bytes),
            ("binary", self._binary_bytes),
        ):
            if not isinstance(pixels, bytes):
                raise TypeError(f"{name} result pixels must be bytes")
            if len(pixels) != expected_length:
                raise ValueError(f"{name} pixel length does not match dimensions")
        if sha256(self._enhanced_bytes).hexdigest() != self.enhanced_pixel_sha256:
            raise ValueError("enhanced pixels do not match their SHA-256")
        if sha256(self._binary_bytes).hexdigest() != self.binary_pixel_sha256:
            raise ValueError("binary pixels do not match their SHA-256")
        if not set(self._binary_bytes).issubset({0, 255}):
            raise ValueError("binary pixels must contain only 0 and 255")
        if self.threshold_method is ThresholdMethod.OTSU:
            if self.selected_threshold is None:
                raise ValueError("Otsu results require a selected threshold")
            selected_threshold = _finite_float(
                "selected_threshold",
                self.selected_threshold,
            )
            if not 0 <= selected_threshold <= 255:
                raise ValueError("selected threshold must be between 0 and 255")
            object.__setattr__(self, "selected_threshold", selected_threshold)
        elif self.selected_threshold is not None:
            raise ValueError("adaptive thresholding has no global threshold value")
        if self.resolved_polarity is PolarityMode.AUTO:
            raise ValueError("resolved polarity must be explicit")

    @property
    def enhanced_grayscale(self) -> ImageArray:
        """Return a read-only view of the enhanced grayscale pixels."""
        pixels = np.frombuffer(self._enhanced_bytes, dtype=np.uint8)
        return pixels.reshape((self.height, self.width))

    @property
    def binary_mask(self) -> ImageArray:
        """Return a read-only canonical binary mask."""
        pixels = np.frombuffer(self._binary_bytes, dtype=np.uint8)
        return pixels.reshape((self.height, self.width))


def _operation(
    name: PreprocessingOperationName,
    *parameters: tuple[str, PreprocessingParameterValue],
) -> AppliedPreprocessing:
    return AppliedPreprocessing(name=name, parameters=parameters)


def _binary_copy(image: ImageArray) -> ImageArray:
    binary = validated_grayscale_copy(image)
    if not np.logical_or(binary == 0, binary == 255).all():
        raise ValueError("binary image must contain only 0 and 255")
    return binary


def apply_clahe(
    image: ImageArray,
    *,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> ImageArray:
    """Apply optional local contrast enhancement using OpenCV CLAHE."""
    source = validated_grayscale_copy(image)
    config = ClaheConfig(clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    clahe = cv2.createCLAHE(
        clipLimit=config.clip_limit,
        tileGridSize=config.tile_grid_size,
    )
    enhanced = clahe.apply(source)
    return np.array(enhanced, dtype=np.uint8, copy=True, order="C")


def apply_median_denoise(
    image: ImageArray,
    *,
    kernel_size: int = 3,
) -> ImageArray:
    """Apply a square median filter with an odd kernel greater than one."""
    source = validated_grayscale_copy(image)
    config = MedianDenoiseConfig(kernel_size=kernel_size)
    denoised = cv2.medianBlur(source, config.kernel_size)
    return np.array(denoised, dtype=np.uint8, copy=True, order="C")


def threshold_image(
    image: ImageArray,
    config: ThresholdConfig | None = None,
) -> tuple[ImageArray, float | None]:
    """Threshold an image with Otsu or adaptive Gaussian thresholding."""
    source = validated_grayscale_copy(image)
    selected = OtsuThresholdConfig() if config is None else config
    if isinstance(selected, OtsuThresholdConfig):
        threshold_value, binary = cv2.threshold(
            source,
            0,
            255,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU,
        )
        return (
            np.array(binary, dtype=np.uint8, copy=True, order="C"),
            float(threshold_value),
        )
    if isinstance(selected, AdaptiveGaussianThresholdConfig):
        binary = cv2.adaptiveThreshold(
            source,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            selected.block_size,
            selected.constant,
        )
        return np.array(binary, dtype=np.uint8, copy=True, order="C"), None
    raise TypeError("config must be an Otsu or adaptive Gaussian configuration")


def _border_counts(binary: ImageArray) -> tuple[int, int]:
    border_mask = np.zeros(binary.shape, dtype=np.bool_)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True
    border = binary[border_mask]
    dark_count = int(np.count_nonzero(border == 0))
    light_count = int(np.count_nonzero(border == 255))
    return dark_count, light_count


def normalize_binary_polarity(
    image: ImageArray,
    mode: PolarityMode = PolarityMode.AUTO,
) -> tuple[ImageArray, PolarityMode]:
    """Normalize to dark foreground on light background.

    Auto mode treats the majority of border pixels as background. A dark border
    therefore causes inversion; a light border or tie does not. This quiet-zone
    assumption is intentionally simple and may fail for tightly cropped symbols.
    """
    binary = _binary_copy(image)
    if not isinstance(mode, PolarityMode):
        raise TypeError("mode must be a PolarityMode")
    resolved = mode
    if mode is PolarityMode.AUTO:
        dark_count, light_count = _border_counts(binary)
        resolved = (
            PolarityMode.LIGHT_ON_DARK
            if dark_count > light_count
            else PolarityMode.DARK_ON_LIGHT
        )
    if resolved is PolarityMode.LIGHT_ON_DARK:
        return np.subtract(255, binary, dtype=np.uint8), resolved
    return binary.copy(), resolved


def preprocess(
    image: ImageArray,
    config: PreprocessingConfig | None = None,
) -> PreprocessingResult:
    """Apply configured preprocessing in ``PREPROCESSING_ORDER``."""
    current = validated_grayscale_copy(image)
    selected = PreprocessingConfig() if config is None else config
    if not isinstance(selected, PreprocessingConfig):
        raise TypeError("config must be a PreprocessingConfig")
    operations: list[AppliedPreprocessing] = []

    if selected.clahe is not None:
        current = apply_clahe(
            current,
            clip_limit=selected.clahe.clip_limit,
            tile_grid_size=selected.clahe.tile_grid_size,
        )
        operations.append(
            _operation(
                "clahe",
                ("clip_limit", selected.clahe.clip_limit),
                ("tile_grid_size", selected.clahe.tile_grid_size),
            )
        )

    if selected.median is not None:
        current = apply_median_denoise(
            current,
            kernel_size=selected.median.kernel_size,
        )
        operations.append(
            _operation(
                "median_denoise",
                ("kernel_size", selected.median.kernel_size),
            )
        )

    enhanced = current.copy()
    binary, selected_threshold = threshold_image(current, selected.threshold)
    threshold_parameters: list[tuple[str, PreprocessingParameterValue]] = [
        ("method", selected.threshold.method.value)
    ]
    if isinstance(selected.threshold, OtsuThresholdConfig):
        if selected_threshold is None:
            raise RuntimeError("Otsu thresholding did not return a threshold")
        threshold_parameters.append(("selected_threshold", selected_threshold))
    else:
        threshold_parameters.extend(
            (
                ("block_size", selected.threshold.block_size),
                ("constant", selected.threshold.constant),
            )
        )
    operations.append(_operation("threshold", *threshold_parameters))

    binary, resolved_polarity = normalize_binary_polarity(
        binary,
        selected.polarity,
    )
    operations.append(
        _operation(
            "polarity_normalization",
            ("requested", selected.polarity.value),
            ("resolved", resolved_polarity.value),
            (
                "auto_rule",
                (
                    "border_majority"
                    if selected.polarity is PolarityMode.AUTO
                    else "explicit"
                ),
            ),
        )
    )

    enhanced_bytes = np.ascontiguousarray(enhanced).tobytes()
    binary_bytes = np.ascontiguousarray(binary).tobytes()
    return PreprocessingResult(
        width=int(current.shape[1]),
        height=int(current.shape[0]),
        operations=tuple(operations),
        threshold_method=selected.threshold.method,
        selected_threshold=selected_threshold,
        requested_polarity=selected.polarity,
        resolved_polarity=resolved_polarity,
        enhanced_pixel_sha256=sha256(enhanced_bytes).hexdigest(),
        binary_pixel_sha256=sha256(binary_bytes).hexdigest(),
        _enhanced_bytes=enhanced_bytes,
        _binary_bytes=binary_bytes,
    )

"""Deterministic degradations for two-dimensional grayscale images.

Public functions accept non-empty, two-dimensional ``numpy.ndarray`` inputs with
``uint8`` dtype and values in the implicit range 0..255. Every operation returns
a new array and never mutates the caller's input.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from typing import Literal, TypeAlias

import cv2
import numpy as np
import numpy.typing as npt

from .types import BoundingBox

ImageArray: TypeAlias = npt.NDArray[np.uint8]
OperationName: TypeAlias = Literal[
    "contrast",
    "brightness",
    "gaussian_blur",
    "gaussian_noise",
    "occlusion",
]
OperationParameterValue: TypeAlias = (
    int | float | str | tuple[tuple[int, int, int, int], ...]
)

OPERATION_ORDER: tuple[OperationName, ...] = (
    "contrast",
    "brightness",
    "gaussian_blur",
    "gaussian_noise",
    "occlusion",
)

__all__ = (
    "OPERATION_ORDER",
    "AppliedDegradation",
    "BrightnessConfig",
    "ContrastConfig",
    "DegradationConfig",
    "DegradationResult",
    "GaussianBlurConfig",
    "GaussianNoiseConfig",
    "ImageArray",
    "OcclusionConfig",
    "adjust_brightness",
    "adjust_contrast",
    "apply_degradations",
    "apply_gaussian_blur",
    "apply_gaussian_noise",
    "apply_occlusion",
)


def _finite_float(name: str, value: int | float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    normalized = float(value)
    if not isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def _validate_seed(seed: int | None) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be a non-negative integer or None")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    return seed


def _validate_fill_value(fill_value: int) -> None:
    if isinstance(fill_value, bool) or not isinstance(fill_value, int):
        raise TypeError("fill_value must be an integer")
    if not 0 <= fill_value <= 255:
        raise ValueError("fill_value must be between 0 and 255")


@dataclass(frozen=True, slots=True)
class GaussianBlurConfig:
    """Parameters for Gaussian blur with replicated image borders."""

    kernel_size: int = 3
    sigma: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.kernel_size, bool) or not isinstance(self.kernel_size, int):
            raise TypeError("kernel_size must be an integer")
        if self.kernel_size <= 0 or self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd and positive")
        sigma = _finite_float("sigma", self.sigma)
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        object.__setattr__(self, "sigma", sigma)


@dataclass(frozen=True, slots=True)
class GaussianNoiseConfig:
    """Parameters for additive Gaussian noise."""

    standard_deviation: float
    mean: float = 0.0

    def __post_init__(self) -> None:
        standard_deviation = _finite_float(
            "standard_deviation",
            self.standard_deviation,
        )
        if standard_deviation < 0:
            raise ValueError("standard_deviation must be non-negative")
        object.__setattr__(self, "standard_deviation", standard_deviation)
        object.__setattr__(self, "mean", _finite_float("mean", self.mean))


@dataclass(frozen=True, slots=True)
class ContrastConfig:
    """Parameters for midpoint-centered contrast adjustment."""

    factor: float
    midpoint: float = 127.5

    def __post_init__(self) -> None:
        factor = _finite_float("factor", self.factor)
        midpoint = _finite_float("midpoint", self.midpoint)
        if factor < 0:
            raise ValueError("factor must be non-negative")
        if not 0 <= midpoint <= 255:
            raise ValueError("midpoint must be between 0 and 255")
        object.__setattr__(self, "factor", factor)
        object.__setattr__(self, "midpoint", midpoint)


@dataclass(frozen=True, slots=True)
class BrightnessConfig:
    """Parameters for additive brightness adjustment."""

    shift: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "shift", _finite_float("shift", self.shift))


@dataclass(frozen=True, slots=True)
class OcclusionConfig:
    """Parameters for one or more rectangular occlusions."""

    boxes: tuple[BoundingBox, ...]
    fill_value: int = 255

    def __post_init__(self) -> None:
        if not isinstance(self.boxes, tuple):
            raise TypeError("boxes must be a tuple of BoundingBox values")
        if not self.boxes:
            raise ValueError("boxes must not be empty")
        if any(not isinstance(box, BoundingBox) for box in self.boxes):
            raise TypeError("boxes must contain only BoundingBox values")
        _validate_fill_value(self.fill_value)


@dataclass(frozen=True, slots=True)
class DegradationConfig:
    """Optional operations applied in the documented ``OPERATION_ORDER``."""

    contrast: ContrastConfig | None = None
    brightness: BrightnessConfig | None = None
    blur: GaussianBlurConfig | None = None
    noise: GaussianNoiseConfig | None = None
    occlusion: OcclusionConfig | None = None

    def __post_init__(self) -> None:
        expected_types = (
            ("contrast", self.contrast, ContrastConfig),
            ("brightness", self.brightness, BrightnessConfig),
            ("blur", self.blur, GaussianBlurConfig),
            ("noise", self.noise, GaussianNoiseConfig),
            ("occlusion", self.occlusion, OcclusionConfig),
        )
        for name, value, expected_type in expected_types:
            if value is not None and not isinstance(value, expected_type):
                raise TypeError(f"{name} has an invalid configuration type")


@dataclass(frozen=True, slots=True)
class AppliedDegradation:
    """Portable metadata for one applied operation."""

    name: OperationName
    parameters: tuple[tuple[str, OperationParameterValue], ...]

    def parameter_dict(self) -> dict[str, OperationParameterValue]:
        """Return a new dictionary representation of the parameters."""
        return dict(self.parameters)


@dataclass(frozen=True, slots=True)
class DegradationResult:
    """Immutable composed image bytes and reproducibility metadata."""

    width: int
    height: int
    operations: tuple[AppliedDegradation, ...]
    seed: int | None
    pixel_sha256: str
    _pixel_bytes: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("result dimensions must be positive")
        if not isinstance(self._pixel_bytes, bytes):
            raise TypeError("result pixels must be bytes")
        if len(self._pixel_bytes) != self.width * self.height:
            raise ValueError("result pixel length does not match its dimensions")
        if sha256(self._pixel_bytes).hexdigest() != self.pixel_sha256:
            raise ValueError("result pixels do not match pixel_sha256")

    @property
    def image(self) -> ImageArray:
        """Return a read-only two-dimensional view of the result pixels."""
        pixels = np.frombuffer(self._pixel_bytes, dtype=np.uint8)
        return pixels.reshape((self.height, self.width))


def _validated_copy(image: ImageArray) -> ImageArray:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy ndarray")
    if image.ndim != 2:
        raise ValueError("image must be two-dimensional grayscale data")
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("image dimensions must be positive")
    if image.dtype != np.uint8:
        raise TypeError("image dtype must be uint8")
    return np.array(image, dtype=np.uint8, copy=True, order="C")


def _rounded_uint8(values: npt.NDArray[np.float64]) -> ImageArray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _generator(seed: int | None) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed))


def apply_gaussian_blur(
    image: ImageArray,
    *,
    kernel_size: int = 3,
    sigma: float = 0.0,
) -> ImageArray:
    """Apply Gaussian blur using a square kernel and replicated borders.

    A sigma of zero asks OpenCV to derive sigma from the kernel size.
    """
    source = _validated_copy(image)
    config = GaussianBlurConfig(kernel_size=kernel_size, sigma=sigma)
    blurred = cv2.GaussianBlur(
        source,
        (config.kernel_size, config.kernel_size),
        sigmaX=config.sigma,
        sigmaY=config.sigma,
        borderType=cv2.BORDER_REPLICATE,
    )
    return np.array(blurred, dtype=np.uint8, copy=True, order="C")


def _apply_gaussian_noise(
    image: ImageArray,
    config: GaussianNoiseConfig,
    rng: np.random.Generator | None,
) -> ImageArray:
    if config.standard_deviation == 0 and config.mean == 0:
        return image.copy()
    if config.standard_deviation == 0:
        noise = np.full(image.shape, config.mean, dtype=np.float64)
    else:
        if rng is None:
            raise RuntimeError("an RNG is required for nonzero Gaussian noise")
        noise = rng.normal(
            loc=config.mean,
            scale=config.standard_deviation,
            size=image.shape,
        )
    return _rounded_uint8(image.astype(np.float64) + noise)


def apply_gaussian_noise(
    image: ImageArray,
    *,
    standard_deviation: float,
    mean: float = 0.0,
    seed: int | None = None,
) -> ImageArray:
    """Add Gaussian noise from an isolated PCG64 generator and clip to uint8."""
    source = _validated_copy(image)
    config = GaussianNoiseConfig(
        standard_deviation=standard_deviation,
        mean=mean,
    )
    normalized_seed = _validate_seed(seed)
    rng = _generator(normalized_seed) if config.standard_deviation > 0 else None
    return _apply_gaussian_noise(source, config, rng)


def adjust_contrast(
    image: ImageArray,
    *,
    factor: float,
    midpoint: float = 127.5,
) -> ImageArray:
    """Apply ``midpoint + factor * (pixel - midpoint)`` with clipping."""
    source = _validated_copy(image)
    config = ContrastConfig(factor=factor, midpoint=midpoint)
    adjusted = config.midpoint + config.factor * (
        source.astype(np.float64) - config.midpoint
    )
    return _rounded_uint8(adjusted)


def adjust_brightness(
    image: ImageArray,
    *,
    shift: float,
) -> ImageArray:
    """Add a signed shift, round to the nearest integer, and clip to uint8."""
    source = _validated_copy(image)
    config = BrightnessConfig(shift=shift)
    return _rounded_uint8(source.astype(np.float64) + config.shift)


def _normalize_boxes(
    boxes: BoundingBox | Sequence[BoundingBox],
) -> tuple[BoundingBox, ...]:
    if isinstance(boxes, BoundingBox):
        return (boxes,)
    if not isinstance(boxes, Sequence) or isinstance(boxes, (str, bytes)):
        raise TypeError("boxes must be a BoundingBox or sequence of BoundingBox values")
    normalized = tuple(boxes)
    if not normalized:
        raise ValueError("boxes must not be empty")
    if any(not isinstance(box, BoundingBox) for box in normalized):
        raise TypeError("boxes must contain only BoundingBox values")
    return normalized


def apply_occlusion(
    image: ImageArray,
    boxes: BoundingBox | Sequence[BoundingBox],
    *,
    fill_value: int = 255,
) -> ImageArray:
    """Fill rectangular regions; the default fill is white (255)."""
    output = _validated_copy(image)
    normalized_boxes = _normalize_boxes(boxes)
    _validate_fill_value(fill_value)
    height, width = output.shape
    for box in normalized_boxes:
        if box.right > width or box.bottom > height:
            raise ValueError("occlusion box extends outside the image")
    for box in normalized_boxes:
        output[box.y : box.bottom, box.x : box.right] = fill_value
    return output


def _operation(
    name: OperationName,
    *parameters: tuple[str, OperationParameterValue],
) -> AppliedDegradation:
    return AppliedDegradation(name=name, parameters=parameters)


def apply_degradations(
    image: ImageArray,
    config: DegradationConfig,
    *,
    seed: int | None = None,
) -> DegradationResult:
    """Apply configured operations in ``OPERATION_ORDER`` and record metadata."""
    current = _validated_copy(image)
    if not isinstance(config, DegradationConfig):
        raise TypeError("config must be a DegradationConfig")
    normalized_seed = _validate_seed(seed)
    operations: list[AppliedDegradation] = []

    if config.contrast is not None:
        current = adjust_contrast(
            current,
            factor=config.contrast.factor,
            midpoint=config.contrast.midpoint,
        )
        operations.append(
            _operation(
                "contrast",
                ("factor", config.contrast.factor),
                ("midpoint", config.contrast.midpoint),
            )
        )

    if config.brightness is not None:
        current = adjust_brightness(current, shift=config.brightness.shift)
        operations.append(_operation("brightness", ("shift", config.brightness.shift)))

    if config.blur is not None:
        current = apply_gaussian_blur(
            current,
            kernel_size=config.blur.kernel_size,
            sigma=config.blur.sigma,
        )
        operations.append(
            _operation(
                "gaussian_blur",
                ("kernel_size", config.blur.kernel_size),
                ("sigma", config.blur.sigma),
            )
        )

    effective_seed: int | None = None
    if config.noise is not None:
        rng: np.random.Generator | None = None
        noise_parameters: list[tuple[str, OperationParameterValue]] = [
            ("standard_deviation", config.noise.standard_deviation),
            ("mean", config.noise.mean),
        ]
        if config.noise.standard_deviation > 0:
            effective_seed = normalized_seed
            rng = _generator(effective_seed)
            noise_parameters.append(("bit_generator", "PCG64"))
        current = _apply_gaussian_noise(current, config.noise, rng)
        operations.append(_operation("gaussian_noise", *noise_parameters))

    if config.occlusion is not None:
        current = apply_occlusion(
            current,
            config.occlusion.boxes,
            fill_value=config.occlusion.fill_value,
        )
        serialized_boxes = tuple(
            (box.x, box.y, box.width, box.height) for box in config.occlusion.boxes
        )
        operations.append(
            _operation(
                "occlusion",
                ("boxes", serialized_boxes),
                ("fill_value", config.occlusion.fill_value),
            )
        )

    pixel_bytes = np.ascontiguousarray(current).tobytes()
    return DegradationResult(
        width=int(current.shape[1]),
        height=int(current.shape[0]),
        operations=tuple(operations),
        seed=effective_seed,
        pixel_sha256=sha256(pixel_bytes).hexdigest(),
        _pixel_bytes=pixel_bytes,
    )

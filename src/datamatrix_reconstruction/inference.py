"""Finder-pattern inference for one approximately rectified binary symbol.

Inference uses only input pixels and explicit configuration. It estimates a
foreground extent inside a light quiet-zone/background, evaluates 0/90/180/270
degree exact rotations, searches geometrically plausible grid shapes, and
reuses :mod:`datamatrix_reconstruction.grid` for module sampling and rendering.
It does not detect symbols in arbitrary scenes or infer geometric corners.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from math import ceil, floor, isfinite
from typing import Literal, TypeAlias

import numpy as np

from ._images import ImageArray, validated_binary_copy
from .grid import (
    DEFAULT_GRID_SAMPLING_CONFIG,
    GridReconstructionResult,
    GridSamplingConfig,
    GridSamplingResult,
    GridShape,
    ModuleGrid,
    reconstruct_known_grid,
    sample_module_grid,
)

OrientationDegrees: TypeAlias = Literal[0, 90, 180, 270]

__all__ = (
    "DEFAULT_GRID_INFERENCE_CONFIG",
    "FinderPatternScore",
    "GridCandidate",
    "GridInferenceConfig",
    "GridInferenceError",
    "GridInferenceResult",
    "OrientationDegrees",
    "SymbolExtent",
    "find_symbol_extent",
    "infer_module_grid",
    "score_finder_pattern",
)


class GridInferenceError(ValueError):
    """Raised when pixel evidence cannot support a unique grid inference."""


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _non_negative_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _finite_float(name: str, value: int | float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    normalized = float(value)
    if not isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def _unit_interval(
    name: str,
    value: int | float,
    *,
    include_zero: bool = True,
    include_one: bool = True,
) -> float:
    normalized = _finite_float(name, value)
    lower_valid = normalized >= 0.0 if include_zero else normalized > 0.0
    upper_valid = normalized <= 1.0 if include_one else normalized < 1.0
    if not lower_valid or not upper_valid:
        left = "[" if include_zero else "("
        right = "]" if include_one else ")"
        raise ValueError(f"{name} must be in {left}0, 1{right}")
    return normalized


def _validate_orientation(value: int) -> OrientationDegrees:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("orientation_degrees must be an integer")
    if value not in (0, 90, 180, 270):
        raise ValueError("orientation_degrees must be 0, 90, 180, or 270")
    return value  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class GridInferenceConfig:
    """Transparent limits and weights for pixels-only candidate inference.

    Candidate shapes are bounded by observed extent and
    ``minimum_pixels_per_module`` rather than a barcode-size lookup table.
    Finder structure is the primary score (70%), Phase 6 sampling confidence
    provides boundary evidence (20%), and square-pitch consistency contributes
    the remaining 10%.
    """

    projection_fraction: float = 0.25
    minimum_projection_pixels: int = 2
    minimum_quiet_zone_pixels: int = 1
    minimum_background_fraction: float = 0.95
    minimum_modules_per_axis: int = 8
    maximum_modules_per_axis: int = 160
    minimum_pixels_per_module: float = 2.5
    maximum_pitch_relative_difference: float = 0.20
    sampling_config: GridSamplingConfig = field(
        default_factory=lambda: DEFAULT_GRID_SAMPLING_CONFIG
    )
    finder_weight: float = 0.70
    sampling_weight: float = 0.20
    pitch_weight: float = 0.10
    minimum_finder_score: float = 0.90
    minimum_candidate_score: float = 0.90
    minimum_candidate_margin: float = 0.03
    maximum_reported_candidates: int = 8
    render_pixels_per_module: int = 8

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "projection_fraction",
            _unit_interval(
                "projection_fraction",
                self.projection_fraction,
                include_zero=False,
                include_one=False,
            ),
        )
        _positive_integer("minimum_projection_pixels", self.minimum_projection_pixels)
        _positive_integer("minimum_quiet_zone_pixels", self.minimum_quiet_zone_pixels)
        object.__setattr__(
            self,
            "minimum_background_fraction",
            _unit_interval(
                "minimum_background_fraction",
                self.minimum_background_fraction,
                include_zero=False,
            ),
        )
        minimum_modules = _positive_integer(
            "minimum_modules_per_axis",
            self.minimum_modules_per_axis,
        )
        maximum_modules = _positive_integer(
            "maximum_modules_per_axis",
            self.maximum_modules_per_axis,
        )
        if maximum_modules < minimum_modules:
            raise ValueError("maximum_modules_per_axis must not be below the minimum")
        minimum_pitch = _finite_float(
            "minimum_pixels_per_module",
            self.minimum_pixels_per_module,
        )
        if minimum_pitch < 1.0:
            raise ValueError("minimum_pixels_per_module must be at least 1")
        object.__setattr__(self, "minimum_pixels_per_module", minimum_pitch)
        object.__setattr__(
            self,
            "maximum_pitch_relative_difference",
            _unit_interval(
                "maximum_pitch_relative_difference",
                self.maximum_pitch_relative_difference,
                include_one=False,
            ),
        )
        if not isinstance(self.sampling_config, GridSamplingConfig):
            raise TypeError("sampling_config must be a GridSamplingConfig")
        weights = (
            _unit_interval("finder_weight", self.finder_weight),
            _unit_interval("sampling_weight", self.sampling_weight),
            _unit_interval("pitch_weight", self.pitch_weight),
        )
        if not np.isclose(sum(weights), 1.0, atol=1e-12, rtol=0.0):
            raise ValueError("candidate score weights must sum to 1")
        object.__setattr__(self, "finder_weight", weights[0])
        object.__setattr__(self, "sampling_weight", weights[1])
        object.__setattr__(self, "pitch_weight", weights[2])
        for name in (
            "minimum_finder_score",
            "minimum_candidate_score",
            "minimum_candidate_margin",
        ):
            object.__setattr__(
                self,
                name,
                _unit_interval(name, getattr(self, name)),
            )
        _positive_integer(
            "maximum_reported_candidates",
            self.maximum_reported_candidates,
        )
        _positive_integer(
            "render_pixels_per_module",
            self.render_pixels_per_module,
        )


DEFAULT_GRID_INFERENCE_CONFIG = GridInferenceConfig()


@dataclass(frozen=True, slots=True)
class SymbolExtent:
    """Exclusive pixel bounds of the projected foreground symbol region."""

    top: int
    left: int
    bottom: int
    right: int

    def __post_init__(self) -> None:
        _non_negative_integer("top", self.top)
        _non_negative_integer("left", self.left)
        _positive_integer("bottom", self.bottom)
        _positive_integer("right", self.right)
        if self.bottom <= self.top or self.right <= self.left:
            raise ValueError("symbol extent must have positive width and height")

    @property
    def height(self) -> int:
        """Return the extent height in pixels."""
        return self.bottom - self.top

    @property
    def width(self) -> int:
        """Return the extent width in pixels."""
        return self.right - self.left


@dataclass(frozen=True, slots=True)
class FinderPatternScore:
    """Canonical DataMatrix border agreement in the closed interval [0, 1].

    ``solid_left`` and ``solid_bottom`` are dark-cell occupancy fractions.
    ``alternating_top`` and ``alternating_right`` are adjacent-cell transition
    fractions. ``overall`` is their unweighted arithmetic mean.
    """

    solid_left: float
    solid_bottom: float
    alternating_top: float
    alternating_right: float
    overall: float = field(init=False)

    def __post_init__(self) -> None:
        components = tuple(
            _unit_interval(name, getattr(self, name))
            for name in (
                "solid_left",
                "solid_bottom",
                "alternating_top",
                "alternating_right",
            )
        )
        object.__setattr__(self, "solid_left", components[0])
        object.__setattr__(self, "solid_bottom", components[1])
        object.__setattr__(self, "alternating_top", components[2])
        object.__setattr__(self, "alternating_right", components[3])
        object.__setattr__(self, "overall", sum(components) / 4.0)


@dataclass(frozen=True, slots=True)
class GridCandidate:
    """Auditable score summary for one orientation and grid shape."""

    shape: GridShape
    orientation_degrees: OrientationDegrees
    finder_pattern: FinderPatternScore
    mean_sampling_confidence: float
    horizontal_pitch: float
    vertical_pitch: float
    pitch_consistency: float
    score: float

    def __post_init__(self) -> None:
        if not isinstance(self.shape, GridShape):
            raise TypeError("shape must be a GridShape")
        object.__setattr__(
            self,
            "orientation_degrees",
            _validate_orientation(self.orientation_degrees),
        )
        if not isinstance(self.finder_pattern, FinderPatternScore):
            raise TypeError("finder_pattern must be a FinderPatternScore")
        for name in (
            "mean_sampling_confidence",
            "pitch_consistency",
            "score",
        ):
            object.__setattr__(
                self,
                name,
                _unit_interval(name, getattr(self, name)),
            )
        for name in ("horizontal_pitch", "vertical_pitch"):
            value = _finite_float(name, getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class GridInferenceResult:
    """Accepted pixels-only inference with candidates and immutable output."""

    symbol_extent: SymbolExtent
    orientation_degrees: OrientationDegrees
    finder_pattern: FinderPatternScore
    candidate_score: float
    second_best_score: float
    candidate_margin: float
    candidates_evaluated: int
    candidates: tuple[GridCandidate, ...]
    orientation_scores: tuple[tuple[OrientationDegrees, float], ...]
    reconstruction: GridReconstructionResult

    def __post_init__(self) -> None:
        if not isinstance(self.symbol_extent, SymbolExtent):
            raise TypeError("symbol_extent must be a SymbolExtent")
        object.__setattr__(
            self,
            "orientation_degrees",
            _validate_orientation(self.orientation_degrees),
        )
        if not isinstance(self.finder_pattern, FinderPatternScore):
            raise TypeError("finder_pattern must be a FinderPatternScore")
        for name in ("candidate_score", "second_best_score", "candidate_margin"):
            object.__setattr__(
                self,
                name,
                _unit_interval(name, getattr(self, name)),
            )
        _positive_integer("candidates_evaluated", self.candidates_evaluated)
        if not self.candidates or any(
            not isinstance(candidate, GridCandidate) for candidate in self.candidates
        ):
            raise TypeError("candidates must contain GridCandidate values")
        if self.candidates_evaluated < len(self.candidates):
            raise ValueError("candidates_evaluated cannot be below reported candidates")
        if any(
            later.score > earlier.score for earlier, later in pairwise(self.candidates)
        ):
            raise ValueError("reported candidates must be sorted by descending score")
        if self.candidates[0].score != self.candidate_score:
            raise ValueError("first reported candidate must be the selected candidate")
        if self.candidates[0].finder_pattern != self.finder_pattern:
            raise ValueError("selected candidate finder score must match the result")
        if self.candidate_score < self.second_best_score or not np.isclose(
            self.candidate_margin,
            self.candidate_score - self.second_best_score,
            atol=1e-12,
            rtol=0.0,
        ):
            raise ValueError("candidate margin must equal best minus second-best score")
        expected_orientations = (0, 90, 180, 270)
        if tuple(orientation for orientation, _ in self.orientation_scores) != (
            expected_orientations
        ):
            raise ValueError("orientation_scores must contain 0, 90, 180, and 270")
        for orientation, score in self.orientation_scores:
            _validate_orientation(orientation)
            _unit_interval("orientation score", score)
        if not isinstance(self.reconstruction, GridReconstructionResult):
            raise TypeError("reconstruction must be a GridReconstructionResult")
        if self.grid_shape != self.candidates[0].shape:
            raise ValueError("selected candidate shape must match reconstruction")
        if self.orientation_degrees != self.candidates[0].orientation_degrees:
            raise ValueError("selected candidate orientation must match result")

    @property
    def grid_shape(self) -> GridShape:
        """Return the inferred symbol grid shape, excluding quiet-zone cells."""
        return self.reconstruction.grid_shape

    @property
    def module_grid(self) -> ModuleGrid:
        """Return the inferred logical symbol modules."""
        return self.reconstruction.module_grid

    @property
    def sampling(self) -> GridSamplingResult:
        """Return Phase 6 per-cell sampling evidence."""
        return self.reconstruction.sampling

    @property
    def mean_sampling_confidence(self) -> float:
        """Return mean Phase 6 sampling confidence."""
        return self.reconstruction.mean_sampling_confidence

    @property
    def reconstructed_image(self) -> ImageArray:
        """Return a read-only square-module rendering without quiet-zone cells."""
        return self.reconstruction.reconstructed_image


def find_symbol_extent(
    binary_image: ImageArray,
    config: GridInferenceConfig = DEFAULT_GRID_INFERENCE_CONFIG,
) -> SymbolExtent:
    """Estimate foreground extent from robust row/column dark projections.

    Active rows and columns must reach the larger of a fixed dark-pixel count
    and ``projection_fraction`` of the strongest corresponding projection.
    The selected extent must leave the configured light-background margin and
    the pixels outside it must meet ``minimum_background_fraction``.
    """
    binary = validated_binary_copy(binary_image)
    if not isinstance(config, GridInferenceConfig):
        raise TypeError("config must be a GridInferenceConfig")
    dark = binary == 0
    if not dark.any():
        raise GridInferenceError("symbol inference requires dark foreground pixels")

    row_counts = np.count_nonzero(dark, axis=1)
    column_counts = np.count_nonzero(dark, axis=0)
    row_threshold = max(
        config.minimum_projection_pixels,
        ceil(float(np.max(row_counts)) * config.projection_fraction),
    )
    column_threshold = max(
        config.minimum_projection_pixels,
        ceil(float(np.max(column_counts)) * config.projection_fraction),
    )
    active_rows = np.flatnonzero(row_counts >= row_threshold)
    active_columns = np.flatnonzero(column_counts >= column_threshold)
    if active_rows.size == 0 or active_columns.size == 0:
        raise GridInferenceError("foreground projections are insufficient")

    extent = SymbolExtent(
        top=int(active_rows[0]),
        left=int(active_columns[0]),
        bottom=int(active_rows[-1]) + 1,
        right=int(active_columns[-1]) + 1,
    )
    height, width = binary.shape
    margin = config.minimum_quiet_zone_pixels
    if (
        extent.top < margin
        or extent.left < margin
        or height - extent.bottom < margin
        or width - extent.right < margin
    ):
        raise GridInferenceError(
            "projected symbol extent lacks the required surrounding background"
        )

    outside = np.ones(binary.shape, dtype=np.bool_)
    outside[extent.top : extent.bottom, extent.left : extent.right] = False
    outside_light_fraction = float(np.mean(binary[outside] == 255))
    if outside_light_fraction < config.minimum_background_fraction:
        raise GridInferenceError(
            "pixels outside the projected extent are not predominantly light"
        )
    return extent


def _transition_fraction(values: np.ndarray) -> float:
    if values.size < 2:
        raise ValueError("finder borders require at least two logical cells")
    return float(np.count_nonzero(values[1:] != values[:-1]) / (values.size - 1))


def score_finder_pattern(module_grid: ModuleGrid) -> FinderPatternScore:
    """Score canonical solid-left/bottom and alternating-top/right borders."""
    if not isinstance(module_grid, ModuleGrid):
        raise TypeError("module_grid must be a ModuleGrid")
    if module_grid.shape.rows < 2 or module_grid.shape.columns < 2:
        raise ValueError("finder scoring requires at least a 2x2 grid")
    values = module_grid.values
    return FinderPatternScore(
        solid_left=float(np.mean(values[:, 0])),
        solid_bottom=float(np.mean(values[-1, :])),
        alternating_top=_transition_fraction(values[0, :]),
        alternating_right=_transition_fraction(values[:, -1]),
    )


def _candidate_shapes(
    height: int,
    width: int,
    config: GridInferenceConfig,
) -> tuple[GridShape, ...]:
    maximum_rows = min(
        config.maximum_modules_per_axis,
        floor(height / config.minimum_pixels_per_module),
    )
    maximum_columns = min(
        config.maximum_modules_per_axis,
        floor(width / config.minimum_pixels_per_module),
    )
    minimum = config.minimum_modules_per_axis
    if maximum_rows < minimum or maximum_columns < minimum:
        return ()

    minimum_consistency = 1.0 - config.maximum_pitch_relative_difference
    shapes: list[GridShape] = []
    for rows in range(minimum, maximum_rows + 1):
        vertical_pitch = height / rows
        minimum_columns = max(
            minimum,
            ceil(width * minimum_consistency / vertical_pitch),
        )
        maximum_consistent_columns = min(
            maximum_columns,
            floor(width / (minimum_consistency * vertical_pitch)),
        )
        for columns in range(minimum_columns, maximum_consistent_columns + 1):
            horizontal_pitch = width / columns
            consistency = min(horizontal_pitch, vertical_pitch) / max(
                horizontal_pitch,
                vertical_pitch,
            )
            if consistency >= minimum_consistency:
                shapes.append(GridShape(rows=rows, columns=columns))
    return tuple(shapes)


def _candidate_score(
    finder_pattern: FinderPatternScore,
    mean_sampling_confidence: float,
    pitch_consistency: float,
    config: GridInferenceConfig,
) -> float:
    return float(
        config.finder_weight * finder_pattern.overall
        + config.sampling_weight * mean_sampling_confidence
        + config.pitch_weight * pitch_consistency
    )


def _evaluate_candidate(
    oriented_symbol: ImageArray,
    shape: GridShape,
    orientation_degrees: OrientationDegrees,
    config: GridInferenceConfig,
) -> GridCandidate:
    sampling = sample_module_grid(
        oriented_symbol,
        shape,
        config.sampling_config,
    )
    finder_pattern = score_finder_pattern(sampling.module_grid)
    vertical_pitch = oriented_symbol.shape[0] / shape.rows
    horizontal_pitch = oriented_symbol.shape[1] / shape.columns
    pitch_consistency = min(horizontal_pitch, vertical_pitch) / max(
        horizontal_pitch,
        vertical_pitch,
    )
    score = _candidate_score(
        finder_pattern,
        sampling.mean_confidence,
        pitch_consistency,
        config,
    )
    return GridCandidate(
        shape=shape,
        orientation_degrees=orientation_degrees,
        finder_pattern=finder_pattern,
        mean_sampling_confidence=sampling.mean_confidence,
        horizontal_pitch=horizontal_pitch,
        vertical_pitch=vertical_pitch,
        pitch_consistency=pitch_consistency,
        score=score,
    )


def infer_module_grid(
    binary_image: ImageArray,
    config: GridInferenceConfig = DEFAULT_GRID_INFERENCE_CONFIG,
) -> GridInferenceResult:
    """Infer and reconstruct one rectified symbol grid from binary pixels only."""
    binary = validated_binary_copy(binary_image)
    if not isinstance(config, GridInferenceConfig):
        raise TypeError("config must be a GridInferenceConfig")
    extent = find_symbol_extent(binary, config)
    cropped = binary[extent.top : extent.bottom, extent.left : extent.right]

    evaluated: list[GridCandidate] = []
    orientation_best: dict[OrientationDegrees, float] = {}
    for quarter_turns in range(4):
        orientation = _validate_orientation(quarter_turns * 90)
        oriented = np.rot90(cropped, k=quarter_turns)
        candidates_for_orientation: list[GridCandidate] = []
        for shape in _candidate_shapes(oriented.shape[0], oriented.shape[1], config):
            candidate = _evaluate_candidate(oriented, shape, orientation, config)
            candidates_for_orientation.append(candidate)
            evaluated.append(candidate)
        orientation_best[orientation] = max(
            (candidate.score for candidate in candidates_for_orientation),
            default=0.0,
        )

    if len(evaluated) < 2:
        raise GridInferenceError(
            "image resolution cannot support enough plausible grid candidates"
        )
    evaluated.sort(key=lambda candidate: candidate.score, reverse=True)
    best = evaluated[0]
    second = evaluated[1]
    margin = best.score - second.score
    if best.finder_pattern.overall < config.minimum_finder_score:
        raise GridInferenceError(
            "best candidate lacks sufficient DataMatrix finder structure"
        )
    if best.score < config.minimum_candidate_score:
        raise GridInferenceError("best candidate score is below the acceptance minimum")
    if margin < config.minimum_candidate_margin:
        raise GridInferenceError(
            "grid inference is ambiguous because the candidate margin is too small"
        )

    oriented_symbol = np.rot90(cropped, k=best.orientation_degrees // 90)
    reconstruction = reconstruct_known_grid(
        oriented_symbol,
        best.shape,
        config.sampling_config,
        pixels_per_cell=config.render_pixels_per_module,
        padding_cells=0,
    )
    selected_finder = score_finder_pattern(reconstruction.module_grid)
    reported = tuple(evaluated[: config.maximum_reported_candidates])
    orientation_scores = tuple(
        (orientation, orientation_best[orientation])
        for orientation in (0, 90, 180, 270)
    )
    return GridInferenceResult(
        symbol_extent=extent,
        orientation_degrees=best.orientation_degrees,
        finder_pattern=selected_finder,
        candidate_score=best.score,
        second_best_score=second.score,
        candidate_margin=margin,
        candidates_evaluated=len(evaluated),
        candidates=reported,
        orientation_scores=orientation_scores,
        reconstruction=reconstruction,
    )

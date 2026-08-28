"""Known-grid module sampling and square-cell reconstruction.

This module operates on a rectified binary raster whose expected row and
column counts are supplied by the caller.  It does not locate a symbol or
infer its grid shape.  Logical values use ``False`` for light cells and
``True`` for dark cells; binary image pixels use 255 for white and 0 for
black.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import ceil, isfinite
from typing import Self, TypeAlias

import numpy as np
import numpy.typing as npt

from ._images import ImageArray, validated_grayscale_copy

LogicalArray: TypeAlias = npt.NDArray[np.bool_]
FractionArray: TypeAlias = npt.NDArray[np.float64]

__all__ = (
    "DEFAULT_GRID_SAMPLING_CONFIG",
    "GridReconstructionResult",
    "GridSamplingConfig",
    "GridSamplingResult",
    "GridShape",
    "ModuleGrid",
    "ModuleSample",
    "cell_boundaries",
    "extract_reference_grid",
    "module_error_rate",
    "reconstruct_known_grid",
    "render_module_grid",
    "sample_module_grid",
)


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


def _open_unit_interval(name: str, value: int | float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    normalized = float(value)
    if not isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    if not 0.0 < normalized < 1.0:
        raise ValueError(f"{name} must be greater than 0 and less than 1")
    return normalized


def _sha256_bytes(value: bytes) -> str:
    return sha256(value).hexdigest()


@dataclass(frozen=True, slots=True)
class GridShape:
    """Known logical grid dimensions; rectangular grids are supported."""

    rows: int
    columns: int

    def __post_init__(self) -> None:
        _positive_integer("rows", self.rows)
        _positive_integer("columns", self.columns)

    @property
    def total_cells(self) -> int:
        """Return the number of logical cells in the grid."""
        return self.rows * self.columns


@dataclass(frozen=True, slots=True)
class GridSamplingConfig:
    """Central-cell sampling and dark-cell decision parameters.

    ``central_fraction`` is the centered fraction of each normalized cell
    extent used for evidence. ``dark_threshold`` is the minimum black-pixel
    fraction classified as a dark logical cell. Confidence is normalized to
    the available range on the classified side of the threshold: for black
    fraction ``f`` and threshold ``t``, it is ``(f-t)/(1-t)`` when ``f >= t``
    and ``(t-f)/t`` otherwise.
    """

    central_fraction: float = 0.65
    dark_threshold: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "central_fraction",
            _open_unit_interval("central_fraction", self.central_fraction),
        )
        object.__setattr__(
            self,
            "dark_threshold",
            _open_unit_interval("dark_threshold", self.dark_threshold),
        )


DEFAULT_GRID_SAMPLING_CONFIG = GridSamplingConfig()


@dataclass(frozen=True, slots=True)
class ModuleGrid:
    """Immutable row-major logical cells: ``False`` light, ``True`` dark."""

    shape: GridShape
    _logical_bytes: bytes = field(repr=False)
    logical_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.shape, GridShape):
            raise TypeError("shape must be a GridShape")
        if not isinstance(self._logical_bytes, bytes):
            raise TypeError("logical cells must be bytes")
        if len(self._logical_bytes) != self.shape.total_cells:
            raise ValueError("logical cell count does not match the grid shape")
        if not set(self._logical_bytes).issubset({0, 1}):
            raise ValueError("logical cells must contain only 0 and 1")
        object.__setattr__(
            self,
            "logical_sha256",
            _sha256_bytes(self._logical_bytes),
        )

    @classmethod
    def from_array(cls, values: npt.NDArray[np.generic]) -> Self:
        """Construct a logical grid from a two-dimensional bool or 0/1 array."""
        if not isinstance(values, np.ndarray):
            raise TypeError("values must be a NumPy ndarray")
        if values.ndim != 2:
            raise ValueError("logical grid values must be two-dimensional")
        if values.shape[0] <= 0 or values.shape[1] <= 0:
            raise ValueError("logical grid dimensions must be positive")
        if values.dtype != np.bool_ and not np.issubdtype(values.dtype, np.integer):
            raise TypeError("logical grid dtype must be bool or integer")
        if not np.logical_or(values == 0, values == 1).all():
            raise ValueError("logical grid values must contain only 0 and 1")
        shape = GridShape(rows=int(values.shape[0]), columns=int(values.shape[1]))
        logical_bytes = np.ascontiguousarray(values, dtype=np.uint8).tobytes()
        return cls(shape=shape, _logical_bytes=logical_bytes)

    @property
    def values(self) -> LogicalArray:
        """Return a read-only two-dimensional logical matrix."""
        values = np.frombuffer(self._logical_bytes, dtype=np.uint8)
        return values.view(np.bool_).reshape((self.shape.rows, self.shape.columns))


@dataclass(frozen=True, slots=True)
class ModuleSample:
    """Evidence retained for one sampled logical cell."""

    row: int
    column: int
    is_dark: bool
    black_fraction: float
    confidence: float

    def __post_init__(self) -> None:
        _non_negative_integer("row", self.row)
        _non_negative_integer("column", self.column)
        if not isinstance(self.is_dark, bool):
            raise TypeError("is_dark must be a boolean")
        for name, value in (
            ("black_fraction", self.black_fraction),
            ("confidence", self.confidence),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a finite value from 0 to 1")


@dataclass(frozen=True, slots=True)
class GridSamplingResult:
    """Immutable logical cells and per-cell sampling evidence."""

    module_grid: ModuleGrid
    config: GridSamplingConfig
    _black_fraction_bytes: bytes = field(repr=False)
    _confidence_bytes: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.module_grid, ModuleGrid):
            raise TypeError("module_grid must be a ModuleGrid")
        if not isinstance(self.config, GridSamplingConfig):
            raise TypeError("config must be a GridSamplingConfig")
        expected_length = self.module_grid.shape.total_cells * 8
        for name, values in (
            ("black fractions", self._black_fraction_bytes),
            ("confidences", self._confidence_bytes),
        ):
            if not isinstance(values, bytes):
                raise TypeError(f"{name} must be bytes")
            if len(values) != expected_length:
                raise ValueError(f"{name} do not match the grid shape")
            decoded = np.frombuffer(values, dtype="<f8")
            if not np.isfinite(decoded).all() or not (
                np.logical_and(decoded >= 0.0, decoded <= 1.0).all()
            ):
                raise ValueError(f"{name} must be finite values from 0 to 1")

    @property
    def shape(self) -> GridShape:
        """Return the known logical grid shape."""
        return self.module_grid.shape

    @property
    def black_fractions(self) -> FractionArray:
        """Return read-only per-cell black-pixel fractions."""
        values = np.frombuffer(self._black_fraction_bytes, dtype="<f8")
        return values.reshape((self.shape.rows, self.shape.columns))

    @property
    def confidences(self) -> FractionArray:
        """Return read-only normalized distances from the decision boundary."""
        values = np.frombuffer(self._confidence_bytes, dtype="<f8")
        return values.reshape((self.shape.rows, self.shape.columns))

    @property
    def mean_confidence(self) -> float:
        """Return the arithmetic mean sampling confidence."""
        return float(np.mean(self.confidences))

    def sample(self, row: int, column: int) -> ModuleSample:
        """Return immutable evidence for one row/column cell."""
        if isinstance(row, bool) or not isinstance(row, int):
            raise TypeError("row must be an integer")
        if isinstance(column, bool) or not isinstance(column, int):
            raise TypeError("column must be an integer")
        if not 0 <= row < self.shape.rows or not 0 <= column < self.shape.columns:
            raise IndexError("sample coordinates are outside the grid")
        return ModuleSample(
            row=row,
            column=column,
            is_dark=bool(self.module_grid.values[row, column]),
            black_fraction=float(self.black_fractions[row, column]),
            confidence=float(self.confidences[row, column]),
        )


@dataclass(frozen=True, slots=True)
class GridReconstructionResult:
    """Immutable known-grid sampling evidence and square-cell rendering."""

    sampling: GridSamplingResult
    pixels_per_cell: int
    padding_cells: int
    reconstructed_pixel_sha256: str
    _reconstructed_bytes: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.sampling, GridSamplingResult):
            raise TypeError("sampling must be a GridSamplingResult")
        pixels_per_cell = _positive_integer("pixels_per_cell", self.pixels_per_cell)
        padding_cells = _non_negative_integer("padding_cells", self.padding_cells)
        output_rows = self.grid_shape.rows + 2 * padding_cells
        output_columns = self.grid_shape.columns + 2 * padding_cells
        expected_length = output_rows * output_columns * pixels_per_cell**2
        if not isinstance(self._reconstructed_bytes, bytes):
            raise TypeError("reconstructed pixels must be bytes")
        if len(self._reconstructed_bytes) != expected_length:
            raise ValueError("reconstructed pixel count does not match configuration")
        if not set(self._reconstructed_bytes).issubset({0, 255}):
            raise ValueError("reconstructed pixels must contain only 0 and 255")
        if _sha256_bytes(self._reconstructed_bytes) != self.reconstructed_pixel_sha256:
            raise ValueError("reconstructed pixels do not match their SHA-256")

    @property
    def grid_shape(self) -> GridShape:
        """Return the supplied known grid shape."""
        return self.sampling.shape

    @property
    def module_grid(self) -> ModuleGrid:
        """Return the reconstructed logical module grid."""
        return self.sampling.module_grid

    @property
    def sampling_config(self) -> GridSamplingConfig:
        """Return the sampling configuration used for reconstruction."""
        return self.sampling.config

    @property
    def black_fractions(self) -> FractionArray:
        """Return read-only per-cell black-pixel fractions."""
        return self.sampling.black_fractions

    @property
    def confidences(self) -> FractionArray:
        """Return read-only per-cell sampling confidences."""
        return self.sampling.confidences

    @property
    def mean_sampling_confidence(self) -> float:
        """Return the mean sampling confidence across the grid."""
        return self.sampling.mean_confidence

    @property
    def logical_grid_sha256(self) -> str:
        """Return the SHA-256 of canonical row-major 0/1 logical bytes."""
        return self.module_grid.logical_sha256

    @property
    def reconstructed_image(self) -> ImageArray:
        """Return a read-only view of the square-cell binary rendering."""
        output_rows = self.grid_shape.rows + 2 * self.padding_cells
        output_columns = self.grid_shape.columns + 2 * self.padding_cells
        pixels = np.frombuffer(self._reconstructed_bytes, dtype=np.uint8)
        return pixels.reshape(
            (
                output_rows * self.pixels_per_cell,
                output_columns * self.pixels_per_cell,
            )
        )


def _validated_binary_copy(image: ImageArray) -> ImageArray:
    binary = validated_grayscale_copy(image)
    if not np.logical_or(binary == 0, binary == 255).all():
        raise ValueError("binary image must contain only 0 and 255")
    return binary


def cell_boundaries(extent_pixels: int, cell_count: int) -> tuple[float, ...]:
    """Return exact normalized pixel boundaries ``i * extent / cell_count``."""
    extent = _positive_integer("extent_pixels", extent_pixels)
    count = _positive_integer("cell_count", cell_count)
    return tuple(index * extent / count for index in range(count + 1))


def extract_reference_grid(
    image: ImageArray,
    scale: int,
    *,
    threshold: int = 127,
) -> ModuleGrid:
    """Extract the full rendered raster grid from a clean scaled fixture.

    The result includes every rendered cell, including any quiet-zone cells.
    Dimensions must divide exactly by ``scale``. Grayscale values are first
    normalized with ``pixel <= threshold`` as black, and every scale-by-scale
    cell must then be uniform.
    """
    source = validated_grayscale_copy(image)
    cell_scale = _positive_integer("scale", scale)
    if isinstance(threshold, bool) or not isinstance(threshold, int):
        raise TypeError("threshold must be an integer")
    if not 0 <= threshold < 255:
        raise ValueError("threshold must be between 0 and 254")
    height, width = source.shape
    if height % cell_scale != 0 or width % cell_scale != 0:
        raise ValueError("image dimensions must be exactly divisible by scale")

    binary = np.where(source <= threshold, 0, 255).astype(np.uint8)
    rows = height // cell_scale
    columns = width // cell_scale
    cells = binary.reshape(rows, cell_scale, columns, cell_scale).transpose(0, 2, 1, 3)
    black_counts = np.count_nonzero(cells == 0, axis=(2, 3))
    pixels_per_cell = cell_scale**2
    if not np.logical_or(black_counts == 0, black_counts == pixels_per_cell).all():
        raise ValueError("clean reference cells must be uniform after thresholding")
    return ModuleGrid.from_array(black_counts == pixels_per_cell)


def _central_pixel_range(
    start: float,
    stop: float,
    fraction: float,
    extent: int,
) -> tuple[int, int]:
    margin = (stop - start) * (1.0 - fraction) / 2.0
    sample_start = start + margin
    sample_stop = stop - margin
    first = max(0, ceil(sample_start - 0.5))
    final = min(extent, ceil(sample_stop - 0.5))
    if first >= final:
        raise ValueError("central sampling region contains no pixel centers")
    return first, final


def _sampling_confidence(
    black_fraction: float,
    dark_threshold: float,
) -> float:
    if black_fraction >= dark_threshold:
        return (black_fraction - dark_threshold) / (1.0 - dark_threshold)
    return (dark_threshold - black_fraction) / dark_threshold


def sample_module_grid(
    binary_mask: ImageArray,
    grid_shape: GridShape,
    config: GridSamplingConfig = DEFAULT_GRID_SAMPLING_CONFIG,
) -> GridSamplingResult:
    """Sample a known logical grid from the center of each normalized cell.

    Axis boundaries are ``i * extent / cell_count``. Within each floating
    cell interval, the configured centered fraction is retained and integer
    pixels are selected by whether their ``index + 0.5`` centers fall in that
    half-open interval. A cell is dark when its black fraction is greater than
    or equal to the configured threshold.
    """
    binary = _validated_binary_copy(binary_mask)
    if not isinstance(grid_shape, GridShape):
        raise TypeError("grid_shape must be a GridShape")
    if not isinstance(config, GridSamplingConfig):
        raise TypeError("config must be a GridSamplingConfig")
    height, width = binary.shape
    if height < grid_shape.rows or width < grid_shape.columns:
        raise ValueError("image dimensions cannot provide one pixel per grid cell")

    y_boundaries = cell_boundaries(height, grid_shape.rows)
    x_boundaries = cell_boundaries(width, grid_shape.columns)
    logical = np.empty((grid_shape.rows, grid_shape.columns), dtype=np.bool_)
    black_fractions = np.empty(logical.shape, dtype=np.float64)
    confidences = np.empty(logical.shape, dtype=np.float64)
    for row in range(grid_shape.rows):
        top, bottom = _central_pixel_range(
            y_boundaries[row],
            y_boundaries[row + 1],
            config.central_fraction,
            height,
        )
        for column in range(grid_shape.columns):
            left, right = _central_pixel_range(
                x_boundaries[column],
                x_boundaries[column + 1],
                config.central_fraction,
                width,
            )
            region = binary[top:bottom, left:right]
            black_fraction = float(np.count_nonzero(region == 0) / region.size)
            is_dark = black_fraction >= config.dark_threshold
            logical[row, column] = is_dark
            black_fractions[row, column] = black_fraction
            confidences[row, column] = _sampling_confidence(
                black_fraction,
                config.dark_threshold,
            )

    return GridSamplingResult(
        module_grid=ModuleGrid.from_array(logical),
        config=config,
        _black_fraction_bytes=np.ascontiguousarray(
            black_fractions,
            dtype="<f8",
        ).tobytes(),
        _confidence_bytes=np.ascontiguousarray(
            confidences,
            dtype="<f8",
        ).tobytes(),
    )


def render_module_grid(
    module_grid: ModuleGrid,
    *,
    pixels_per_cell: int = 8,
    padding_cells: int = 0,
) -> ImageArray:
    """Render logical cells as direct, un-antialiased black/white blocks."""
    if not isinstance(module_grid, ModuleGrid):
        raise TypeError("module_grid must be a ModuleGrid")
    scale = _positive_integer("pixels_per_cell", pixels_per_cell)
    padding = _non_negative_integer("padding_cells", padding_cells)
    cell_pixels = np.where(module_grid.values, 0, 255).astype(np.uint8)
    if padding:
        cell_pixels = np.pad(
            cell_pixels,
            ((padding, padding), (padding, padding)),
            mode="constant",
            constant_values=255,
        )
    return np.repeat(np.repeat(cell_pixels, scale, axis=0), scale, axis=1)


def reconstruct_known_grid(
    binary_mask: ImageArray,
    grid_shape: GridShape,
    sampling_config: GridSamplingConfig = DEFAULT_GRID_SAMPLING_CONFIG,
    *,
    pixels_per_cell: int = 8,
    padding_cells: int = 0,
) -> GridReconstructionResult:
    """Sample and directly render a caller-supplied known grid shape."""
    sampling = sample_module_grid(binary_mask, grid_shape, sampling_config)
    rendered = render_module_grid(
        sampling.module_grid,
        pixels_per_cell=pixels_per_cell,
        padding_cells=padding_cells,
    )
    reconstructed_bytes = np.ascontiguousarray(rendered).tobytes()
    return GridReconstructionResult(
        sampling=sampling,
        pixels_per_cell=pixels_per_cell,
        padding_cells=padding_cells,
        reconstructed_pixel_sha256=_sha256_bytes(reconstructed_bytes),
        _reconstructed_bytes=reconstructed_bytes,
    )


def module_error_rate(reference: ModuleGrid, observed: ModuleGrid) -> float:
    """Return differing logical cells divided by total cells."""
    if not isinstance(reference, ModuleGrid) or not isinstance(observed, ModuleGrid):
        raise TypeError("reference and observed must be ModuleGrid values")
    if reference.shape != observed.shape:
        raise ValueError("reference and observed grid shapes must match")
    differences = np.count_nonzero(reference.values != observed.values)
    return float(differences / reference.shape.total_cells)

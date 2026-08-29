"""Public package interface for datamatrix-reconstruction."""

from .pipeline import (
    RecoveryConfig,
    RecoveryError,
    RecoveryResult,
    recover_rectified,
    recover_with_known_corners,
)
from .types import BoundingBox, ImageShape, Point

__version__ = "0.1.0"

__all__ = (
    "BoundingBox",
    "ImageShape",
    "Point",
    "RecoveryConfig",
    "RecoveryError",
    "RecoveryResult",
    "__version__",
    "recover_rectified",
    "recover_with_known_corners",
)

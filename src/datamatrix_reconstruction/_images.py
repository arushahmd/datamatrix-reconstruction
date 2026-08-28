"""Private image-contract helpers shared by core processing modules."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
import numpy.typing as npt

ImageArray: TypeAlias = npt.NDArray[np.uint8]


def validated_grayscale_copy(image: ImageArray) -> ImageArray:
    """Validate the core image contract and return an independent C-order copy."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy ndarray")
    if image.ndim != 2:
        raise ValueError("image must be two-dimensional grayscale data")
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("image dimensions must be positive")
    if image.dtype != np.uint8:
        raise TypeError("image dtype must be uint8")
    return np.array(image, dtype=np.uint8, copy=True, order="C")

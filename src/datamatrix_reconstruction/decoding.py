"""Optional ZXing-C++ adapter for independent DataMatrix validation.

The project does not implement barcode decoding.  This module imports ZXing-C++
only when decoding is requested so the core reconstruction installation remains
usable without the optional decoder dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module

from ._images import ImageArray, validated_grayscale_copy

__all__ = (
    "DecodeResult",
    "DecoderUnavailableError",
    "decode_datamatrix",
)


class DecoderUnavailableError(ImportError):
    """Raised when optional ZXing-C++ validation is requested but unavailable."""


@dataclass(frozen=True, slots=True)
class DecodeResult:
    """One cleanly represented external-decoder outcome."""

    success: bool
    text: str | None
    failure_reason: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.success, bool):
            raise TypeError("success must be a boolean")
        if self.success:
            if not isinstance(self.text, str):
                raise TypeError("successful decode text must be a string")
            if self.failure_reason is not None:
                raise ValueError("successful decode cannot have a failure reason")
        else:
            if self.text is not None:
                raise ValueError("failed decode cannot have decoded text")
            if not isinstance(self.failure_reason, str) or not self.failure_reason:
                raise ValueError("failed decode requires a failure reason")


def _load_zxingcpp() -> object:
    try:
        return import_module("zxingcpp")
    except ModuleNotFoundError as error:
        if error.name != "zxingcpp":
            raise
        raise DecoderUnavailableError(
            "ZXing-C++ validation is optional; install the 'decode' extra "
            "with: python -m pip install 'datamatrix-reconstruction[decode]'"
        ) from error


def decode_datamatrix(
    image: ImageArray,
    *,
    is_pure: bool = False,
) -> DecodeResult:
    """Decode one grayscale DataMatrix using external ZXing-C++.

    ``is_pure`` should be true only when the image is already a clean rendering
    of one symbol.  No-result and invalid-result outcomes are returned as data;
    a missing optional dependency raises :class:`DecoderUnavailableError`.
    """
    source = validated_grayscale_copy(image)
    if not isinstance(is_pure, bool):
        raise TypeError("is_pure must be a boolean")
    zxingcpp = _load_zxingcpp()
    try:
        results = zxingcpp.read_barcodes(
            source,
            formats=zxingcpp.BarcodeFormat.DataMatrix,
            is_pure=is_pure,
        )
    except Exception as error:  # pragma: no cover - defensive adapter boundary
        return DecodeResult(
            success=False,
            text=None,
            failure_reason=f"decoder_error:{type(error).__name__}",
        )
    valid_results = [result for result in results if result.valid]
    if not valid_results:
        return DecodeResult(
            success=False,
            text=None,
            failure_reason="no_datamatrix_found",
        )
    return DecodeResult(
        success=True,
        text=valid_results[0].text,
        failure_reason=None,
    )

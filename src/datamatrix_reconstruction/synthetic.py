"""Deterministic synthetic DataMatrix fixtures backed by ZXing-C++."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from unicodedata import category

import numpy as np
import numpy.typing as npt
import zxingcpp
from PIL import Image

GENERATOR_NAME = "ZXing-C++"
MAX_RENDER_SCALE = 64

__all__ = (
    "SyntheticFixture",
    "SyntheticFixtureMetadata",
    "decode_fixture",
    "generate_fixture",
    "save_fixture",
)


@dataclass(frozen=True, slots=True)
class SyntheticFixtureMetadata:
    """Portable facts describing one generated fixture."""

    payload: str
    width: int
    height: int
    scale: int
    quiet_zone: bool
    generator: str
    generator_version: str
    pixel_sha256: str

    def __post_init__(self) -> None:
        _validate_payload(self.payload)
        _validate_scale(self.scale)
        for name, value in (("width", self.width), ("height", self.height)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if not isinstance(self.quiet_zone, bool):
            raise TypeError("quiet_zone must be a boolean")
        for name, value in (
            ("generator", self.generator),
            ("generator_version", self.generator_version),
        ):
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string")
            if not value.strip():
                raise ValueError(f"{name} must not be empty")
        if not isinstance(self.pixel_sha256, str):
            raise TypeError("pixel_sha256 must be a string")
        if len(self.pixel_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.pixel_sha256
        ):
            raise ValueError("pixel_sha256 must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class SyntheticFixture:
    """An immutable grayscale fixture and its portable metadata."""

    metadata: SyntheticFixtureMetadata
    _pixel_bytes: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self._pixel_bytes, bytes):
            raise TypeError("pixel data must be bytes")
        expected_length = self.metadata.width * self.metadata.height
        if len(self._pixel_bytes) != expected_length:
            raise ValueError("pixel data length does not match fixture dimensions")
        if sha256(self._pixel_bytes).hexdigest() != self.metadata.pixel_sha256:
            raise ValueError("pixel data does not match the metadata SHA-256")

    @property
    def pixels(self) -> npt.NDArray[np.uint8]:
        """Return a read-only two-dimensional view of the canonical pixels."""
        pixels = np.frombuffer(self._pixel_bytes, dtype=np.uint8)
        return pixels.reshape((self.metadata.height, self.metadata.width))

    def to_image(self) -> Image.Image:
        """Return an independent Pillow grayscale image."""
        return Image.frombytes(
            "L",
            (self.metadata.width, self.metadata.height),
            self._pixel_bytes,
        )


def _validate_payload(payload: str) -> None:
    if not isinstance(payload, str):
        raise TypeError("payload must be a string")
    if not payload or not payload.strip():
        raise ValueError("payload must not be empty or whitespace-only")
    if any(category(character) == "Cc" for character in payload):
        raise ValueError("payload must not contain control characters")


def _validate_scale(scale: int) -> None:
    if isinstance(scale, bool) or not isinstance(scale, int):
        raise TypeError("scale must be an integer")
    if not 1 <= scale <= MAX_RENDER_SCALE:
        raise ValueError(f"scale must be between 1 and {MAX_RENDER_SCALE}")


def generate_fixture(
    payload: str,
    *,
    scale: int = 4,
    add_quiet_zone: bool = True,
) -> SyntheticFixture:
    """Generate and cleanly round-trip one standards-backed fixture."""
    _validate_payload(payload)
    _validate_scale(scale)
    if not isinstance(add_quiet_zone, bool):
        raise TypeError("add_quiet_zone must be a boolean")

    barcode = zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.DataMatrix)
    rendered = barcode.to_image(
        scale=scale,
        add_quiet_zones=add_quiet_zone,
    )
    pixels = np.asarray(rendered, dtype=np.uint8)
    if pixels.ndim != 2 or pixels.shape[0] <= 0 or pixels.shape[1] <= 0:
        raise RuntimeError("ZXing-C++ returned an invalid fixture shape")

    canonical_pixels = np.ascontiguousarray(pixels).tobytes()
    metadata = SyntheticFixtureMetadata(
        payload=payload,
        width=int(pixels.shape[1]),
        height=int(pixels.shape[0]),
        scale=scale,
        quiet_zone=add_quiet_zone,
        generator=GENERATOR_NAME,
        generator_version=version("zxing-cpp"),
        pixel_sha256=sha256(canonical_pixels).hexdigest(),
    )
    fixture = SyntheticFixture(metadata=metadata, _pixel_bytes=canonical_pixels)

    decoded_payload = decode_fixture(fixture)
    if decoded_payload != payload:
        raise RuntimeError("clean fixture round-trip did not preserve the payload")

    return fixture


def decode_fixture(fixture: SyntheticFixture) -> str:
    """Decode one clean fixture with ZXing-C++ for integrity validation."""
    if not isinstance(fixture, SyntheticFixture):
        raise TypeError("fixture must be a SyntheticFixture")

    results = zxingcpp.read_barcodes(
        fixture.pixels,
        formats=zxingcpp.BarcodeFormat.DataMatrix,
        is_pure=True,
    )
    if len(results) != 1:
        raise RuntimeError(f"expected one DataMatrix symbol, found {len(results)}")

    result = results[0]
    if result.format != zxingcpp.BarcodeFormat.DataMatrix:
        raise RuntimeError("decoded symbol was not DataMatrix")
    return result.text


def save_fixture(
    fixture: SyntheticFixture,
    image_path: str | Path,
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Save one fixture as a metadata-free PNG plus deterministic JSON."""
    if not isinstance(fixture, SyntheticFixture):
        raise TypeError("fixture must be a SyntheticFixture")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")

    png_path = Path(image_path)
    if png_path.suffix.lower() != ".png":
        raise ValueError("image_path must have a .png suffix")
    metadata_path = png_path.with_suffix(".json")

    if not overwrite and (png_path.exists() or metadata_path.exists()):
        raise FileExistsError("fixture output already exists")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    with fixture.to_image() as image:
        image.save(png_path, format="PNG", optimize=False, compress_level=9)

    serialized_metadata = json.dumps(
        asdict(fixture.metadata),
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    metadata_path.write_text(serialized_metadata + "\n", encoding="utf-8", newline="\n")
    return png_path, metadata_path

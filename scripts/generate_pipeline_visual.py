"""Generate the public-synthetic, deterministic Phase 8 pipeline overview."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from datamatrix_reconstruction.degradation import (
    BrightnessConfig,
    ContrastConfig,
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
from datamatrix_reconstruction.pipeline import recover_with_known_corners
from datamatrix_reconstruction.synthetic import generate_fixture
from datamatrix_reconstruction.types import ImageShape, Point

CANVAS_SIZE = (1600, 620)
BACKGROUND = "#F4F7FA"
INK = "#14212B"
MUTED = "#536471"
ACCENT = "#087E8B"
CARD = "#FFFFFF"
CARD_BORDER = "#CFDAE1"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _corners(image: np.ndarray) -> OrderedCorners:
    height, width = image.shape
    return OrderedCorners(
        Point(0.0, 0.0),
        Point(float(width - 1), 0.0),
        Point(float(width - 1), float(height - 1)),
        Point(0.0, float(height - 1)),
    )


def _tile(image: np.ndarray, size: tuple[int, int]) -> Image.Image:
    source = Image.fromarray(image).convert("RGB")
    source.thumbnail(size, Image.Resampling.NEAREST)
    output = Image.new("RGB", size, "white")
    left = (size[0] - source.width) // 2
    top = (size[1] - source.height) // 2
    output.paste(source, (left, top))
    return output


def _grid_overlay(
    binary: np.ndarray,
    extent: object,
    orientation_degrees: int,
    rows: int,
    columns: int,
) -> np.ndarray:
    cropped = binary[extent.top : extent.bottom, extent.left : extent.right]
    oriented = np.rot90(cropped, k=orientation_degrees // 90)
    rgb = np.repeat(oriented[:, :, np.newaxis], 3, axis=2)
    height, width = oriented.shape
    for row in range(rows + 1):
        y = min(height - 1, round(row * height / rows))
        rgb[max(0, y - 1) : min(height, y + 1), :, :] = (8, 126, 139)
    for column in range(columns + 1):
        x = min(width - 1, round(column * width / columns))
        rgb[:, max(0, x - 1) : min(width, x + 1), :] = (8, 126, 139)
    return rgb


def generate_visual(output_path: Path) -> None:
    """Build the visual from a fixed payload, transform, and recovery path."""
    fixture = generate_fixture("PIPELINE-VISUAL-001", scale=7)
    degraded = apply_degradations(
        fixture.pixels,
        DegradationConfig(
            contrast=ContrastConfig(factor=0.72),
            brightness=BrightnessConfig(shift=16.0),
            blur=GaussianBlurConfig(kernel_size=5, sigma=1.2),
            noise=GaussianNoiseConfig(standard_deviation=14.0),
        ),
        seed=8801,
    ).image
    rotated = rotate_image(
        degraded,
        19.0,
        interpolation=InterpolationMode.LINEAR,
        tracked_corners=_corners(degraded),
    )
    recovery = recover_with_known_corners(
        rotated.image,
        rotated.transform.destination_corners,
        ImageShape(
            height=fixture.metadata.height,
            width=fixture.metadata.width,
        ),
        interpolation=InterpolationMode.LINEAR,
    )
    inferred = _grid_overlay(
        recovery.preprocessing.binary_mask,
        recovery.inference.symbol_extent,
        recovery.inference.orientation_degrees,
        recovery.inference.grid_shape.rows,
        recovery.inference.grid_shape.columns,
    )
    stages = (
        ("1", "Clean synthetic", fixture.pixels, "ZXing-C++ fixture"),
        (
            "2",
            "Controlled degradation",
            rotated.image,
            "blur + noise + rotation",
        ),
        (
            "3",
            "Rectified + preprocessed",
            recovery.preprocessing.binary_mask,
            "caller-supplied corners",
        ),
        (
            "4",
            "Inferred grid",
            inferred,
            "automatic shape + orientation",
        ),
        (
            "5",
            "Reconstructed",
            recovery.reconstructed_image,
            "square symbol modules",
        ),
    )

    canvas = Image.new("RGB", CANVAS_SIZE, BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (70, 42),
        "Transparent DataMatrix recovery pipeline",
        fill=INK,
        font=_font(34),
    )
    draw.text(
        (70, 92),
        "One approximately rectified symbol | public synthetic data only",
        fill=MUTED,
        font=_font(20),
    )
    card_width = 270
    card_height = 370
    gap = 32
    start_x = 61
    top = 145
    image_size = (218, 218)
    for index, (number, title, image, detail) in enumerate(stages):
        left = start_x + index * (card_width + gap)
        draw.rounded_rectangle(
            (left, top, left + card_width, top + card_height),
            radius=18,
            fill=CARD,
            outline=CARD_BORDER,
            width=2,
        )
        draw.ellipse((left + 20, top + 18, left + 52, top + 50), fill=ACCENT)
        draw.text(
            (left + 31, top + 22),
            number,
            fill="white",
            font=_font(17),
            anchor="ma",
        )
        draw.text(
            (left + 64, top + 22),
            title,
            fill=INK,
            font=_font(18),
        )
        tile = _tile(np.asarray(image), image_size)
        canvas.paste(tile, (left + 26, top + 72))
        draw.rectangle(
            (left + 26, top + 72, left + 26 + image_size[0], top + 72 + image_size[1]),
            outline=CARD_BORDER,
            width=1,
        )
        draw.text(
            (left + card_width // 2, top + 315),
            detail,
            fill=MUTED,
            font=_font(15),
            anchor="ma",
        )
        if index < len(stages) - 1:
            arrow_left = left + card_width + 7
            arrow_y = top + card_height // 2
            draw.line(
                (arrow_left, arrow_y, arrow_left + 18, arrow_y),
                fill=ACCENT,
                width=4,
            )
            draw.polygon(
                (
                    (arrow_left + 18, arrow_y - 7),
                    (arrow_left + 29, arrow_y),
                    (arrow_left + 18, arrow_y + 7),
                ),
                fill=ACCENT,
            )
    draw.text(
        (70, 555),
        (
            "Automatic: preprocessing, extent, orientation, grid shape, "
            "sampling, reconstruction"
        ),
        fill=INK,
        font=_font(17),
    )
    draw.text(
        (70, 584),
        (
            "Ground truth provided: four corners for geometric rectification "
            "| no arbitrary-scene localization"
        ),
        fill=MUTED,
        font=_font(16),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=False, compress_level=9)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/pipeline-overview.png"),
    )
    args = parser.parse_args()
    generate_visual(args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Minimal command-line interface for one approximately rectified symbol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .decoding import DecoderUnavailableError
from .pipeline import RecoveryConfig, RecoveryError, RecoveryResult, recover_rectified


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="datamatrix-reconstruct")
    subcommands = parser.add_subparsers(dest="command", required=True)
    recover = subcommands.add_parser(
        "recover",
        help="recover one approximately rectified grayscale DataMatrix symbol",
    )
    recover.add_argument("input", type=Path, help="input image containing one symbol")
    recover.add_argument("--output", type=Path, required=True)
    recover.add_argument(
        "--decode",
        action="store_true",
        help="validate stages with optional external ZXing-C++",
    )
    recover.add_argument("--metadata-output", type=Path)
    return parser


def _read_grayscale(path: Path) -> np.ndarray:
    try:
        encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    except OSError as error:
        raise ValueError(f"cannot read input image: {error}") from error
    image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2 or image.size == 0:
        raise ValueError("input is not a supported non-empty image")
    return np.array(image, dtype=np.uint8, copy=True, order="C")


def _write_png(path: Path, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("failed to encode reconstructed PNG")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encoded.tobytes())
    except OSError as error:
        raise ValueError(f"cannot write reconstructed PNG: {error}") from error


def _metadata(result: RecoveryResult) -> dict[str, Any]:
    inference = result.inference
    return {
        "input_pixel_sha256": result.input_pixel_sha256,
        "preprocessing": {
            "enhanced_pixel_sha256": result.preprocessing.enhanced_pixel_sha256,
            "binary_pixel_sha256": result.preprocessing.binary_pixel_sha256,
            "threshold_method": result.preprocessing.threshold_method.value,
            "selected_threshold": result.preprocessing.selected_threshold,
            "resolved_polarity": result.preprocessing.resolved_polarity.value,
        },
        "inference": {
            "symbol_extent": {
                "top": inference.symbol_extent.top,
                "left": inference.symbol_extent.left,
                "bottom": inference.symbol_extent.bottom,
                "right": inference.symbol_extent.right,
            },
            "orientation_degrees": inference.orientation_degrees,
            "grid_shape": {
                "rows": inference.grid_shape.rows,
                "columns": inference.grid_shape.columns,
            },
            "finder_score": inference.finder_pattern.overall,
            "candidate_score": inference.candidate_score,
            "candidate_margin": inference.candidate_margin,
            "mean_sampling_confidence": inference.mean_sampling_confidence,
            "logical_grid_sha256": inference.module_grid.logical_sha256,
            "reconstructed_pixel_sha256": (
                inference.reconstruction.reconstructed_pixel_sha256
            ),
        },
        "decode": {
            item.stage.value: {
                "success": item.result.success,
                "text": item.result.text,
                "failure_reason": item.result.failure_reason,
            }
            for item in result.decode_results
        },
    }


def _write_metadata(path: Path, result: RecoveryResult) -> None:
    serialized = json.dumps(_metadata(result), indent=2, sort_keys=True) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialized, encoding="utf-8", newline="\n")
    except OSError as error:
        raise ValueError(f"cannot write metadata JSON: {error}") from error


def _recover(args: argparse.Namespace) -> int:
    image = _read_grayscale(args.input)
    result = recover_rectified(
        image,
        RecoveryConfig(validate_with_decoder=args.decode),
    )
    _write_png(args.output, result.reconstructed_image)
    if args.metadata_output is not None:
        _write_metadata(args.metadata_output, result)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and convert ordinary input/recovery failures to exit code 2."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "recover":
            return _recover(args)
    except (DecoderUnavailableError, RecoveryError, TypeError, ValueError) as error:
        print(f"datamatrix-reconstruct: {error}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

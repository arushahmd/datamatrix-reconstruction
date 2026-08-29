"""Regenerate the frozen deterministic synthetic recovery benchmark offline."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from datamatrix_reconstruction.degradation import (
    BrightnessConfig,
    ContrastConfig,
    DegradationConfig,
    GaussianBlurConfig,
    GaussianNoiseConfig,
    OcclusionConfig,
    apply_degradations,
)
from datamatrix_reconstruction.evaluation import (
    BenchmarkStatus,
    CaseEvaluation,
    evaluate_recovery,
    failed_case,
    summarize_evaluations,
)
from datamatrix_reconstruction.geometry import (
    InterpolationMode,
    NormalizedCornerDisplacements,
    OrderedCorners,
    PerspectiveDistortionConfig,
    apply_perspective_distortion,
    rotate_image,
    transform_points,
)
from datamatrix_reconstruction.grid import (
    ModuleGrid,
    extract_reference_grid,
)
from datamatrix_reconstruction.pipeline import (
    DECODE_QUIET_ZONE_MODULES,
    RecoveryConfig,
    RecoveryError,
    RecoveryStage,
    recover_rectified,
    recover_with_known_corners,
)
from datamatrix_reconstruction.synthetic import SyntheticFixture, generate_fixture
from datamatrix_reconstruction.types import BoundingBox, ImageShape, Point

REQUIRED_CATEGORIES = {
    "CLEAN_CONTROL",
    "PHOTOMETRIC_MILD",
    "PHOTOMETRIC_MODERATE",
    "PHOTOMETRIC_SEVERE",
    "OCCLUSION",
    "GEOMETRY",
    "COMBINED",
}


def _load_config(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    config = json.loads(raw)
    cases = config.get("cases")
    if not isinstance(cases, list) or not 30 <= len(cases) <= 80:
        raise ValueError("benchmark config must contain 30 to 80 cases")
    identifiers = [case["id"] for case in cases]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("benchmark case IDs must be unique")
    categories = {case["category"] for case in cases}
    if categories != REQUIRED_CATEGORIES:
        raise ValueError("benchmark categories do not match the frozen design")
    payloads = set(config.get("payloads", []))
    if any(case["payload"] not in payloads for case in cases):
        raise ValueError("every case payload must be declared in payloads")
    if not config.get("design_frozen_before_results"):
        raise ValueError("benchmark design must be marked frozen before execution")
    return config, sha256(raw).hexdigest()


def _reference_symbol(fixture: SyntheticFixture, scale: int) -> ModuleGrid:
    """Independently remove only all-light outer cells after prediction."""
    full = extract_reference_grid(fixture.pixels, scale).values
    active_rows = np.flatnonzero(np.any(full, axis=1))
    active_columns = np.flatnonzero(np.any(full, axis=0))
    if active_rows.size == 0 or active_columns.size == 0:
        raise ValueError("reference raster contains no symbol")
    top, bottom = int(active_rows[0]), int(active_rows[-1]) + 1
    left, right = int(active_columns[0]), int(active_columns[-1]) + 1
    return ModuleGrid.from_array(full[top:bottom, left:right])


def _occlusion_box(image: np.ndarray, values: Sequence[float]) -> BoundingBox:
    if len(values) != 4:
        raise ValueError("normalized occlusion must contain x, y, width, height")
    height, width = image.shape
    x = min(width - 1, max(0, round(float(values[0]) * width)))
    y = min(height - 1, max(0, round(float(values[1]) * height)))
    box_width = max(1, round(float(values[2]) * width))
    box_height = max(1, round(float(values[3]) * height))
    return BoundingBox(
        x=x,
        y=y,
        width=min(box_width, width - x),
        height=min(box_height, height - y),
    )


def _photometric_config(
    image: np.ndarray,
    values: dict[str, Any],
) -> DegradationConfig:
    contrast = (
        ContrastConfig(factor=values["contrast"]) if "contrast" in values else None
    )
    brightness = (
        BrightnessConfig(shift=values["brightness"]) if "brightness" in values else None
    )
    blur = (
        GaussianBlurConfig(
            kernel_size=values["blur_kernel"],
            sigma=values["blur_sigma"],
        )
        if "blur_kernel" in values
        else None
    )
    noise = (
        GaussianNoiseConfig(standard_deviation=values["noise_standard_deviation"])
        if "noise_standard_deviation" in values
        else None
    )
    occlusion = (
        OcclusionConfig(boxes=(_occlusion_box(image, values["occlusion"]),))
        if "occlusion" in values
        else None
    )
    return DegradationConfig(
        contrast=contrast,
        brightness=brightness,
        blur=blur,
        noise=noise,
        occlusion=occlusion,
    )


def _image_corners(image: np.ndarray) -> OrderedCorners:
    height, width = image.shape
    return OrderedCorners(
        Point(0.0, 0.0),
        Point(float(width - 1), 0.0),
        Point(float(width - 1), float(height - 1)),
        Point(0.0, float(height - 1)),
    )


def _perspective_config(
    values: Sequence[Sequence[float]],
) -> PerspectiveDistortionConfig:
    if len(values) != 4:
        raise ValueError("perspective displacements require four corners")
    points = tuple(Point(float(value[0]), float(value[1])) for value in values)
    return PerspectiveDistortionConfig(
        displacements=NormalizedCornerDisplacements(*points),
        interpolation=InterpolationMode.LINEAR,
        fill_value=255,
    )


def _apply_geometry(
    image: np.ndarray,
    values: dict[str, Any],
) -> tuple[np.ndarray, OrderedCorners, ImageShape]:
    original_shape = ImageShape(height=int(image.shape[0]), width=int(image.shape[1]))
    original_corners = _image_corners(image)
    kind = values["kind"]
    if kind == "rotation":
        rotated = rotate_image(
            image,
            values["angle_degrees"],
            interpolation=InterpolationMode.LINEAR,
            tracked_corners=original_corners,
        )
        return rotated.image, rotated.transform.destination_corners, original_shape
    if kind == "perspective":
        distorted = apply_perspective_distortion(
            image,
            _perspective_config(values["displacements"]),
        )
        return (
            distorted.image,
            distorted.transform.destination_corners,
            original_shape,
        )
    if kind == "rotation_perspective":
        rotated = rotate_image(
            image,
            values["angle_degrees"],
            interpolation=InterpolationMode.LINEAR,
            tracked_corners=original_corners,
        )
        distorted = apply_perspective_distortion(
            rotated.image,
            _perspective_config(values["displacements"]),
        )
        transformed = transform_points(
            rotated.transform.destination_corners.as_tuple(),
            distorted.transform.homography,
        )
        return distorted.image, OrderedCorners(*transformed), original_shape
    raise ValueError(f"unsupported geometry kind: {kind}")


def _recover_case(
    case: dict[str, Any],
    *,
    scale: int,
) -> CaseEvaluation:
    fixture = generate_fixture(
        case["payload"],
        scale=scale,
        add_quiet_zone=True,
    )
    degradation = _photometric_config(fixture.pixels, case["photometric"])
    prepared = apply_degradations(
        fixture.pixels,
        degradation,
        seed=case["seed"],
    ).image
    geometry = case["geometry"]
    source_corners: OrderedCorners | None = None
    output_shape: ImageShape | None = None
    if geometry is not None:
        prepared, source_corners, output_shape = _apply_geometry(prepared, geometry)

    recovery_config = RecoveryConfig(validate_with_decoder=True)
    try:
        if geometry is None:
            recovery = recover_rectified(prepared, recovery_config)
        else:
            if source_corners is None or output_shape is None:
                raise RuntimeError("geometric case lacks supplied corner metadata")
            recovery = recover_with_known_corners(
                prepared,
                source_corners,
                output_shape,
                recovery_config,
                interpolation=InterpolationMode.LINEAR,
            )
    except RecoveryError as error:
        # Reference extraction happens only after the runtime prediction attempt.
        reference = _reference_symbol(fixture, scale)
        status = {
            RecoveryStage.RECTIFIED: BenchmarkStatus.RECTIFICATION_FAILED,
            RecoveryStage.PREPROCESSED: BenchmarkStatus.PREPROCESSING_FAILED,
            RecoveryStage.GRID_INFERENCE: (BenchmarkStatus.GRID_INFERENCE_REJECTED),
        }.get(error.stage, BenchmarkStatus.PREPROCESSING_FAILED)
        return failed_case(
            case_id=case["id"],
            category=case["category"],
            seed=case["seed"],
            expected_payload=case["payload"],
            expected_grid_shape=reference.shape,
            expected_orientation_degrees=0,
            status=status,
            decode_results=error.decode_results,
            failure_message=str(error),
        )

    # Ground truth is intentionally introduced only after inference completes.
    reference = _reference_symbol(fixture, scale)
    return evaluate_recovery(
        case_id=case["id"],
        category=case["category"],
        seed=case["seed"],
        expected_payload=case["payload"],
        expected_grid=reference,
        expected_orientation_degrees=0,
        recovery=recovery,
    )


def _write_json(path: Path, value: Any) -> None:
    serialized = json.dumps(value, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8", newline="\n")


def run_benchmark(
    config_path: Path,
    output_dir: Path,
    *,
    limit: int | None = None,
) -> tuple[list[CaseEvaluation], dict[str, Any]]:
    """Run all (or a deterministic prefix of) frozen cases without timing data."""
    config, config_hash = _load_config(config_path)
    configured_cases = config["cases"]
    selected_cases = configured_cases if limit is None else configured_cases[:limit]
    scale = int(config["fixture"]["scale"])
    evaluations = [_recover_case(case, scale=scale) for case in selected_cases]
    summary = summarize_evaluations(evaluations)
    results_document = {
        "schema_version": 1,
        "benchmark_config_sha256": config_hash,
        "case_count": len(evaluations),
        "decoder": "ZXing-C++",
        "decode_quiet_zone_modules": DECODE_QUIET_ZONE_MODULES,
        "cases": [evaluation.as_dict() for evaluation in evaluations],
    }
    summary_document = {
        "schema_version": 1,
        "benchmark_config_sha256": config_hash,
        "case_count": len(evaluations),
        "synthetic_only": True,
        "geometric_cases_use_known_corners": True,
        "module_error_rate_excludes_rejected_or_shape-mismatched_cases": True,
        **summary,
    }
    _write_json(output_dir / "benchmark_results.json", results_document)
    _write_json(output_dir / "benchmark_summary.json", summary_document)
    return evaluations, summary_document


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("benchmark/benchmark_config.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark"))
    parser.add_argument("--limit", type=int)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    evaluations, summary = run_benchmark(
        args.config,
        args.output_dir,
        limit=args.limit,
    )
    overall = summary["overall"]
    print(f"Cases: {len(evaluations)}")
    print(
        "Accepted: "
        f"{overall['inference_acceptance']['count']}/"
        f"{overall['inference_acceptance']['denominator']}"
    )
    print(
        "Grid exact: "
        f"{overall['grid_shape_exact_all_cases']['count']}/"
        f"{overall['grid_shape_exact_all_cases']['denominator']}"
    )
    print(
        "Decode exact (input/preprocessed/reconstructed): "
        f"{overall['decode_exact']['input']['count']}/"
        f"{overall['decode_exact']['preprocessed']['count']}/"
        f"{overall['decode_exact']['reconstructed']['count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

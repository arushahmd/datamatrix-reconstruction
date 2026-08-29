"""Explicit per-case and aggregate metrics for the synthetic benchmark."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from statistics import mean, median
from typing import Any

from .decoding import DecodeResult
from .grid import GridShape, ModuleGrid, module_error_rate
from .pipeline import RecoveryResult, RecoveryStage, StageDecodeResult

__all__ = (
    "BenchmarkStatus",
    "CaseEvaluation",
    "DecodeEvaluation",
    "evaluate_recovery",
    "failed_case",
    "rejected_case",
    "summarize_evaluations",
)


class BenchmarkStatus(StrEnum):
    """Smallest useful set of terminal benchmark outcomes."""

    SUCCESS = "SUCCESS"
    PREPROCESSING_FAILED = "PREPROCESSING_FAILED"
    RECTIFICATION_FAILED = "RECTIFICATION_FAILED"
    GRID_INFERENCE_REJECTED = "GRID_INFERENCE_REJECTED"
    GRID_SHAPE_MISMATCH = "GRID_SHAPE_MISMATCH"
    ORIENTATION_MISMATCH = "ORIENTATION_MISMATCH"
    MODULE_ERRORS = "MODULE_ERRORS"
    DECODE_FAILED = "DECODE_FAILED"


@dataclass(frozen=True, slots=True)
class DecodeEvaluation:
    """Whether the decoder returned text and whether it exactly matched."""

    returned: bool
    exact_match: bool
    text: str | None
    failure_reason: str | None

    @classmethod
    def from_result(
        cls, result: DecodeResult, expected_payload: str
    ) -> DecodeEvaluation:
        return cls(
            returned=result.success,
            exact_match=result.success and result.text == expected_payload,
            text=result.text,
            failure_reason=result.failure_reason,
        )

    @classmethod
    def not_attempted(cls) -> DecodeEvaluation:
        return cls(
            returned=False,
            exact_match=False,
            text=None,
            failure_reason="not_attempted",
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "returned": self.returned,
            "exact_match": self.exact_match,
            "text": self.text,
            "failure_reason": self.failure_reason,
        }


@dataclass(frozen=True, slots=True)
class CaseEvaluation:
    """Deterministic logical result for one frozen benchmark case."""

    case_id: str
    category: str
    seed: int
    expected_payload: str
    status: BenchmarkStatus
    inference_accepted: bool
    expected_grid_shape: GridShape
    inferred_grid_shape: GridShape | None
    expected_orientation_degrees: int
    inferred_orientation_degrees: int | None
    grid_shape_exact: bool
    orientation_exact: bool
    module_error_rate: float | None
    mean_sampling_confidence: float | None
    finder_score: float | None
    candidate_margin: float | None
    input_decode: DecodeEvaluation
    preprocessed_decode: DecodeEvaluation
    reconstructed_decode: DecodeEvaluation
    failure_message: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "seed": self.seed,
            "expected_payload": self.expected_payload,
            "status": self.status.value,
            "inference_accepted": self.inference_accepted,
            "expected_grid_shape": {
                "rows": self.expected_grid_shape.rows,
                "columns": self.expected_grid_shape.columns,
            },
            "inferred_grid_shape": (
                None
                if self.inferred_grid_shape is None
                else {
                    "rows": self.inferred_grid_shape.rows,
                    "columns": self.inferred_grid_shape.columns,
                }
            ),
            "expected_orientation_degrees": self.expected_orientation_degrees,
            "inferred_orientation_degrees": self.inferred_orientation_degrees,
            "grid_shape_exact": self.grid_shape_exact,
            "orientation_exact": self.orientation_exact,
            "module_error_rate": self.module_error_rate,
            "mean_sampling_confidence": self.mean_sampling_confidence,
            "finder_score": self.finder_score,
            "candidate_margin": self.candidate_margin,
            "decode": {
                RecoveryStage.INPUT.value: self.input_decode.as_dict(),
                RecoveryStage.PREPROCESSED.value: self.preprocessed_decode.as_dict(),
                RecoveryStage.RECONSTRUCTED.value: (
                    self.reconstructed_decode.as_dict()
                ),
            },
            "failure_message": self.failure_message,
        }


def _decode_map(
    results: tuple[StageDecodeResult, ...],
    expected_payload: str,
) -> dict[RecoveryStage, DecodeEvaluation]:
    return {
        item.stage: DecodeEvaluation.from_result(item.result, expected_payload)
        for item in results
    }


def _decode_at(
    decoded: dict[RecoveryStage, DecodeEvaluation],
    stage: RecoveryStage,
) -> DecodeEvaluation:
    return decoded.get(stage, DecodeEvaluation.not_attempted())


def evaluate_recovery(
    *,
    case_id: str,
    category: str,
    seed: int,
    expected_payload: str,
    expected_grid: ModuleGrid,
    expected_orientation_degrees: int,
    recovery: RecoveryResult,
) -> CaseEvaluation:
    """Compare a completed prediction to reference data only after inference."""
    inferred_shape = recovery.inference.grid_shape
    grid_exact = inferred_shape == expected_grid.shape
    orientation_exact = (
        recovery.inference.orientation_degrees == expected_orientation_degrees
    )
    error_rate = (
        module_error_rate(expected_grid, recovery.module_grid) if grid_exact else None
    )
    decoded = _decode_map(recovery.decode_results, expected_payload)
    reconstructed_decode = _decode_at(
        decoded,
        RecoveryStage.RECONSTRUCTED,
    )
    if not grid_exact:
        status = BenchmarkStatus.GRID_SHAPE_MISMATCH
    elif not orientation_exact:
        status = BenchmarkStatus.ORIENTATION_MISMATCH
    elif error_rate is not None and error_rate > 0.0:
        status = BenchmarkStatus.MODULE_ERRORS
    elif not reconstructed_decode.exact_match:
        status = BenchmarkStatus.DECODE_FAILED
    else:
        status = BenchmarkStatus.SUCCESS
    return CaseEvaluation(
        case_id=case_id,
        category=category,
        seed=seed,
        expected_payload=expected_payload,
        status=status,
        inference_accepted=True,
        expected_grid_shape=expected_grid.shape,
        inferred_grid_shape=inferred_shape,
        expected_orientation_degrees=expected_orientation_degrees,
        inferred_orientation_degrees=recovery.inference.orientation_degrees,
        grid_shape_exact=grid_exact,
        orientation_exact=orientation_exact,
        module_error_rate=error_rate,
        mean_sampling_confidence=recovery.inference.mean_sampling_confidence,
        finder_score=recovery.inference.finder_pattern.overall,
        candidate_margin=recovery.inference.candidate_margin,
        input_decode=_decode_at(decoded, RecoveryStage.INPUT),
        preprocessed_decode=_decode_at(decoded, RecoveryStage.PREPROCESSED),
        reconstructed_decode=reconstructed_decode,
    )


def rejected_case(
    *,
    case_id: str,
    category: str,
    seed: int,
    expected_payload: str,
    expected_grid_shape: GridShape,
    expected_orientation_degrees: int,
    decode_results: tuple[StageDecodeResult, ...],
    failure_message: str,
) -> CaseEvaluation:
    """Preserve an inference rejection without fabricating a prediction."""
    return failed_case(
        case_id=case_id,
        category=category,
        seed=seed,
        expected_payload=expected_payload,
        expected_grid_shape=expected_grid_shape,
        expected_orientation_degrees=expected_orientation_degrees,
        status=BenchmarkStatus.GRID_INFERENCE_REJECTED,
        decode_results=decode_results,
        failure_message=failure_message,
    )


def failed_case(
    *,
    case_id: str,
    category: str,
    seed: int,
    expected_payload: str,
    expected_grid_shape: GridShape,
    expected_orientation_degrees: int,
    status: BenchmarkStatus,
    decode_results: tuple[StageDecodeResult, ...],
    failure_message: str,
) -> CaseEvaluation:
    """Represent a pre-acceptance pipeline failure without a guessed grid."""
    if status not in (
        BenchmarkStatus.GRID_INFERENCE_REJECTED,
        BenchmarkStatus.PREPROCESSING_FAILED,
        BenchmarkStatus.RECTIFICATION_FAILED,
    ):
        raise ValueError("failed_case requires a pre-acceptance failure status")
    decoded = _decode_map(decode_results, expected_payload)
    return CaseEvaluation(
        case_id=case_id,
        category=category,
        seed=seed,
        expected_payload=expected_payload,
        status=status,
        inference_accepted=False,
        expected_grid_shape=expected_grid_shape,
        inferred_grid_shape=None,
        expected_orientation_degrees=expected_orientation_degrees,
        inferred_orientation_degrees=None,
        grid_shape_exact=False,
        orientation_exact=False,
        module_error_rate=None,
        mean_sampling_confidence=None,
        finder_score=None,
        candidate_margin=None,
        input_decode=_decode_at(decoded, RecoveryStage.INPUT),
        preprocessed_decode=_decode_at(decoded, RecoveryStage.PREPROCESSED),
        reconstructed_decode=DecodeEvaluation.not_attempted(),
        failure_message=failure_message,
    )


def _rate(count: int, denominator: int) -> dict[str, int | float]:
    return {
        "count": count,
        "denominator": denominator,
        "rate": float(count / denominator) if denominator else 0.0,
    }


def _summary_group(cases: list[CaseEvaluation]) -> dict[str, Any]:
    total = len(cases)
    accepted = [case for case in cases if case.inference_accepted]
    grid_exact = [case for case in cases if case.grid_shape_exact]
    orientation_exact = [case for case in cases if case.orientation_exact]
    mer_values = [
        case.module_error_rate for case in cases if case.module_error_rate is not None
    ]
    input_exact = sum(case.input_decode.exact_match for case in cases)
    preprocessed_exact = sum(case.preprocessed_decode.exact_match for case in cases)
    reconstructed_exact = sum(case.reconstructed_decode.exact_match for case in cases)
    return {
        "cases": total,
        "inference_acceptance": _rate(len(accepted), total),
        "grid_shape_exact_all_cases": _rate(len(grid_exact), total),
        "grid_shape_exact_accepted_cases": _rate(len(grid_exact), len(accepted)),
        "orientation_exact": _rate(len(orientation_exact), total),
        "module_error_rate": {
            "denominator": len(mer_values),
            "mean": float(mean(mer_values)) if mer_values else None,
            "median": float(median(mer_values)) if mer_values else None,
            "max": float(max(mer_values)) if mer_values else None,
        },
        "decode_exact": {
            RecoveryStage.INPUT.value: _rate(input_exact, total),
            RecoveryStage.PREPROCESSED.value: _rate(preprocessed_exact, total),
            RecoveryStage.RECONSTRUCTED.value: _rate(reconstructed_exact, total),
        },
        "wrongly_accepted": sum(
            case.inference_accepted
            and (not case.grid_shape_exact or not case.orientation_exact)
            for case in cases
        ),
        "status_counts": dict(
            sorted(Counter(case.status.value for case in cases).items())
        ),
    }


def summarize_evaluations(cases: list[CaseEvaluation]) -> dict[str, Any]:
    """Aggregate exact denominators overall and for every frozen category."""
    if not cases:
        raise ValueError("cases must not be empty")
    categories = sorted({case.category for case in cases})
    return {
        "overall": _summary_group(cases),
        "categories": {
            category: _summary_group(
                [case for case in cases if case.category == category]
            )
            for category in categories
        },
    }

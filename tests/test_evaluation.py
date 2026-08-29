from __future__ import annotations

from datamatrix_reconstruction.evaluation import (
    BenchmarkStatus,
    CaseEvaluation,
    DecodeEvaluation,
    summarize_evaluations,
)
from datamatrix_reconstruction.grid import GridShape


def _decode(exact: bool) -> DecodeEvaluation:
    return DecodeEvaluation(
        returned=exact,
        exact_match=exact,
        text="EXPECTED" if exact else None,
        failure_reason=None if exact else "no_datamatrix_found",
    )


def _case(
    case_id: str,
    *,
    category: str,
    accepted: bool,
    grid_exact: bool,
    mer: float | None,
    input_exact: bool,
    preprocessed_exact: bool,
    reconstructed_exact: bool,
) -> CaseEvaluation:
    return CaseEvaluation(
        case_id=case_id,
        category=category,
        seed=1,
        expected_payload="EXPECTED",
        status=(
            BenchmarkStatus.SUCCESS
            if accepted and grid_exact and mer == 0.0 and reconstructed_exact
            else BenchmarkStatus.GRID_INFERENCE_REJECTED
        ),
        inference_accepted=accepted,
        expected_grid_shape=GridShape(10, 10),
        inferred_grid_shape=GridShape(10, 10) if accepted else None,
        expected_orientation_degrees=0,
        inferred_orientation_degrees=0 if accepted else None,
        grid_shape_exact=grid_exact,
        orientation_exact=accepted,
        module_error_rate=mer,
        mean_sampling_confidence=1.0 if accepted else None,
        finder_score=1.0 if accepted else None,
        candidate_margin=0.1 if accepted else None,
        input_decode=_decode(input_exact),
        preprocessed_decode=_decode(preprocessed_exact),
        reconstructed_decode=_decode(reconstructed_exact),
    )


def test_summary_uses_explicit_all_and_accepted_denominators() -> None:
    cases = [
        _case(
            "accepted",
            category="A",
            accepted=True,
            grid_exact=True,
            mer=0.1,
            input_exact=False,
            preprocessed_exact=True,
            reconstructed_exact=True,
        ),
        _case(
            "rejected",
            category="A",
            accepted=False,
            grid_exact=False,
            mer=None,
            input_exact=True,
            preprocessed_exact=True,
            reconstructed_exact=False,
        ),
    ]

    overall = summarize_evaluations(cases)["overall"]

    assert overall["inference_acceptance"] == {
        "count": 1,
        "denominator": 2,
        "rate": 0.5,
    }
    assert overall["grid_shape_exact_all_cases"]["denominator"] == 2
    assert overall["grid_shape_exact_accepted_cases"]["denominator"] == 1
    assert overall["module_error_rate"]["denominator"] == 1
    assert overall["module_error_rate"]["mean"] == 0.1
    assert overall["decode_exact"]["input"]["count"] == 1
    assert overall["decode_exact"]["preprocessed"]["count"] == 2
    assert overall["decode_exact"]["reconstructed"]["count"] == 1


def test_summary_preserves_every_category_and_status() -> None:
    cases = [
        _case(
            "a",
            category="A",
            accepted=True,
            grid_exact=True,
            mer=0.0,
            input_exact=True,
            preprocessed_exact=True,
            reconstructed_exact=True,
        ),
        _case(
            "b",
            category="B",
            accepted=False,
            grid_exact=False,
            mer=None,
            input_exact=False,
            preprocessed_exact=False,
            reconstructed_exact=False,
        ),
    ]

    summary = summarize_evaluations(cases)

    assert set(summary["categories"]) == {"A", "B"}
    assert summary["overall"]["status_counts"] == {
        "GRID_INFERENCE_REJECTED": 1,
        "SUCCESS": 1,
    }

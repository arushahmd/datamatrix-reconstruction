from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

from scripts.run_benchmark import run_benchmark

ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "benchmark" / "benchmark_config.json"


def _config() -> dict[str, object]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def test_frozen_benchmark_has_fixed_case_count_ids_and_categories() -> None:
    config = _config()
    cases = config["cases"]
    expected_ids = (
        [f"clean-control-{index:03d}" for index in range(1, 6)]
        + [f"photometric-mild-{index:03d}" for index in range(1, 6)]
        + [f"photometric-moderate-{index:03d}" for index in range(1, 6)]
        + [f"photometric-severe-{index:03d}" for index in range(1, 6)]
        + [f"occlusion-{index:03d}" for index in range(1, 6)]
        + [
            "geometry-rotation-001",
            "geometry-rotation-002",
            "geometry-perspective-001",
            "geometry-perspective-002",
            "geometry-combined-001",
        ]
        + [f"combined-{index:03d}" for index in range(1, 6)]
    )

    assert config["design_frozen_before_results"] is True
    assert len(cases) == 35
    assert [case["id"] for case in cases] == expected_ids
    assert Counter(case["category"] for case in cases) == {
        "CLEAN_CONTROL": 5,
        "PHOTOMETRIC_MILD": 5,
        "PHOTOMETRIC_MODERATE": 5,
        "PHOTOMETRIC_SEVERE": 5,
        "OCCLUSION": 5,
        "GEOMETRY": 5,
        "COMBINED": 5,
    }


def test_benchmark_payloads_and_seeds_are_separate_from_development_samples() -> None:
    config = _config()
    benchmark_payloads = set(config["payloads"])
    benchmark_seeds = {case["seed"] for case in config["cases"]}
    development_payloads: set[str] = set()
    development_seeds: set[int] = set()
    for path in (ROOT / "data" / "sample").rglob("*.json"):
        document = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(document.get("payload"), str):
            development_payloads.add(document["payload"])
        if isinstance(document.get("seed"), int):
            development_seeds.add(document["seed"])

    assert benchmark_payloads.isdisjoint(development_payloads)
    assert benchmark_seeds.isdisjoint(development_seeds)


def test_only_explicit_geometric_cases_supply_corners() -> None:
    cases = _config()["cases"]

    for case in cases:
        if case["category"] in {"GEOMETRY", "COMBINED"}:
            assert case["geometry"] is not None
        else:
            assert case["geometry"] is None


def test_runtime_recovery_calls_have_no_reference_hints() -> None:
    source = (ROOT / "scripts" / "run_benchmark.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    recovery_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"recover_rectified", "recover_with_known_corners"}
    ]

    assert recovery_calls
    for call in recovery_calls:
        keyword_names = {keyword.arg for keyword in call.keywords}
        assert "expected_grid" not in keyword_names
        assert "expected_orientation" not in keyword_names
        assert "reference" not in keyword_names
    assert source.index("recovery = recover_rectified") < source.index(
        "reference = _reference_symbol"
    )
    assert "requests" not in source
    assert "urllib" not in source


def test_benchmark_non_timing_smoke_output_is_byte_deterministic(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"

    run_benchmark(CONFIG_PATH, first, limit=1)
    run_benchmark(CONFIG_PATH, second, limit=1)

    assert (first / "benchmark_results.json").read_bytes() == (
        second / "benchmark_results.json"
    ).read_bytes()
    assert (first / "benchmark_summary.json").read_bytes() == (
        second / "benchmark_summary.json"
    ).read_bytes()

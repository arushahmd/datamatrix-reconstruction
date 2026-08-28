from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from datamatrix_reconstruction.synthetic import (
    GENERATOR_NAME,
    SyntheticFixture,
    decode_fixture,
    generate_fixture,
    save_fixture,
)

SAMPLE_DIRECTORY = Path(__file__).parents[1] / "data" / "sample" / "clean"
SAMPLE_STEMS = (
    "synthetic-dm-001",
    "synthetic-dm-002",
    "portfolio-fixture-003",
)


def test_generate_fixture_returns_valid_grayscale_symbol() -> None:
    fixture = generate_fixture("SYNTHETIC-VALID-SYMBOL")

    assert isinstance(fixture, SyntheticFixture)
    assert fixture.metadata.width > 0
    assert fixture.metadata.height > 0
    assert fixture.pixels.shape == (
        fixture.metadata.height,
        fixture.metadata.width,
    )
    assert fixture.pixels.dtype == np.uint8
    assert set(np.unique(fixture.pixels)).issubset({0, 255})


def test_generation_is_deterministic() -> None:
    first = generate_fixture("SYNTHETIC-DETERMINISTIC", scale=3)
    second = generate_fixture("SYNTHETIC-DETERMINISTIC", scale=3)

    assert first.metadata == second.metadata
    assert np.array_equal(first.pixels, second.pixels)


def test_different_payloads_produce_different_pixels_and_hashes() -> None:
    first = generate_fixture("SYNTHETIC-DIFFERENCE-A")
    second = generate_fixture("SYNTHETIC-DIFFERENCE-B")

    assert first.metadata.pixel_sha256 != second.metadata.pixel_sha256
    assert not np.array_equal(first.pixels, second.pixels)


@pytest.mark.parametrize("payload", ("", "   ", "SYNTHETIC\nCONTROL"))
def test_invalid_payload_is_rejected(payload: str) -> None:
    with pytest.raises(ValueError):
        generate_fixture(payload)


def test_non_string_payload_is_rejected() -> None:
    with pytest.raises(TypeError):
        generate_fixture(b"SYNTHETIC-BYTES")  # type: ignore[arg-type]


@pytest.mark.parametrize("scale", (0, -1, 65))
def test_invalid_scale_range_is_rejected(scale: int) -> None:
    with pytest.raises(ValueError):
        generate_fixture("SYNTHETIC-SCALE", scale=scale)


@pytest.mark.parametrize("scale", (True, 1.5, "4"))
def test_non_integer_scale_is_rejected(scale: object) -> None:
    with pytest.raises(TypeError):
        generate_fixture("SYNTHETIC-SCALE", scale=scale)  # type: ignore[arg-type]


def test_clean_round_trip_returns_original_payload() -> None:
    payload = "SYNTHETIC-ROUND-TRIP"
    fixture = generate_fixture(payload)

    assert decode_fixture(fixture) == payload


def test_quiet_zone_configuration_changes_border_extent() -> None:
    scale = 4
    with_quiet_zone = generate_fixture(
        "SYNTHETIC-QUIET-ZONE",
        scale=scale,
        add_quiet_zone=True,
    )
    without_quiet_zone = generate_fixture(
        "SYNTHETIC-QUIET-ZONE",
        scale=scale,
        add_quiet_zone=False,
    )

    expected_width = without_quiet_zone.metadata.width + 2 * scale
    expected_height = without_quiet_zone.metadata.height + 2 * scale
    assert with_quiet_zone.metadata.width == expected_width
    assert with_quiet_zone.metadata.height == expected_height
    assert decode_fixture(without_quiet_zone) == "SYNTHETIC-QUIET-ZONE"


def test_non_boolean_quiet_zone_is_rejected() -> None:
    with pytest.raises(TypeError):
        generate_fixture(
            "SYNTHETIC-QUIET-ZONE",
            add_quiet_zone=1,  # type: ignore[arg-type]
        )


def test_generation_does_not_write_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    generate_fixture("SYNTHETIC-IN-MEMORY")

    assert list(tmp_path.iterdir()) == []


def test_save_fixture_creates_only_png_and_json(tmp_path: Path) -> None:
    fixture = generate_fixture("SYNTHETIC-SAVE")

    png_path, metadata_path = save_fixture(fixture, tmp_path / "fixture.png")

    assert {path.name for path in tmp_path.iterdir()} == {"fixture.png", "fixture.json"}
    assert png_path == tmp_path / "fixture.png"
    assert metadata_path == tmp_path / "fixture.json"
    assert json.loads(metadata_path.read_text(encoding="utf-8")) == asdict(
        fixture.metadata
    )
    with Image.open(png_path) as image:
        assert image.mode == "L"
        assert image.size == (fixture.metadata.width, fixture.metadata.height)
        assert not image.getexif()


def test_metadata_contains_no_environment_specific_paths() -> None:
    metadata = asdict(generate_fixture("SYNTHETIC-METADATA").metadata)
    serialized = json.dumps(metadata, sort_keys=True)

    assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", serialized)
    assert not any("path" in key.lower() for key in metadata)
    assert metadata["generator"] == GENERATOR_NAME


@pytest.mark.parametrize("stem", SAMPLE_STEMS)
def test_committed_sample_matches_fresh_generation(stem: str) -> None:
    png_path = SAMPLE_DIRECTORY / f"{stem}.png"
    metadata_path = SAMPLE_DIRECTORY / f"{stem}.json"
    committed_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    generated = generate_fixture(
        committed_metadata["payload"],
        scale=committed_metadata["scale"],
        add_quiet_zone=committed_metadata["quiet_zone"],
    )

    generated_metadata = asdict(generated.metadata)
    generated_version = generated_metadata.pop("generator_version")
    committed_version = committed_metadata.pop("generator_version")
    assert generated_metadata == committed_metadata
    assert isinstance(generated_version, str) and generated_version
    assert isinstance(committed_version, str) and committed_version
    with Image.open(png_path) as image:
        committed_pixels = np.asarray(image, dtype=np.uint8)
        assert image.mode == "L"
        assert not image.getexif()
        assert image.info == {}
    assert np.array_equal(committed_pixels, generated.pixels)
    assert decode_fixture(generated) == committed_metadata["payload"]

from __future__ import annotations

import json
from pathlib import Path

import cv2

from datamatrix_reconstruction.cli import main
from datamatrix_reconstruction.synthetic import generate_fixture


def _write_png(path: Path, image: object) -> None:
    success, encoded = cv2.imencode(".png", image)
    assert success
    path.write_bytes(encoded.tobytes())


def test_cli_recovers_input_and_writes_metadata(tmp_path: Path) -> None:
    fixture = generate_fixture("CLI-SYNTHETIC-001", scale=6)
    source = tmp_path / "source.png"
    output = tmp_path / "reconstructed.png"
    metadata = tmp_path / "metadata.json"
    _write_png(source, fixture.pixels)

    exit_code = main(
        [
            "recover",
            str(source),
            "--output",
            str(output),
            "--decode",
            "--metadata-output",
            str(metadata),
        ]
    )

    assert exit_code == 0
    assert output.is_file()
    document = json.loads(metadata.read_text(encoding="utf-8"))
    assert document["inference"]["orientation_degrees"] == 0
    assert document["decode"]["reconstructed"]["text"] == "CLI-SYNTHETIC-001"


def test_cli_invalid_input_has_clean_error(
    tmp_path: Path,
    capsys: object,
) -> None:
    source = tmp_path / "invalid.png"
    source.write_text("not an image", encoding="utf-8")

    exit_code = main(["recover", str(source), "--output", str(tmp_path / "output.png")])

    assert exit_code == 2
    error = capsys.readouterr().err
    assert "not a supported" in error
    assert "Traceback" not in error

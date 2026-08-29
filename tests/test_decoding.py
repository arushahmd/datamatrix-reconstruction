from __future__ import annotations

import inspect

import numpy as np
import pytest

import datamatrix_reconstruction.decoding as decoding_module
from datamatrix_reconstruction.decoding import (
    DecoderUnavailableError,
    decode_datamatrix,
)
from datamatrix_reconstruction.grid import (
    extract_reference_grid,
    render_module_grid,
)
from datamatrix_reconstruction.synthetic import generate_fixture


def test_external_decoder_returns_exact_payload() -> None:
    fixture = generate_fixture("DECODER-EXACT-001", scale=5)

    result = decode_datamatrix(fixture.pixels)

    assert result.success
    assert result.text == "DECODER-EXACT-001"
    assert result.failure_reason is None


def test_external_decoder_represents_no_result_cleanly() -> None:
    blank = np.full((64, 64), 255, dtype=np.uint8)

    result = decode_datamatrix(blank)

    assert not result.success
    assert result.text is None
    assert result.failure_reason == "no_datamatrix_found"


def test_missing_optional_dependency_has_install_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(_name: str) -> object:
        raise ModuleNotFoundError("No module named 'zxingcpp'", name="zxingcpp")

    monkeypatch.setattr(decoding_module, "import_module", missing)

    with pytest.raises(DecoderUnavailableError, match=r"optional.*decode.*extra"):
        decode_datamatrix(np.full((16, 16), 255, dtype=np.uint8))


def test_reconstructed_symbol_decodes_with_one_module_quiet_zone() -> None:
    fixture = generate_fixture("DECODER-RECONSTRUCTED-001", scale=5)
    full_grid = extract_reference_grid(fixture.pixels, fixture.metadata.scale)
    values = full_grid.values
    active_rows = np.flatnonzero(np.any(values, axis=1))
    active_columns = np.flatnonzero(np.any(values, axis=0))
    symbol = values[
        int(active_rows[0]) : int(active_rows[-1]) + 1,
        int(active_columns[0]) : int(active_columns[-1]) + 1,
    ]
    reconstructed = render_module_grid(
        type(full_grid).from_array(symbol),
        pixels_per_cell=8,
        padding_cells=1,
    )

    result = decode_datamatrix(reconstructed, is_pure=True)

    assert result.success
    assert result.text == "DECODER-RECONSTRUCTED-001"


def test_decoder_module_is_only_a_thin_external_adapter() -> None:
    source = inspect.getsource(decoding_module)

    assert "create_barcode" not in source
    assert "error_correction" not in source
    assert "reed_solomon" not in source
    assert "read_barcodes" in source

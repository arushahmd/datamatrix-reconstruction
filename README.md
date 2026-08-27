# datamatrix-reconstruction

`datamatrix-reconstruction` is a classical computer-vision project for developing and evaluating techniques that reconstruct degraded DataMatrix symbols using reproducible synthetic inputs.

This is a fresh, self-contained implementation inspired by earlier professional computer-vision experimentation. Proprietary datasets, models, images, coordinates, and internal assets are not included.

The repository is being developed incrementally. It does not yet implement degradation, reconstruction, or evaluation algorithms.

## Implemented

- Foundational geometry and image-shape data types
- Standards-compliant synthetic DataMatrix fixture generation
- Clean-symbol round-trip validation using ZXing-C++
- Deterministic synthetic degradation utilities:
  - Gaussian blur
  - Additive Gaussian noise
  - Contrast reduction
  - Brightness adjustment
  - Rectangular occlusion

[ZXing-C++](https://github.com/zxing-cpp/zxing-cpp) is used only as an external standards implementation for fixture generation and validation. DataMatrix encoding and decoding are not presented as original work, and no third-party source code is vendored here.

## Development

Python 3.11 or later is required.

```shell
python -m pip install --editable ".[dev]"
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

## Planned scope

Development is proceeding through the following stages:

```text
synthetic symbol generation [implemented]
→ controlled degradation [implemented]
→ preprocessing [planned]
→ geometric rectification [planned]
→ grid inference [planned]
→ module reconstruction [planned]
→ optional standard decoder integration [planned]
→ quantitative evaluation [planned]
```

```text
clean synthetic symbol
        ↓
controlled degradation
        ↓
degraded synthetic fixture
```

Controlled synthetic degradations are test fixtures and are not claimed to reproduce the full distribution of real industrial imaging failures. Preprocessing, geometry, grid inference, reconstruction, and evaluation remain planned and are not implemented.

# datamatrix-reconstruction

`datamatrix-reconstruction` is a classical computer-vision project for developing and evaluating techniques that reconstruct degraded DataMatrix symbols using reproducible synthetic inputs.

This is a fresh, self-contained implementation inspired by earlier professional computer-vision experimentation. Proprietary datasets, models, images, coordinates, and internal assets are not included.

The repository is being developed incrementally. Phase 1 contains only Python package infrastructure, foundational geometry types, tests, and continuous-integration configuration. It does not yet implement symbol generation, degradation, reconstruction, decoding, or evaluation algorithms.

## Development

Python 3.11 or later is required.

```shell
python -m pip install --editable ".[dev]"
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

## Planned scope

Future work may progress through the following stages:

```text
synthetic symbol
→ controlled degradation
→ preprocessing
→ geometric rectification
→ grid inference
→ module reconstruction
→ optional standard decoder
→ quantitative evaluation
```

These stages describe the intended direction; they are not all implemented yet.

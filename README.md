# datamatrix-reconstruction

`datamatrix-reconstruction` is a classical computer-vision project for developing and evaluating techniques that reconstruct degraded DataMatrix symbols using reproducible synthetic inputs.

This self-contained implementation is informed by earlier professional computer-vision experimentation with degraded DataMatrix imagery; proprietary datasets, coordinates, models, and imagery are intentionally excluded.

The repository is being developed incrementally. It does not yet implement automatic symbol localization, corner detection, grid-shape inference, or a full recovery benchmark.

## Implemented

- Foundational immutable geometry and image-shape data types
- Standards-compliant synthetic DataMatrix fixture generation
- Clean-symbol round-trip validation using ZXing-C++
- Deterministic controlled photometric degradation utilities:
  - Gaussian blur
  - Additive Gaussian noise
  - Contrast reduction
  - Brightness adjustment
  - Rectangular occlusion
- Deterministic preprocessing:
  - CLAHE local contrast enhancement
  - Median denoising
  - Otsu and adaptive Gaussian thresholding
  - Explicit or border-based automatic polarity normalization
- Controlled geometric distortions:
  - Arbitrary-angle rotation with optional canvas expansion
  - Bounded normalized perspective displacement
- Known-corner perspective rectification using synthetic ground truth
- Known-grid module reconstruction:
  - Exact full-raster reference extraction from clean, integer-scaled fixtures
  - Configurable central-cell sampling with black-fraction evidence
  - Square-cell black/white rendering without antialiasing
  - Module Error Rate against public synthetic ground truth

The default preprocessing pipeline uses CLAHE with clip limit 2.0 and an 8×8 tile grid, a 3×3 median filter, Otsu thresholding, and automatic polarity normalization. Automatic polarity treats the majority of border pixels as background; this simple quiet-zone assumption may be wrong for tightly cropped symbols.

Geometry examples use explicit synthetic transforms and supplied ground-truth corners. Grid reconstruction likewise requires caller-supplied raster dimensions. Automatic DataMatrix localization, corner discovery, and grid-shape inference are not implemented.

[ZXing-C++](https://github.com/zxing-cpp/zxing-cpp) is used only as an external standards implementation for fixture generation and validation. DataMatrix encoding and decoding are not presented as original work, and no third-party source code is vendored here.

## Development

Python 3.11 or later is required.

```shell
python -m pip install --editable ".[dev,synthetic]"
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

## Planned scope

Development is proceeding through the following stages:

```text
synthetic symbol generation [implemented]
→ controlled photometric degradation [implemented]
→ preprocessing [implemented]
→ controlled geometric distortion [implemented]
→ known-corner rectification [implemented]
→ known-grid module sampling [implemented]
→ square-module reconstruction [implemented]
→ module-level synthetic validation [implemented]
→ automatic localization and grid-shape inference [planned]
→ optional standard decoder integration [planned]
→ full quantitative recovery evaluation [planned]
```

```text
clean synthetic symbol
        ↓
photometric + geometric degradation
        ↓
preprocessing
        ↓
known-corner geometric rectification
        ↓
known-grid module sampling
        ↓
square-module reconstruction
        ↓
module-level synthetic validation
        ↓
[planned] automatic localization / grid-shape inference
        ↓
[planned] full quantitative recovery evaluation
```

Controlled synthetic degradations are test fixtures and are not claimed to reproduce the full distribution of real industrial imaging failures. Known-ground-truth rectification and known-grid reconstruction validate isolated geometry and module-sampling code; they are not evidence that a symbol has been automatically localized, that its grid shape has been discovered, or that it has been decoded. Automatic localization, automatic grid-shape inference, and a full recovery benchmark remain planned.

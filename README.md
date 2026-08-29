# datamatrix-reconstruction

`datamatrix-reconstruction` is a reproducible classical-computer-vision pipeline
for reconstructing degraded DataMatrix symbols under controlled synthetic
conditions. It supports photometric preprocessing, known-corner geometric
rectification, automatic orientation/grid inference from finder-pattern
structure, square-module reconstruction, and optional independent decoder
validation.

![Synthetic DataMatrix recovery pipeline](docs/pipeline-overview.png)

The project uses public synthetic symbols only. It does not claim
arbitrary-photograph recovery, symbol detection, automatic corner detection,
industrial performance, or production readiness.

## Architecture

```text
standards-backed synthetic DataMatrix
        ↓
controlled corruption
        ↓
known-corner rectification (geometric cases only)
        ↓
photometric preprocessing
        ↓
automatic symbol extent + orientation + grid inference
        ↓
finder-pattern validation and ambiguity rejection
        ↓
module sampling
        ↓
square-module reconstruction
        ↓
optional independent ZXing-C++ decode validation
```

Automatic stages are photometric preprocessing, symbol-extent inference on one
roughly rectified input, quarter-turn orientation inference, grid-shape
inference, finder-pattern validation, module sampling, and reconstruction.

For geometric scenarios, the caller must provide four corners of the region
containing the symbol and its quiet zone. The pipeline performs perspective
rectification from those points; it does not discover the points or localize a
symbol in an arbitrary scene.

All core image results use immutable metadata and read-only NumPy views. A
recovery result retains preprocessing hashes and threshold metadata,
rectification metadata where applicable, the inferred extent/orientation/grid,
finder score components, candidate score and margin, sampling confidence, the
logical module hash, the reconstructed image hash, and optional stage-specific
decode results.

## Installation and CLI

Python 3.11 or later is required.

```shell
python -m pip install --editable .

# Optional independent decoder validation
python -m pip install --editable ".[decode]"

# Development, benchmark generation, and synthetic fixtures
python -m pip install --editable ".[dev,synthetic]"
```

The CLI accepts one approximately rectified grayscale DataMatrix symbol. It is
not an arbitrary-image detector.

```shell
datamatrix-reconstruct recover input.png --output reconstructed.png

datamatrix-reconstruct recover input.png --output reconstructed.png --decode --metadata-output recovery.json
```

Known-corner geometry is intentionally Python-API-only:

```python
from datamatrix_reconstruction import recover_with_known_corners

result = recover_with_known_corners(
    distorted_grayscale,
    caller_supplied_corners,
    desired_rectified_shape,
)
```

Ordinary invalid input and inference rejection produce a concise error and
nonzero exit code rather than a traceback.

## Independent decode validation

[ZXing-C++](https://github.com/zxing-cpp/zxing-cpp) is an optional external
standards decoder. No barcode-decoder implementation or third-party decoder
source is copied into this repository. A decode result distinguishes an exact
text result from a clean no-result outcome; benchmark success uses expected
payload exact match, not merely decoder detection.

The inferred grid contains symbol modules only. For reconstructed-stage decode
validation, the renderer adds one light module around all four sides. This is
decoder-only padding and is not included in the inferred grid or Module Error
Rate. The rule follows the
[GS1 DataMatrix guideline](https://ref.gs1.org/guidelines/datamatrix/), which
requires a quiet zone at least one module wide, and matches ZXing-C++'s standard
quiet-zone rendering behavior.

The benchmark records these exact pipeline stages:

- `input`: the corrupted input, before any recovery operation
- `preprocessed`: the binary preprocessing result (after caller-supplied-corner
  rectification in geometric cases)
- `reconstructed`: square symbol modules rendered with one decoder-only light
  padding module

## Frozen synthetic benchmark

The benchmark design was frozen before aggregate results were inspected. It has
35 cases, five in each of seven categories, using eight neutral payloads
(`BENCH-DM-001` through `BENCH-DM-008`) and fixed seeds 8101–8135. Payloads,
seeds, and configurations differ from the development/sample fixtures.

The frozen categories are clean control, mild/moderate/severe photometric
corruption, controlled occlusion, geometry (rotation, perspective, and their
combination), and combined photometric/geometric corruption. Geometric cases
use synthetic ground-truth corners because those points are known by
construction. The Phase 7 inference and sampling thresholds were used unchanged
after the benchmark was frozen.

Regenerate the compact logical artifacts offline with:

```shell
python scripts/run_benchmark.py
```

The script makes no network calls, writes no timing or machine information, and
does not retain bulk generated images. It produces:

- `benchmark/benchmark_config.json`
- `benchmark/benchmark_results.json`
- `benchmark/benchmark_summary.json`

Development fixtures were used for engineering and debugging. The frozen
benchmark fixtures were reserved for final evaluation; no category was removed
and no failing case was replaced after results were observed.

## Benchmark results

These are synthetic evaluation results, not industrial or production metrics.
No proprietary data was used. Geometry and combined rows use caller-provided
known corners.

| Category | Cases | Accepted | Grid exact | Orientation exact | Mean MER | Median MER | Input decode | Preprocessed decode | Reconstructed decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean control | 5 | 5/5 | 5/5 | 5/5 | 0.00% | 0.00% | 5/5 | 5/5 | 5/5 |
| Photometric mild | 5 | 5/5 | 5/5 | 5/5 | 0.00% | 0.00% | 5/5 | 5/5 | 5/5 |
| Photometric moderate | 5 | 5/5 | 5/5 | 5/5 | 0.00% | 0.00% | 5/5 | 5/5 | 5/5 |
| Photometric severe | 5 | 5/5 | 5/5 | 5/5 | 0.00% | 0.00% | 1/5 | 4/5 | 5/5 |
| Occlusion | 5 | 4/5 | 4/5 | 4/5 | 2.44% | 1.76% | 4/5 | 3/5 | 3/5 |
| Geometry | 5 | 5/5 | 5/5 | 5/5 | 0.00% | 0.00% | 5/5 | 5/5 | 5/5 |
| Combined | 5 | 5/5 | 5/5 | 5/5 | 0.00% | 0.00% | 3/5 | 5/5 | 5/5 |
| **Overall** | **35** | **34/35** | **34/35** | **34/35** | **0.29%** | **0.00%** | **28/35** | **32/35** | **33/35** |

Grid-shape exact match was 34/35 over all cases and 34/34 over accepted cases.
Orientation exact match was 34/35; all cases have meaningful canonical
orientation ground truth after any supplied-corner rectification. Module Error
Rate is calculated over actual symbol cells only and only for the 34 accepted,
shape-exact predictions: mean 0.287%, median 0%, maximum 5.078%.

There were no wrongly accepted grid-shape or orientation predictions. Terminal
statuses were 30 `SUCCESS`, four `MODULE_ERRORS`, and one
`GRID_INFERENCE_REJECTED`. All four module-error cases were occlusions. The
rejected occlusion damaged finder evidence enough that the best-candidate margin
was below the existing acceptance threshold; the pipeline preserved the
rejection instead of guessing.

Reconstruction improved overall exact decoder validation from 28/35 at input to
33/35, a gain of five cases, and from 32/35 after preprocessing to 33/35. The
gain was concentrated in severe photometric and combined corruption. It was not
uniform: one occlusion decoded at input but failed after preprocessing and
reconstruction. The benchmark therefore supports an overall decoder benefit,
not a claim that reconstruction always helps. Thirty of 34 accepted grids had
zero module errors; the benchmark does not define a separate pre-reconstruction
module-classification baseline, so it does not claim a module-level improvement
delta.

## Reproducible visual

The overview image is generated entirely from the fixed public payload
`PIPELINE-VISUAL-001`, a fixed photometric seed, a controlled rotation, supplied
synthetic corners, and the public recovery API:

```shell
python scripts/generate_pipeline_visual.py
```

No historical, stock, proprietary, Drive, or Notion imagery is used.

## Development and CI

```shell
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

CI installs the project and development/synthetic extras, checks Ruff lint and
formatting, and runs the test suite on the declared Python 3.11 floor. The full
35-case benchmark is intentionally not repeated in CI; a deterministic
integration smoke test covers its orchestration and artifact stability.

## Limitations

- Evaluation data is synthetic and does not model the full distribution of
  real imaging failures.
- Arbitrary-scene localization and automatic geometric corner detection are not
  implemented.
- Geometrically distorted inputs require four known region corners supplied by
  the caller.
- Finder inference assumes one roughly rectified symbol surrounded by light
  background/quiet-zone pixels.
- Severe information-destroying occlusion can introduce module errors or make a
  symbol unrecoverable.
- Decoding uses optional external ZXing-C++, not an original decoder.
- The reported measurements are not industrial, deployment, or production
  performance claims.

## Historical motivation and exclusions

This self-contained implementation is informed by earlier professional
computer-vision experimentation with degraded DataMatrix imagery. Proprietary
datasets, imagery, models, coordinates, deployment assets, and internal
implementation details are intentionally excluded.

The sanitized implementation represents blur/image enhancement,
rotation/known-corner reintegration, module squaring/reconstruction, and
external barcode validation. Earlier contour and Laplacian experiments,
nearest-neighbour filling, object detection, annotation automation, API work,
and deployment work are intentionally excluded because this benchmark did not
demonstrate a need for them in the public classical-CV reconstruction core.

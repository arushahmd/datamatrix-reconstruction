# datamatrix-reconstruction

`datamatrix-reconstruction` is a reproducible classical computer-vision
pipeline for reconstructing degraded DataMatrix symbols under controlled
synthetic conditions.

It combines preprocessing, known-corner geometric rectification, automatic
orientation and module-grid inference from DataMatrix finder structure, module
sampling, square-cell reconstruction, and optional ZXing-C++ decoding.

## What it does

Given one approximately rectified grayscale DataMatrix symbol with surrounding
light background, the pipeline automatically:

- enhances and binarizes the image;
- estimates the symbol extent and quarter-turn orientation;
- infers the module-grid shape from finder-pattern and sampling evidence;
- rejects weak or ambiguous candidates instead of guessing; and
- samples and renders a clean square-module reconstruction.

For perspective-distorted inputs, a separate API first rectifies a region from
four corners supplied by the caller. The project does not locate symbols or
corners in arbitrary scenes.

## Historical project examples

Selected visuals from the earlier professional DataMatrix R&D work that
motivated this public reimplementation show the original microscopic imaging
context, reconstruction stages, and detector output.

These owner-authorized images are included for portfolio context only. They are
not inputs to the synthetic benchmark, and the benchmark metrics below are not
measured on these historical examples.

<p align="center">
  <a href="docs/historical/reconstruction-stages.png">
    <img src="docs/historical/reconstruction-stages.png"
         alt="Historical DataMatrix reconstruction stages"
         width="31%" />
  </a>
  <a href="docs/historical/microscopic-datamatrix.png">
    <img src="docs/historical/microscopic-datamatrix.png"
         alt="Historical microscopic DataMatrix source image with 50 micrometre scale bar"
         width="31%" />
  </a>
  <a href="docs/historical/detector-output.png">
    <img src="docs/historical/detector-output.png"
         alt="Historical DataMatrix detector output with DM and NoDM predictions"
         width="31%" />
  </a>
</p>

<p align="center">
  <sub>Left to right: reconstruction stages; microscopic source; detector output.</sub>
</p>

## Results

The committed benchmark contains **35 deterministic synthetic cases across
seven categories**.

- Inference accepted: **34/35 (97.14%)**
- Grid-shape exact among accepted cases: **34/34 (100%)**
- Incorrect accepted shapes or orientations: **0**
- Module Error Rate (34 shape-exact cases): **0.287% mean, 0% median**
- Exact input decode success: **28/35 (80.00%)**
- Exact preprocessed decode success: **32/35 (91.43%)**
- Exact reconstructed decode success: **33/35 (94.29%)**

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

Module Error Rate excludes the rejected case and is evaluated over actual symbol
cells, not decoder-only padding. The maximum MER was 5.078%.

Occlusion is the principal v1 failure mode because it physically removes
encoded information. It produced one inference rejection, four accepted cases
with module errors, and one case where preprocessing/reconstruction hurt decoder
behavior. These outcomes remain in the committed results.

On this committed synthetic benchmark, exact ZXing-C++ payload recovery
increased from 28/35 on benchmark inputs to 33/35 after reconstruction. The
geometric cases use known corners, arbitrary-scene localization is not
implemented, and these figures are not real-world or industrial performance
claims.

## Pipeline

```text
grayscale input
      ↓
known-corner rectification (geometric inputs only)
      ↓
photometric preprocessing
      ↓
automatic extent + orientation + grid-shape inference
      ↓
finder-pattern validation and ambiguity rejection
      ↓
central-cell module sampling
      ↓
square-module reconstruction
      ↓
optional independent ZXing-C++ validation
```

| Automatic | Provided for geometric cases | Not implemented |
|---|---|---|
| Photometric preprocessing | Four region corners for homography | Arbitrary-scene localization |
| Symbol-extent inference | Desired rectified output shape | Automatic corner detection |
| Orientation and grid-shape inference |  | Learned object detection |
| Finder validation, sampling, reconstruction |  |  |

### Reproducible synthetic pipeline

![Synthetic DataMatrix recovery pipeline](docs/pipeline-overview.png)

This pipeline overview is generated entirely from public synthetic inputs and
remains separate from the historical project visuals.

Recovery results retain preprocessing and rectification metadata, image hashes,
the inferred extent/orientation/grid, finder-score components, candidate score
and margin, sampling confidence, the logical module hash, and optional
stage-specific decode outcomes. Array views exposed by core result objects are
read-only.

## Quick start

Python 3.11 or later is required.

```shell
# Core pipeline and CLI
python -m pip install --editable .

# Optional independent ZXing-C++ validation
python -m pip install --editable ".[decode]"

# Development tools and synthetic benchmark dependencies
python -m pip install --editable ".[dev,synthetic]"
```

The CLI expects one approximately rectified symbol; it is not a detector for
arbitrary photographs.

```shell
datamatrix-reconstruct recover input.png --output reconstructed.png

datamatrix-reconstruct recover input.png \
  --output reconstructed.png \
  --decode \
  --metadata-output recovery.json
```

Invalid input and inference rejection produce a concise error and nonzero exit
code rather than a traceback. Known-corner geometry is Python-API-only.

## Python API

```python
import cv2

from datamatrix_reconstruction import recover_rectified

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
if image is None:
    raise FileNotFoundError("input.png")

result = recover_rectified(image)
if not cv2.imwrite("reconstructed.png", result.reconstructed_image):
    raise OSError("could not write reconstructed.png")

print(result.inference.grid_shape)
```

## Benchmark

The benchmark uses synthetic DataMatrix symbols, frozen configurations and
seeds, and no network access. Expected grid, orientation, and reference modules
are not supplied to runtime inference. Development fixtures and benchmark
fixtures use different payloads, seeds, and configurations.

```shell
python scripts/run_benchmark.py
```

Compact machine-readable artifacts are committed:

- [Frozen configuration](benchmark/benchmark_config.json)
- [Per-case results](benchmark/benchmark_results.json)
- [Aggregate summary](benchmark/benchmark_summary.json)

The full benchmark is not repeated in CI. A deterministic integration smoke
test covers orchestration and output stability.

Regenerate the reproducible synthetic pipeline visual with:

```shell
python scripts/generate_pipeline_visual.py
```

## Project structure

```text
src/datamatrix_reconstruction/
  synthetic.py       standards-backed fixture generation
  degradation.py     deterministic corruption
  preprocessing.py   enhancement and binarization
  geometry.py        explicit transforms and known-corner rectification
  grid.py            module sampling, rendering, and MER
  inference.py       finder-based orientation and grid inference
  pipeline.py        integrated public recovery paths
  decoding.py        optional ZXing-C++ adapter
  evaluation.py      explicit benchmark metrics
  cli.py             datamatrix-reconstruct entry point
tests/                unit, integration, integrity, and anti-hint tests
benchmark/            frozen configuration and compact results
data/sample/          small public synthetic development fixtures
docs/                 reproducible pipeline visual and historical examples
scripts/              benchmark and visual regeneration
```

## Design choices

- **Benchmark isolation:** benchmark inputs, transformations, reference grids,
  and evaluation results are synthetic and reproducible. Selected historical
  visuals are presentation-only and never enter the benchmark.
- **Deterministic corruption:** fixed configurations and local seeded random
  generators make transformations repeatable.
- **Strict image contracts:** public operations validate two-dimensional
  `uint8` grayscale or canonical binary inputs and do not mutate caller data.
- **Separated geometry:** known-corner rectification is explicit and never
  presented as automatic localization.
- **Structural inference:** finder-pattern agreement, pitch consistency, and
  sampling confidence rank grid/orientation candidates.
- **Central-cell sampling:** sampling avoids uncertain cell boundaries before
  square, un-antialiased rendering.
- **Explicit rejection:** insufficient or ambiguous evidence raises a recovery
  error instead of returning a guessed grid.
- **Independent validation:** [ZXing-C++](https://github.com/zxing-cpp/zxing-cpp)
  is an external standards decoder, not original decoder work.
- **Evaluation separation:** the frozen benchmark is distinct from development
  fixtures and reports every configured case.

Reconstructed decoder validation adds one light module around the symbol. This
padding is excluded from the inferred grid and MER, following the
[GS1 DataMatrix quiet-zone guidance](https://ref.gs1.org/guidelines/datamatrix/).

## Limitations

- All benchmark data is synthetic.
- Arbitrary-scene localization and automatic corner detection are not
  implemented.
- Geometrically distorted inputs require four region corners supplied by the
  caller.
- Inference expects one approximately rectified symbol with surrounding light
  background/quiet-zone pixels.
- Destructive occlusion can remove encoded information and remain unrecoverable.
- ZXing-C++ is an external validation dependency, not an original decoder.
- Benchmark measurements are not real-world, industrial, deployment, or
  production metrics.

## Provenance

This self-contained implementation is informed by earlier professional
computer-vision experimentation with degraded DataMatrix imagery. Selected
historical project visuals are included for portfolio context only and are not
used by the implementation or synthetic benchmark. Historical datasets,
annotations, coordinates, models, deployment assets, internal source code, and
private implementation details remain excluded.

## Development

```shell
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

[GitHub Actions](.github/workflows/ci.yml) installs the development and synthetic
extras on Python 3.11, runs Ruff lint and formatting checks, and runs the test
suite. It requires no secrets, datasets, external APIs, or private assets.

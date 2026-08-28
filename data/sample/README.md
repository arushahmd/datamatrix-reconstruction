# Synthetic sample fixtures

All data in this directory is synthetic:

- `clean/` contains standards-compliant synthetic source symbols generated from fictional, neutral payloads.
- `degraded/` contains deterministic transformations of those synthetic sources. Each JSON file records the source hash, operation parameters, seed, and degraded pixel hash.
- `preprocessed/` contains deterministic enhanced-grayscale and binary outputs derived solely from the controlled synthetic degraded fixtures. Each JSON file records the source hash, preprocessing configuration, threshold metadata, and output pixel hashes.
- `geometric/` contains deterministic rotation, perspective, and combined-transform examples derived from the clean synthetic fixtures. Each example stores distorted and known-corner-rectified images plus its exact ground-truth transform metadata.
- `reconstructed/` contains direct square-cell renderings sampled from synthetic inputs using known full-raster grid dimensions. Each JSON file records public source provenance, sampling parameters, logical and pixel hashes, Module Error Rate, and mean sampling confidence.

No proprietary training data, historical or industrial imagery, internal coordinates, or other historical assets are used. Geometric outputs use supplied synthetic ground-truth transforms to validate geometry code; they do not demonstrate automatic detection. Reconstructed outputs validate module sampling under controlled synthetic conditions with known grid dimensions; they do not demonstrate automatic grid discovery or industrial performance. The samples are not a decoding benchmark.

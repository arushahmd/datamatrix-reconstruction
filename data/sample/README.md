# Synthetic sample fixtures

All data in this directory is synthetic:

- `clean/` contains standards-compliant synthetic source symbols generated from fictional, neutral payloads.
- `degraded/` contains deterministic transformations of those synthetic sources. Each JSON file records the source hash, operation parameters, seed, and degraded pixel hash.
- `preprocessed/` contains deterministic enhanced-grayscale and binary outputs derived solely from the controlled synthetic degraded fixtures. Each JSON file records the source hash, preprocessing configuration, threshold metadata, and output pixel hashes.

No proprietary training data, historical or industrial imagery, internal coordinates, or other historical assets are used. The degraded and preprocessed examples exist for software testing and evaluation development; they are not evidence of successful reconstruction or decoding.

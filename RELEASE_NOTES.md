# DRB Release Notes (Formerly PKBoost)

## Unreleased

- Updated project documentation to use DRB (Drift-Resilient Booster) while retaining the PKBoost package and API names, so existing users can identify and continue using the project.
- Made quantile bin lookup consistent for new fits and retained the legacy lookup when loading older models, so new training uses one bin convention without changing saved-model predictions.
- Added bounds checks for bin configurations and rejected zero-size transform batches, so invalid inputs fail clearly.
- Reused the score ordering for validation ROC-AUC and PR-AUC, reducing repeated work while preserving tied-score handling.
- Simplified training and benchmark output so results are easier to read.

## Rust core

- Stored binned features as `u8` values and histogram statistics in contiguous records to reduce memory use and improve data access.
- Parallelized tree-node processing and computed gradients and Hessians into reusable buffers to reduce training overhead.
- Added seeded row and feature sampling so fits can be reproduced with the same seed.
- Organized Rust source files by responsibility to make the core easier to maintain.

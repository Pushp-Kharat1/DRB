# Historical Poisson loss for native regression (deferred)

Poisson is outside the restricted Python diagnostic. This historical native Rust design is not an active release contract.

DRB's native Rust regression loss enumeration includes MSE, Huber and Poisson. Poisson is intended for finite non-negative response values (e.g. counts). Negative targets are rejected. A count interpretation requires appropriate data and exposure assumptions; this interface does not by itself validate distributional suitability.

## Objective

For a log-rate margin f, the Poisson negative log-likelihood up to a target-dependent constant is

```text
L(y, f) = exp(f) - y*f
gradient = exp(f) - y
Hessian = exp(f)
response rate = exp(f)
```

The implementation has numeric boundary guards; do not remove safeguards or treat an unclamped exponential at extreme margins as a guaranteed computational equivalence.

## Example (Rust native API)

```rust
use pkboost::{PKBoostRegressor, RegressionLossType};

// x_train and x_test are dense ndarray matrices; y_train is an aligned
// one-dimensional ndarray of finite non-negative observations.
let mut model = PKBoostRegressor::auto(x_train.view(), y_train.view())
    .with_loss(RegressionLossType::Poisson);
model.fit(x_train.view(), y_train.view(), None, false)?;
let rates = model.predict(x_test.view())?;
```

For validation, pass `Some((x_val.view(), y_val.view()))` and keep evaluation rows separate from checkpoint selection. Prediction returns response-scale estimates; report RMSE/MAE or a domain-appropriate metric on held-out data, and use matched conditions for loss comparisons.

The restricted Python regressor requires explicit MSE; neither automatic configuration nor Poisson is exposed. Do not claim a particular loss setting through an unsupported Python argument. Earlier illustrative performance figures are not qualified results for the integrated candidate. No new predictive improvement, speedup or distributional effectiveness is established by the ordinary mathematical engineering tests alone.

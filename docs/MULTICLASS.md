# Multiclass classification: historical design, deferred

Multiclass is **not available** in the restricted `drb-rs` diagnostic or its sklearn adapter. The historical native Rust one-vs-rest implementation remains in legacy source; no multiclass Python alias or import bridge is shipped. No production support, comparative performance or lifecycle qualification is claimed.

The original guide and executable examples for the old namespace are preserved verbatim at [public main 099bc08](https://github.com/PushpKharat/DRB/blob/099bc084fdd15b2ed74a5b71c66b4fb532c62570/docs/MULTICLASS.md). They refer to the historical package and should not be run against the new diagnostic. The method normalizes positive-class one-vs-rest probabilities; it is not a softmax of logits.

Use the [current Python guide](PYTHON_BINDINGS.md) for supported binary and explicit MSE interfaces. Retention of historical source and attribution does not authorize deferred features.

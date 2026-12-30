//! # DRB: Drift-Resilient Booster (formerly PKBoost)
//!
//! [![Crates.io](https://img.shields.io/crates/v/pkboost.svg)](https://crates.io/crates/pkboost)
//! [![Documentation](https://docs.rs/pkboost/badge.svg)](https://docs.rs/pkboost)
//! [![License: GPL-3.0](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
//!
//! DRB is a Rust gradient boosting library with tools for class imbalance and
//! experimental adaptation to changing data distributions. The crate and API
//! retain their `pkboost` names for compatibility during the rebrand.
//!
//! ## Key Features
//!
//! - **Class Imbalance Handling**: Weighting and entropy-guided splitting options
//! - **Drift Adaptation**: Experimental monitoring and retraining components
//! - **Shannon Entropy Guidance**: Information-based guidance for split selection
//! - **Auto-Tuning**: Data-dependent parameter selection
//! - **Multi-Task Support**: Binary classification, multi-class, and regression
//! - **Built-in Metrics**: PR-AUC, ROC-AUC, F1, RMSE, R², and more
//!
//! ## Quick Start
//!
//! ### Binary Classification (Recommended for Imbalanced Data)
//!
//! ```rust,no_run
//! use pkboost::{OptimizedPKBoostShannon, calculate_pr_auc, calculate_roc_auc};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     // Your data: Vec<Vec<f64>> for features, Vec<f64> for labels (0.0 or 1.0)
//!     let x_train: Vec<Vec<f64>> = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
//!     let y_train: Vec<f64> = vec![0.0, 1.0];
//!     let x_test: Vec<Vec<f64>> = vec![vec![1.5, 2.5]];
//!     let y_test: Vec<f64> = vec![0.0];
//!
//!     // Create model with auto-tuning (recommended)
//!     let mut model = OptimizedPKBoostShannon::auto(&x_train, &y_train);
//!
//!     // Train with optional validation set for early stopping
//!     model.fit(&x_train, &y_train, None, true)?;
//!
//!     // Predict probabilities
//!     let predictions = model.predict_proba(&x_test)?;
//!
//!     // Evaluate
//!     let pr_auc = calculate_pr_auc(&y_test, &predictions);
//!     let roc_auc = calculate_roc_auc(&y_test, &predictions);
//!     println!("PR-AUC: {:.4}, ROC-AUC: {:.4}", pr_auc, roc_auc);
//!
//!     Ok(())
//! }
//! ```
//!
//! ### Multi-Class Classification
//!
//! ```rust,no_run
//! use pkboost::MultiClassPKBoost;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let x_train: Vec<Vec<f64>> = vec![/* your data */];
//!     let y_train: Vec<f64> = vec![0.0, 1.0, 2.0]; // Class labels: 0, 1, 2, ...
//!     let x_test: Vec<Vec<f64>> = vec![/* test data */];
//!
//!     // Specify number of classes
//!     let mut model = MultiClassPKBoost::new(3);
//!    
//!     // Train
//!     model.fit(&x_train, &y_train, None, true)?;
//!
//!     // Get class probabilities [n_samples, n_classes]
//!     let probs = model.predict_proba(&x_test)?;
//!    
//!     // Or get predicted class indices
//!     let predictions = model.predict(&x_test)?;
//!
//!     Ok(())
//! }
//! ```
//!
//! ### Regression
//!
//! ```rust,no_run
//! use pkboost::{PKBoostRegressor, calculate_rmse, calculate_r2};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let x_train: Vec<Vec<f64>> = vec![/* your data */];
//!     let y_train: Vec<f64> = vec![/* continuous targets */];
//!     let x_test: Vec<Vec<f64>> = vec![/* test data */];
//!     let y_test: Vec<f64> = vec![/* test targets */];
//!
//!     // Create regressor with auto configuration
//!     let mut model = PKBoostRegressor::auto(&x_train, &y_train);
//!    
//!     // Train
//!     model.fit(&x_train, &y_train, None, true)?;
//!
//!     // Predict
//!     let predictions = model.predict(&x_test)?;
//!
//!     // Evaluate
//!     let rmse = calculate_rmse(&y_test, &predictions);
//!     let r2 = calculate_r2(&y_test, &predictions);
//!     println!("RMSE: {:.4}, R²: {:.4}", rmse, r2);
//!
//!     Ok(())
//! }
//! ```
//!
//! ### Adaptive Model with Drift Detection
//!
//! For streaming data or scenarios where data distribution changes over time:
//!
//! ```rust,no_run
//! use pkboost::AdversarialLivingBooster;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let x_train: Vec<Vec<f64>> = vec![/* initial training data */];
//!     let y_train: Vec<f64> = vec![/* initial labels */];
//!
//!     // Create adaptive model
//!     let mut model = AdversarialLivingBooster::new(&x_train, &y_train);
//!    
//!     // Initial training
//!     model.fit_initial(&x_train, &y_train, None, true)?;
//!
//!     // As new data arrives, monitor it (incumbent retained; autonomous adaptation unqualified)
//!     let x_new: Vec<Vec<f64>> = vec![/* new batch */];
//!     let y_new: Vec<f64> = vec![/* new labels */];
//!     model.observe_batch(&x_new, &y_new, true)?;
//!
//!     // Check model state
//!     println!("Vulnerability score: {:.4}", model.get_vulnerability_score());
//!     println!("Metamorphosis count: {}", model.get_metamorphosis_count());
//!
//!     Ok(())
//! }
//! ```
//!
//! ## Builder Pattern (Advanced Configuration)
//!
//! For fine-grained control over hyperparameters:
//!
//! ```rust,no_run
//! use pkboost::OptimizedPKBoostShannon;
//!
//! let model = OptimizedPKBoostShannon::builder()
//!     .n_estimators(200)
//!     .learning_rate(0.05)
//!     .max_depth(6)
//!     .min_samples_split(10)
//!     .reg_lambda(1.0)
//!     .gamma(0.1)
//!     .subsample(0.8)
//!     .colsample_bytree(0.8)
//!     .early_stopping_rounds(20)
//!     .histogram_bins(32)
//!     .mi_weight(0.1)           // Mutual information weight for imbalance
//!     .scale_pos_weight(5.0)    // Weight for positive class
//!     .build();
//! ```
//!
//! ## Core Types
//!
//! | Type | Description |
//! |------|-------------|
//! | [`OptimizedPKBoostShannon`] | Binary classification with Shannon entropy guidance |
//! | [`MultiClassPKBoost`] | Multi-class classification via One-vs-Rest |
//! | [`PKBoostRegressor`] | Regression with MSE, Huber, or Poisson loss |
//! | [`AdversarialLivingBooster`] | Adaptive model with drift detection |
//!
//! ## Metrics
//!
//! | Function | Description |
//! |----------|-------------|
//! | [`calculate_pr_auc`] | Precision-Recall AUC (best for imbalanced data) |
//! | [`calculate_roc_auc`] | Receiver Operating Characteristic AUC |
//! | [`calculate_rmse`] | Root Mean Squared Error |
//! | [`calculate_mae`] | Mean Absolute Error |
//! | [`calculate_r2`] | R² coefficient of determination |
//!
//! ## Model Serialization
//!
//! PKBoost models implement `serde::Serialize` and `serde::Deserialize`:
//!
//! ```rust,no_run
//! use pkboost::OptimizedPKBoostShannon;
//!
//! // Save model
//! let model = OptimizedPKBoostShannon::auto(&x_train, &y_train);
//! let json = serde_json::to_string(&model)?;
//! std::fs::write("model.json", json)?;
//!
//! // Load model
//! let json = std::fs::read_to_string("model.json")?;
//! let model: OptimizedPKBoostShannon = serde_json::from_str(&json)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## When to Use PKBoost
//!
//! ** Good fit:**
//! - Extreme class imbalance (<5% minority class)
//! - Fraud detection, anomaly detection, rare event prediction
//! - Data that evolves over time (concept drift)
//! - When you want good results without hyperparameter tuning
//!
//! ** Consider alternatives for:**
//! - Perfectly balanced datasets (XGBoost may be faster)
//! - Very small datasets (<1,000 samples)
//!
//! ## Author
//!
//! **Pushp Kharat** - [GitHub](https://github.com/Pushp-Kharat1/pkboost)
//!
//! ## License
//!
//! This project is dual licensed under the GPL-3.0 License and Apache 2.0, Authors may choose either.

#[cfg(not(feature = "restricted"))]
#[path = "runtime/adaptive_parallel.rs"]
pub mod adaptive_parallel;
#[cfg(feature = "restricted")]
#[path = "runtime/adaptive_parallel.rs"]
mod adaptive_parallel;
#[cfg(not(feature = "restricted"))]
#[path = "runtime/prospective_gate.rs"]
pub mod prospective_gate;
#[cfg(feature = "restricted")]
#[path = "runtime/prospective_gate.rs"]
mod prospective_gate;
#[cfg(not(feature = "restricted"))]
#[path = "models/adversarial.rs"]
pub mod adversarial;
#[cfg(feature = "restricted")]
#[path = "models/adversarial.rs"]
mod adversarial;
#[cfg(not(feature = "restricted"))]
#[path = "training/auto_params.rs"]
pub mod auto_params;
#[cfg(feature = "restricted")]
#[path = "training/auto_params.rs"]
mod auto_params;
#[cfg(not(feature = "restricted"))]
#[path = "training/auto_tuner.rs"]
pub mod auto_tuner;
#[cfg(feature = "restricted")]
#[path = "training/auto_tuner.rs"]
mod auto_tuner;
#[cfg(not(feature = "restricted"))]
#[path = "core/constants.rs"]
pub mod constants;
#[cfg(feature = "restricted")]
#[path = "core/constants.rs"]
mod constants;
#[cfg(not(feature = "restricted"))]
#[path = "kernels/entropy_table.rs"]
pub mod entropy_table;
#[cfg(feature = "restricted")]
#[path = "kernels/entropy_table.rs"]
mod entropy_table;
#[path = "kernels/histogram_avx.rs"]
mod histogram_avx;
#[path = "kernels/histogram_scalar.rs"]
mod histogram_scalar;
// #[path = "runtime/fork_parallel.rs"]
// pub mod fork_parallel;
#[cfg(not(feature = "restricted"))]
#[path = "data/histogram_builder.rs"]
pub mod histogram_builder;
#[cfg(feature = "restricted")]
#[path = "data/histogram_builder.rs"]
mod histogram_builder;
#[cfg(not(feature = "restricted"))]
#[path = "core/huber_loss.rs"]
pub mod huber_loss;
#[cfg(feature = "restricted")]
#[path = "core/huber_loss.rs"]
mod huber_loss;
#[cfg(not(feature = "restricted"))]
#[path = "models/living_booster.rs"]
pub mod living_booster;
#[cfg(feature = "restricted")]
#[path = "models/living_booster.rs"]
mod living_booster;
#[cfg(not(feature = "restricted"))]
#[path = "models/living_regressor.rs"]
pub mod living_regressor;
#[cfg(feature = "restricted")]
#[path = "models/living_regressor.rs"]
mod living_regressor;
#[cfg(not(feature = "restricted"))]
#[path = "core/loss.rs"]
pub mod loss;
#[cfg(feature = "restricted")]
#[path = "core/loss.rs"]
mod loss;
#[cfg(not(feature = "restricted"))]
#[path = "runtime/metabolism.rs"]
pub mod metabolism;
#[cfg(feature = "restricted")]
#[path = "runtime/metabolism.rs"]
mod metabolism;
#[cfg(not(feature = "restricted"))]
#[path = "metrics/metrics.rs"]
pub mod metrics;
#[cfg(feature = "restricted")]
#[path = "metrics/metrics.rs"]
mod metrics;
#[cfg(not(feature = "restricted"))]
#[path = "models/model.rs"]
pub mod model;
#[cfg(feature = "restricted")]
#[path = "models/model.rs"]
mod model;
#[cfg(not(feature = "restricted"))]
#[path = "models/multiclass.rs"]
pub mod multiclass;
#[cfg(feature = "restricted")]
#[path = "models/multiclass.rs"]
mod multiclass;
#[cfg(not(feature = "restricted"))]
#[path = "data/optimized_data.rs"]
pub mod optimized_data;
#[cfg(feature = "restricted")]
#[path = "data/optimized_data.rs"]
mod optimized_data;
#[cfg(not(feature = "restricted"))]
#[path = "models/partitioned_classifier.rs"]
pub mod partitioned_classifier;
#[cfg(feature = "restricted")]
#[path = "models/partitioned_classifier.rs"]
mod partitioned_classifier;
#[cfg(not(feature = "restricted"))]
#[path = "core/precision.rs"]
pub mod precision;
#[cfg(feature = "restricted")]
#[path = "core/precision.rs"]
mod precision;
#[cfg(not(feature = "restricted"))]
#[path = "runtime/profiler.rs"]
pub mod profiler;
#[cfg(feature = "restricted")]
#[path = "runtime/profiler.rs"]
mod profiler;
#[cfg(not(feature = "restricted"))]
#[path = "bindings/python_bindings.rs"]
pub mod python_bindings;
#[cfg(not(feature = "restricted"))]
#[path = "models/regression.rs"]
pub mod regression;
#[cfg(feature = "restricted")]
#[path = "models/regression.rs"]
mod regression;
#[cfg(not(feature = "restricted"))]
#[path = "models/tree.rs"]
pub mod tree;
#[cfg(feature = "restricted")]
#[path = "models/tree.rs"]
mod tree;
#[cfg(not(feature = "restricted"))]
#[path = "models/tree_regression.rs"]
pub mod tree_regression;
#[cfg(feature = "restricted")]
#[path = "models/tree_regression.rs"]
mod tree_regression;

// Re-exports for convenient access
#[cfg(not(feature = "restricted"))]
pub use adversarial::AdversarialEnsemble;
#[cfg(feature = "restricted")]
pub(crate) use adversarial::AdversarialEnsemble;
#[cfg(not(feature = "restricted"))]
pub use auto_params::{auto_params, AutoHyperParams, DataStats};
#[cfg(feature = "restricted")]
pub(crate) use auto_params::{auto_params, AutoHyperParams, DataStats};
#[cfg(not(feature = "restricted"))]
pub use constants::*;
#[cfg(feature = "restricted")]
pub(crate) use constants::*;
#[cfg(not(feature = "restricted"))]
pub use histogram_builder::{BinConvention, OptimizedHistogramBuilder};
#[cfg(feature = "restricted")]
pub(crate) use histogram_builder::{BinConvention, OptimizedHistogramBuilder};
#[cfg(not(feature = "restricted"))]
pub use huber_loss::HuberLoss;
#[cfg(feature = "restricted")]
pub(crate) use huber_loss::HuberLoss;
#[cfg(not(feature = "restricted"))]
pub use living_booster::AdversarialLivingBooster;
#[cfg(feature = "restricted")]
pub(crate) use living_booster::AdversarialLivingBooster;
#[cfg(not(feature = "restricted"))]
pub use living_regressor::{AdaptiveRegressor, SystemState};
#[cfg(feature = "restricted")]
pub(crate) use living_regressor::{AdaptiveRegressor, SystemState};
#[cfg(not(feature = "restricted"))]
pub use loss::{LossType, MSELoss, OptimizedShannonLoss, PoissonLoss};
#[cfg(feature = "restricted")]
pub(crate) use loss::{LossType, MSELoss, OptimizedShannonLoss, PoissonLoss};
#[cfg(not(feature = "restricted"))]
pub use metabolism::FeatureMetabolism;
#[cfg(feature = "restricted")]
pub(crate) use metabolism::FeatureMetabolism;
#[cfg(not(feature = "restricted"))]
pub use metrics::{calculate_pr_auc, calculate_roc_auc, calculate_shannon_entropy};
#[cfg(feature = "restricted")]
pub(crate) use metrics::{calculate_pr_auc, calculate_roc_auc, calculate_shannon_entropy};
#[cfg(not(feature = "restricted"))]
pub use model::{OptimizedPKBoostShannon, PKBoostBuilder};
#[cfg(feature = "restricted")]
pub(crate) use model::{OptimizedPKBoostShannon, PKBoostBuilder};
#[cfg(not(feature = "restricted"))]
pub use multiclass::MultiClassPKBoost;
#[cfg(feature = "restricted")]
pub(crate) use multiclass::MultiClassPKBoost;
#[cfg(not(feature = "restricted"))]
pub use optimized_data::CachedHistogram;
#[cfg(feature = "restricted")]
pub(crate) use optimized_data::CachedHistogram;
#[cfg(not(feature = "restricted"))]
pub use optimized_data::TransposedData;
#[cfg(feature = "restricted")]
pub(crate) use optimized_data::TransposedData;
#[cfg(not(feature = "restricted"))]
pub use partitioned_classifier::{
    PartitionConfig, PartitionMethod, PartitionedClassifier, PartitionedClassifierBuilder, TaskType,
};
#[cfg(feature = "restricted")]
pub(crate) use partitioned_classifier::{
    PartitionConfig, PartitionMethod, PartitionedClassifier, PartitionedClassifierBuilder, TaskType,
};
#[cfg(not(feature = "restricted"))]
pub use precision::{AdaptiveCompute, PrecisionLevel, ProgressiveBuffer, ProgressivePrecision};
#[cfg(feature = "restricted")]
pub(crate) use precision::{AdaptiveCompute, PrecisionLevel, ProgressiveBuffer, ProgressivePrecision};
#[cfg(not(feature = "restricted"))]
pub use profiler::{enable_profiling, print_profiling_report, reset_profiler};
#[cfg(feature = "restricted")]
pub(crate) use profiler::{enable_profiling, print_profiling_report, reset_profiler};
#[cfg(not(feature = "restricted"))]
pub use regression::{
    calculate_mad, calculate_mae, calculate_r2, calculate_rmse, detect_outliers,
    MSELoss as RegressionMSELoss, PKBoostRegressor, RegressionLossType,
};
#[cfg(feature = "restricted")]
pub(crate) use regression::{
    calculate_mad, calculate_mae, calculate_r2, calculate_rmse, detect_outliers,
    MSELoss as RegressionMSELoss, PKBoostRegressor, RegressionLossType,
};
#[cfg(not(feature = "restricted"))]
pub use tree::{HistSplitResult, OptimizedTreeShannon, TreeParams};
#[cfg(feature = "restricted")]
pub(crate) use tree::{HistSplitResult, OptimizedTreeShannon, TreeParams};

#[cfg(test)]
mod phase81_fresh_math;

#[cfg(all(feature = "restricted", any(feature = "codex-node-order-instrumentation", feature = "codex-legacy-bin-convention")))]
compile_error!("restricted builds require the standard kernels and bin convention");

#[cfg(feature = "restricted")]
mod restricted;
#[cfg(feature = "restricted")]
pub use restricted::{Config, Binary, Mse};

#[cfg(feature = "restricted")]
#[path = "bindings/restricted.rs"]
mod restricted_python;

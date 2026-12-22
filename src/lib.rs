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
//! use ndarray::array;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     // Features are an ndarray 2-D view; labels are 0.0 or 1.0.
//!     let x_train = array![[1.0, 2.0], [3.0, 4.0]];
//!     let y_train = array![0.0, 1.0];
//!     let x_test = array![[1.5, 2.5]];
//!     let y_test = vec![0.0];
//!
//!     // Create model with auto-tuning (recommended)
//!     let mut model = OptimizedPKBoostShannon::auto(x_train.view(), y_train.view());
//!
//!     // Train with optional validation set for early stopping
//!     model.fit(x_train.view(), y_train.view(), None, true)?;
//!
//!     // Predict probabilities
//!     let predictions = model.predict_proba(x_test.view())?;
//!     let predictions = predictions.to_vec();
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
//! use ndarray::array;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     // Replace with your own data: one row per sample.
//!     let x_train = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]];
//!     let y_train = array![0.0, 1.0, 2.0]; // Class labels: 0, 1, 2, ...
//!     let x_test = array![[0.1, 0.9]];
//!
//!     // Specify number of classes
//!     let mut model = MultiClassPKBoost::new(3);
//!
//!     // Train
//!     model.fit(x_train.view(), y_train.view(), None, true)?;
//!
//!     // Get class probabilities [n_samples, n_classes]
//!     let probs = model.predict_proba(x_test.view())?;
//!
//!     // Or get predicted class indices
//!     let predictions = model.predict(x_test.view())?;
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
//! use ndarray::array;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     // Replace with your own data: one row per sample.
//!     let x_train = array![[1.0], [2.0], [3.0], [4.0]];
//!     let y_train = array![1.0, 2.0, 3.0, 4.0]; // continuous targets
//!     let x_test = array![[2.5]];
//!     let y_test = vec![2.5];
//!
//!     // Create regressor with auto configuration
//!     let mut model = PKBoostRegressor::auto(x_train.view(), y_train.view());
//!
//!     // Train
//!     model.fit(x_train.view(), y_train.view(), None, true)?;
//!
//!     // Predict
//!     let predictions = model.predict(x_test.view())?.to_vec();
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
//! use ndarray::array;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     // Replace with your own initial data.
//!     let x_train = array![[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.5, 1.5]];
//!     let y_train = array![0.0, 1.0, 0.0, 1.0];
//!
//!     // Create adaptive model
//!     let mut model = AdversarialLivingBooster::new(x_train.view(), y_train.view());
//!
//!     // Initial training
//!     model.fit_initial(x_train.view(), y_train.view(), None, true)?;
//!
//!     // As new data arrives, observe it (model adapts automatically)
//!     let x_new = array![[0.2, 0.8]];
//!     let y_new = array![0.0];
//!     model.observe_batch(x_new.view(), y_new.view(), true)?;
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
//! use ndarray::array;
//! use pkboost::OptimizedPKBoostShannon;
//!
//! let x_train = array![[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.5, 1.5]];
//! let y_train = array![0.0, 1.0, 0.0, 1.0];
//!
//! // Save model
//! let model = OptimizedPKBoostShannon::auto(x_train.view(), y_train.view());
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

#[path = "runtime/adaptive_parallel.rs"]
pub mod adaptive_parallel;
#[path = "models/adversarial.rs"]
pub mod adversarial;
#[path = "training/auto_params.rs"]
pub mod auto_params;
#[path = "training/auto_tuner.rs"]
pub mod auto_tuner;
#[path = "core/constants.rs"]
pub mod constants;
#[path = "kernels/entropy_table.rs"]
pub mod entropy_table;
#[path = "kernels/histogram_avx.rs"]
mod histogram_avx;
#[path = "kernels/histogram_scalar.rs"]
mod histogram_scalar;
// #[path = "runtime/fork_parallel.rs"]
// pub mod fork_parallel;
#[path = "data/histogram_builder.rs"]
pub mod histogram_builder;
#[path = "core/huber_loss.rs"]
pub mod huber_loss;
#[path = "models/living_booster.rs"]
pub mod living_booster;
#[path = "models/living_regressor.rs"]
pub mod living_regressor;
#[path = "core/loss.rs"]
pub mod loss;
#[path = "runtime/metabolism.rs"]
pub mod metabolism;
#[path = "metrics/metrics.rs"]
pub mod metrics;
#[path = "models/model.rs"]
pub mod model;
#[path = "models/multiclass.rs"]
pub mod multiclass;
#[path = "data/optimized_data.rs"]
pub mod optimized_data;
#[path = "models/partitioned_classifier.rs"]
pub mod partitioned_classifier;
#[path = "core/precision.rs"]
pub mod precision;
#[path = "runtime/profiler.rs"]
pub mod profiler;
#[path = "bindings/python_bindings.rs"]
pub mod python_bindings;
#[path = "models/regression.rs"]
pub mod regression;
#[path = "models/tree.rs"]
pub mod tree;
#[path = "models/tree_regression.rs"]
pub mod tree_regression;

// Re-exports for convenient access
pub use adversarial::AdversarialEnsemble;
pub use auto_params::{auto_params, AutoHyperParams, DataStats};
pub use constants::*;
pub use histogram_builder::{BinConvention, OptimizedHistogramBuilder};
pub use huber_loss::HuberLoss;
pub use living_booster::AdversarialLivingBooster;
pub use living_regressor::{AdaptiveRegressor, SystemState};
pub use loss::{LossType, MSELoss, OptimizedShannonLoss, PoissonLoss};
pub use metabolism::FeatureMetabolism;
pub use metrics::{calculate_pr_auc, calculate_roc_auc, calculate_shannon_entropy};
pub use model::{OptimizedPKBoostShannon, PKBoostBuilder};
pub use multiclass::MultiClassPKBoost;
pub use optimized_data::CachedHistogram;
pub use optimized_data::TransposedData;
pub use partitioned_classifier::{
    PartitionConfig, PartitionMethod, PartitionedClassifier, PartitionedClassifierBuilder, TaskType,
};
pub use precision::{AdaptiveCompute, PrecisionLevel, ProgressiveBuffer, ProgressivePrecision};
pub use profiler::{enable_profiling, print_profiling_report, reset_profiler};
pub use regression::{
    calculate_mad, calculate_mae, calculate_r2, calculate_rmse, detect_outliers,
    MSELoss as RegressionMSELoss, PKBoostRegressor, RegressionLossType,
};
pub use tree::{HistSplitResult, OptimizedTreeShannon, TreeParams};

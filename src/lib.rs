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
//! ## Quick start
//!
//! The restricted diagnostic accepts explicit binary classification and MSE regression. Examples select the API available in the compiled feature set. Historical APIs remain unqualified.
//!
//! ### Binary classification
//!
//! ```rust
//! # fn main() -> Result<(), String> {
//! use ndarray::array;
//! let x = array![[0.],[1.],[2.],[3.],[4.],[5.]];
//! let y = array![0.,0.,0.,1.,1.,1.];
//! # #[cfg(not(feature="restricted"))]
//! # {
//! let mut model = pkboost::OptimizedPKBoostShannon::builder().n_estimators(3)
//!     .min_samples_split(2).random_seed(42).build();
//! model.fit(x.view(), y.view(), None, false)?;
//! let scores = model.predict_proba(x.view())?;
//! let labels = y.as_slice().unwrap();
//! let p = scores.as_slice().unwrap();
//! assert!(pkboost::calculate_pr_auc(labels, p).is_finite());
//! assert!(pkboost::calculate_roc_auc(labels, p).is_finite());
//! # }
//! # #[cfg(feature="restricted")]
//! # {
//! let config = pkboost::Config {
//!     n_estimators:3, learning_rate:0.05, max_depth:2, min_samples_split:2,
//!     min_child_weight:0.1, reg_lambda:1., gamma:0., subsample:1.,
//!     colsample_bytree:1., scale_pos_weight:1., random_seed:Some(42),
//! };
//! let mut model = pkboost::Binary::new(config)?;
//! model.fit(x.view(), y.view(), None, false)?;
//! assert!(model.predict_proba(x.view())?.iter().all(|p| (0.0..=1.0).contains(p)));
//! # }
//! # Ok(())
//! # }
//! ```
//!
//! ### Multiclass is legacy only. Restricted training rejects a third label.
//!
//! ```rust
//! # fn main() -> Result<(), String> {
//! use ndarray::array;
//! let x = array![[0.],[1.],[2.],[3.],[4.],[5.]];
//! let y = array![0.,0.,0.,1.,1.,1.];
//! # #[cfg(not(feature="restricted"))]
//! # {
//! let mut model = pkboost::MultiClassPKBoost::new(3);
//! let labels = array![0.,0.,1.,1.,2.,2.];
//! model.fit(x.view(), labels.view(), None, false)?;
//! assert_eq!(model.predict_proba(x.view())?.dim(), (6,3));
//! assert_eq!(model.predict(x.view())?.len(),6);
//! # }
//! # #[cfg(feature="restricted")]
//! # {
//! let config = pkboost::Config {
//!     n_estimators:3, learning_rate:0.05, max_depth:2, min_samples_split:2,
//!     min_child_weight:0.1, reg_lambda:1., gamma:0., subsample:1.,
//!     colsample_bytree:1., scale_pos_weight:1., random_seed:Some(42),
//! };
//! let mut model = pkboost::Binary::new(config)?;
//! let labels = array![0.,0.,1.,1.,2.,2.];
//! assert!(model.fit(x.view(), labels.view(), None, false).is_err());
//! # }
//! # Ok(())
//! # }
//! ```
//!
//! ### Explicit MSE regression
//!
//! ```rust
//! # fn main() -> Result<(), String> {
//! use ndarray::array;
//! let x = array![[0.],[1.],[2.],[3.],[4.],[5.]];
//! let y = array![0.,0.,0.,1.,1.,1.];
//! # #[cfg(not(feature="restricted"))]
//! # {
//! let mut model = pkboost::PKBoostRegressor::new();
//! model.n_estimators=3;
//! model.fit(x.view(), y.view(), None, false)?;
//! let preds=model.predict(x.view())?;
//! let (labels, values)=(y.as_slice().unwrap(), preds.as_slice().unwrap());
//! assert!(pkboost::calculate_rmse(labels,values).is_finite());
//! assert!(pkboost::calculate_r2(labels,values).is_finite());
//! # }
//! # #[cfg(feature="restricted")]
//! # {
//! let config = pkboost::Config {
//!     n_estimators:3, learning_rate:0.05, max_depth:2, min_samples_split:2,
//!     min_child_weight:0.1, reg_lambda:1., gamma:0., subsample:1.,
//!     colsample_bytree:1., scale_pos_weight:1., random_seed:Some(42),
//! };
//! let mut model=pkboost::Mse::new(config)?;
//! model.fit(x.view(),y.view(),None,false)?;
//! assert_eq!(model.predict(x.view())?.len(),6);
//! # }
//! # Ok(())
//! # }
//! ```
//!
//! ### Legacy monitoring only. Restricted models require explicit refits.
//!
//! ```rust
//! # fn main() -> Result<(), String> {
//! use ndarray::array;
//! let x = array![[0.],[1.],[2.],[3.],[4.],[5.]];
//! let y = array![0.,0.,0.,1.,1.,1.];
//! # #[cfg(not(feature="restricted"))]
//! # {
//! let mut model=pkboost::AdversarialLivingBooster::new(x.view(),y.view());
//! model.fit_initial(x.view(),y.view(),None,false)?;
//! let before=model.predict_proba(x.view())?;
//! model.observe_batch(x.view(),y.view(),false)?;
//! assert_eq!(model.get_metamorphosis_count(),0);
//! assert_eq!(before,model.predict_proba(x.view())?);
//! # }
//! # #[cfg(feature="restricted")]
//! # {
//! let config = pkboost::Config {
//!     n_estimators:3, learning_rate:0.05, max_depth:2, min_samples_split:2,
//!     min_child_weight:0.1, reg_lambda:1., gamma:0., subsample:1.,
//!     colsample_bytree:1., scale_pos_weight:1., random_seed:Some(42),
//! };
//! let mut model=pkboost::Binary::new(config)?;
//! model.fit(x.view(),y.view(),None,false)?;
//! let before=model.to_json()?;
//! assert!(model.fit(x.view(),array![0.,1.].view(),None,false).is_err());
//! assert_eq!(model.to_json()?,before);
//! # }
//! # Ok(())
//! # }
//! ```
//!
//! ### Configuration and unit weighting
//!
//! ```rust
//! # fn main() -> Result<(), String> {
//! use ndarray::array;
//! let x = array![[0.],[1.],[2.],[3.],[4.],[5.]];
//! let y = array![0.,0.,0.,1.,1.,1.];
//! # #[cfg(not(feature="restricted"))]
//! # {
//! let model=pkboost::OptimizedPKBoostShannon::builder()
//!     .n_estimators(3).histogram_bins(32).scale_pos_weight(1.).build();
//! assert_eq!(model.histogram_bins,32);
//! # }
//! # #[cfg(feature="restricted")]
//! # {
//! let config = pkboost::Config {
//!     n_estimators:3, learning_rate:0.05, max_depth:2, min_samples_split:2,
//!     min_child_weight:0.1, reg_lambda:1., gamma:0., subsample:1.,
//!     colsample_bytree:1., scale_pos_weight:1., random_seed:Some(42),
//! };
//! assert!(pkboost::Binary::new(config.clone()).is_ok());
//! let weighted=pkboost::Config{scale_pos_weight:3.,..config};
//! assert!(pkboost::Binary::new(weighted).is_err());
//! # }
//! # Ok(())
//! # }
//! ```
//!
//! ### In-memory persistence. Legacy JSON and the restricted schema are incompatible.
//!
//! ```rust
//! # fn main() -> Result<(), String> {
//! use ndarray::array;
//! let x = array![[0.],[1.],[2.],[3.],[4.],[5.]];
//! let y = array![0.,0.,0.,1.,1.,1.];
//! # #[cfg(not(feature="restricted"))]
//! # {
//! let mut model=pkboost::OptimizedPKBoostShannon::builder().n_estimators(3).build();
//! model.fit(x.view(),y.view(),None,false)?;
//! let text=serde_json::to_string(&model).map_err(|e|e.to_string())?;
//! let restored:pkboost::OptimizedPKBoostShannon=serde_json::from_str(&text).map_err(|e|e.to_string())?;
//! assert_eq!(model.predict_proba(x.view())?,restored.predict_proba(x.view())?);
//! # }
//! # #[cfg(feature="restricted")]
//! # {
//! let config = pkboost::Config {
//!     n_estimators:3, learning_rate:0.05, max_depth:2, min_samples_split:2,
//!     min_child_weight:0.1, reg_lambda:1., gamma:0., subsample:1.,
//!     colsample_bytree:1., scale_pos_weight:1., random_seed:Some(42),
//! };
//! let mut model=pkboost::Binary::new(config)?;
//! model.fit(x.view(),y.view(),None,false)?;
//! let restored=pkboost::Binary::from_bytes(model.to_json()?.as_bytes())?;
//! assert_eq!(model.predict_proba(x.view())?,restored.predict_proba(x.view())?);
//! # }
//! # Ok(())
//! # }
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
#[cfg(all(test, feature = "restricted"))]
#[path = "runtime/adaptive_parallel.rs"]
mod adaptive_parallel;
#[cfg(not(feature = "restricted"))]
#[path = "models/adversarial.rs"]
pub mod adversarial;
#[cfg(all(feature = "restricted", test))]
#[path = "models/adversarial.rs"]
mod adversarial;
#[cfg(not(feature = "restricted"))]
#[path = "training/auto_params.rs"]
pub mod auto_params;
#[cfg(all(feature = "restricted", test))]
#[path = "training/auto_params.rs"]
mod auto_params;
#[cfg(not(feature = "restricted"))]
#[path = "training/auto_tuner.rs"]
pub mod auto_tuner;
#[cfg(all(feature = "restricted", test))]
#[path = "training/auto_tuner.rs"]
mod auto_tuner;
#[cfg(not(feature = "restricted"))]
#[path = "core/constants.rs"]
pub mod constants;
#[cfg(all(feature = "restricted", test))]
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
#[cfg(not(feature = "restricted"))]
#[path = "runtime/prospective_gate.rs"]
pub mod prospective_gate;
#[cfg(all(feature = "restricted", test))]
#[path = "runtime/prospective_gate.rs"]
mod prospective_gate;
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
#[cfg(all(feature = "restricted", test))]
#[path = "core/huber_loss.rs"]
mod huber_loss;
#[cfg(not(feature = "restricted"))]
#[path = "models/living_booster.rs"]
pub mod living_booster;
#[cfg(all(feature = "restricted", test))]
#[path = "models/living_booster.rs"]
mod living_booster;
#[cfg(not(feature = "restricted"))]
#[path = "models/living_regressor.rs"]
pub mod living_regressor;
#[cfg(all(feature = "restricted", test))]
#[path = "models/living_regressor.rs"]
mod living_regressor;
#[cfg(not(feature = "restricted"))]
#[path = "core/loss.rs"]
pub mod loss;
#[cfg(all(feature = "restricted", test))]
#[path = "core/loss.rs"]
mod loss;
#[cfg(not(feature = "restricted"))]
#[path = "runtime/metabolism.rs"]
pub mod metabolism;
#[cfg(all(feature = "restricted", test))]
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
#[cfg(all(feature = "restricted", test))]
#[path = "models/model.rs"]
mod model;
#[cfg(not(feature = "restricted"))]
#[path = "models/multiclass.rs"]
pub mod multiclass;
#[cfg(all(feature = "restricted", test))]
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
#[cfg(all(feature = "restricted", test))]
#[path = "models/partitioned_classifier.rs"]
mod partitioned_classifier;
#[cfg(not(feature = "restricted"))]
#[path = "core/precision.rs"]
pub mod precision;
#[cfg(all(feature = "restricted", test))]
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
#[cfg(all(feature = "restricted", test))]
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
#[cfg(all(feature = "restricted", test))]
#[path = "models/tree_regression.rs"]
mod tree_regression;

// Re-exports for convenient access
#[cfg(not(feature = "restricted"))]
pub use adversarial::AdversarialEnsemble;
#[cfg(not(feature = "restricted"))]
pub use auto_params::{auto_params, AutoHyperParams, DataStats};
#[cfg(not(feature = "restricted"))]
pub use constants::*;
#[cfg(not(feature = "restricted"))]
pub use histogram_builder::{BinConvention, OptimizedHistogramBuilder};
#[cfg(not(feature = "restricted"))]
pub use huber_loss::HuberLoss;
#[cfg(not(feature = "restricted"))]
pub use living_booster::AdversarialLivingBooster;
#[cfg(not(feature = "restricted"))]
pub use living_regressor::{AdaptiveRegressor, SystemState};
#[cfg(not(feature = "restricted"))]
pub use loss::{LossType, MSELoss, OptimizedShannonLoss, PoissonLoss};
#[cfg(not(feature = "restricted"))]
pub use metabolism::FeatureMetabolism;
#[cfg(not(feature = "restricted"))]
pub use metrics::{calculate_pr_auc, calculate_roc_auc, calculate_shannon_entropy};
#[cfg(not(feature = "restricted"))]
pub use model::{OptimizedPKBoostShannon, PKBoostBuilder};
#[cfg(not(feature = "restricted"))]
pub use multiclass::MultiClassPKBoost;
#[cfg(not(feature = "restricted"))]
pub use optimized_data::CachedHistogram;
#[cfg(not(feature = "restricted"))]
pub use optimized_data::TransposedData;
#[cfg(not(feature = "restricted"))]
pub use partitioned_classifier::{
    PartitionConfig, PartitionMethod, PartitionedClassifier, PartitionedClassifierBuilder, TaskType,
};
#[cfg(not(feature = "restricted"))]
pub use precision::{AdaptiveCompute, PrecisionLevel, ProgressiveBuffer, ProgressivePrecision};
#[cfg(not(feature = "restricted"))]
pub use profiler::{enable_profiling, print_profiling_report, reset_profiler};
#[cfg(not(feature = "restricted"))]
pub use regression::{
    calculate_mad, calculate_mae, calculate_r2, calculate_rmse, detect_outliers,
    MSELoss as RegressionMSELoss, PKBoostRegressor, RegressionLossType,
};
#[cfg(feature = "restricted")]
pub use restricted::Binary as OptimizedPKBoostShannon;
#[cfg(feature = "restricted")]
pub use restricted::Mse as PKBoostRegressor;
#[cfg(not(feature = "restricted"))]
pub use tree::{HistSplitResult, OptimizedTreeShannon, TreeParams};

#[cfg(test)]
mod phase81_fresh_math;

#[cfg(all(
    feature = "restricted",
    any(
        feature = "codex-node-order-instrumentation",
        feature = "codex-legacy-bin-convention"
    )
))]
compile_error!("restricted builds require the standard kernels and bin convention");

#[cfg(feature = "restricted")]
mod restricted;
#[cfg(feature = "restricted")]
pub use restricted::{Binary, Config, Mse};

#[cfg(feature = "restricted")]
#[path = "bindings/restricted.rs"]
mod restricted_python;

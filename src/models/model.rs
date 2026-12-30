// Main gradient boosting model with auto-tuning and adaptive features
// This is basically xgboost but with shannon entropy guidance and better handling of imbalanced data

use crate::auto_params::DataStats;
use crate::auto_tuner::auto_tune_principled;
use crate::profiler::{add_time, profile_start, GLOBAL_PROFILER};
use crate::{
    histogram_builder::OptimizedHistogramBuilder,
    loss::OptimizedShannonLoss,
    metrics::AUCCalculator,
    optimized_data::TransposedData,
    tree::{OptimizedTreeShannon, TreeParams},
};
use ndarray::{Array1, ArrayView1, ArrayView2};
use rand::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

// Builder pattern for creating models with custom hyperparameters
pub struct PKBoostBuilder {
    n_estimators: Option<usize>,
    learning_rate: Option<f64>,
    max_depth: Option<usize>,
    min_samples_split: Option<usize>,
    min_child_weight: Option<f64>,
    reg_lambda: Option<f64>,
    gamma: Option<f64>,
    subsample: Option<f64>,
    colsample_bytree: Option<f64>,
    early_stopping_rounds: Option<usize>,
    histogram_bins: Option<usize>,
    mi_weight: Option<f64>,
    scale_pos_weight: Option<f64>,
    random_seed: Option<u64>,
    use_auto_params: bool,
}

impl Default for PKBoostBuilder {
    fn default() -> Self {
        Self {
            n_estimators: None,
            learning_rate: None,
            max_depth: None,
            min_samples_split: None,
            min_child_weight: None,
            reg_lambda: None,
            gamma: None,
            subsample: None,
            colsample_bytree: None,
            early_stopping_rounds: None,
            histogram_bins: None,
            mi_weight: None,
            scale_pos_weight: None,
            random_seed: None,
            use_auto_params: false,
        }
    }
}

impl PKBoostBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn auto(mut self) -> Self {
        self.use_auto_params = true;
        self
    }

    pub fn n_estimators(mut self, n: usize) -> Self {
        self.n_estimators = Some(n);
        self
    }

    pub fn learning_rate(mut self, lr: f64) -> Self {
        self.learning_rate = Some(lr);
        self
    }

    pub fn max_depth(mut self, depth: usize) -> Self {
        self.max_depth = Some(depth);
        self
    }

    pub fn min_samples_split(mut self, n: usize) -> Self {
        self.min_samples_split = Some(n);
        self
    }

    pub fn min_child_weight(mut self, weight: f64) -> Self {
        self.min_child_weight = Some(weight);
        self
    }

    pub fn reg_lambda(mut self, lambda: f64) -> Self {
        self.reg_lambda = Some(lambda);
        self
    }

    pub fn gamma(mut self, g: f64) -> Self {
        self.gamma = Some(g);
        self
    }

    pub fn subsample(mut self, ratio: f64) -> Self {
        self.subsample = Some(ratio);
        self
    }

    pub fn colsample_bytree(mut self, ratio: f64) -> Self {
        self.colsample_bytree = Some(ratio);
        self
    }

    pub fn early_stopping_rounds(mut self, rounds: usize) -> Self {
        self.early_stopping_rounds = Some(rounds);
        self
    }

    pub fn histogram_bins(mut self, bins: usize) -> Self {
        self.histogram_bins = Some(bins);
        self
    }

    pub fn mi_weight(mut self, weight: f64) -> Self {
        self.mi_weight = Some(weight);
        self
    }

    pub fn scale_pos_weight(mut self, weight: f64) -> Self {
        self.scale_pos_weight = Some(weight);
        self
    }

    /// Set a reproducible seed for row and feature subsampling.
    pub fn random_seed(mut self, seed: u64) -> Self {
        self.random_seed = Some(seed);
        self
    }

    pub fn build_with_data(
        self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, f64>,
    ) -> OptimizedPKBoostShannon {
        if self.use_auto_params {
            let stats = compute_data_stats(x, y.as_slice().unwrap());
            let imbalance = (1.0 - stats.pos_ratio) / stats.pos_ratio.max(1e-6); // class weight

            let mut model = OptimizedPKBoostShannon {
                n_estimators: 0,
                learning_rate: 0.0,
                max_depth: 0,
                min_samples_split: 0,
                min_child_weight: 0.0,
                reg_lambda: 0.0,
                gamma: 0.0,
                subsample: 0.0,
                colsample_bytree: 0.0,
                early_stopping_rounds: 0,
                histogram_bins: 0,
                mi_weight: 0.0,
                scale_pos_weight: 0.0,
                trees: Vec::new(),
                base_score: 0.0,
                best_iteration: 0,
                best_score: f64::NEG_INFINITY,
                fitted: false,
                loss_fn: OptimizedShannonLoss::new(),
                histogram_builder: None,
                auto_tuned: true,
                metric_history: Vec::new(),
                patience_counter: 0,
                binned_data_cache: None,
                random_seed: None,
            };

            // let the auto-tuner set all hyperparameters based on data characteristics
            auto_tune_principled(&mut model, stats.n_rows, stats.n_cols, stats.pos_ratio);
            model.scale_pos_weight = imbalance;

            OptimizedPKBoostShannon {
                n_estimators: self.n_estimators.unwrap_or(model.n_estimators),
                learning_rate: self.learning_rate.unwrap_or(model.learning_rate),
                max_depth: self.max_depth.unwrap_or(model.max_depth),
                min_samples_split: self.min_samples_split.unwrap_or(model.min_samples_split),
                min_child_weight: self.min_child_weight.unwrap_or(model.min_child_weight),
                reg_lambda: self.reg_lambda.unwrap_or(model.reg_lambda),
                gamma: self.gamma.unwrap_or(model.gamma),
                subsample: self.subsample.unwrap_or(model.subsample),
                colsample_bytree: self.colsample_bytree.unwrap_or(model.colsample_bytree),
                early_stopping_rounds: self
                    .early_stopping_rounds
                    .unwrap_or(model.early_stopping_rounds),
                histogram_bins: self.histogram_bins.unwrap_or(model.histogram_bins),
                mi_weight: self.mi_weight.unwrap_or(model.mi_weight),
                scale_pos_weight: self.scale_pos_weight.unwrap_or(model.scale_pos_weight),
                trees: model.trees,
                base_score: model.base_score,
                best_iteration: model.best_iteration,
                best_score: model.best_score,
                fitted: model.fitted,
                loss_fn: model.loss_fn,
                histogram_builder: model.histogram_builder,
                auto_tuned: model.auto_tuned,
                metric_history: model.metric_history,
                patience_counter: model.patience_counter,
                binned_data_cache: None,
                random_seed: self.random_seed,
            }
        } else {
            self.build()
        }
    }

    pub fn build(self) -> OptimizedPKBoostShannon {
        OptimizedPKBoostShannon {
            n_estimators: self.n_estimators.unwrap_or(1000),
            learning_rate: self.learning_rate.unwrap_or(0.05),
            max_depth: self.max_depth.unwrap_or(6),
            min_samples_split: self.min_samples_split.unwrap_or(100),
            min_child_weight: self.min_child_weight.unwrap_or(5.0),
            reg_lambda: self.reg_lambda.unwrap_or(2.0),
            gamma: self.gamma.unwrap_or(0.1),
            subsample: self.subsample.unwrap_or(0.8),
            colsample_bytree: self.colsample_bytree.unwrap_or(0.7),
            early_stopping_rounds: self.early_stopping_rounds.unwrap_or(75),
            histogram_bins: self.histogram_bins.unwrap_or(32),
            mi_weight: self.mi_weight.unwrap_or(0.3),
            scale_pos_weight: self.scale_pos_weight.unwrap_or(1.0),
            trees: Vec::new(),
            base_score: 0.0,
            best_iteration: 0,
            best_score: f64::NEG_INFINITY,
            fitted: false,
            loss_fn: OptimizedShannonLoss::new(),
            histogram_builder: None,
            auto_tuned: false,
            metric_history: Vec::new(),
            patience_counter: 0,
            binned_data_cache: None,
            random_seed: self.random_seed,
        }
    }
}

fn compute_data_stats(x: ArrayView2<'_, f64>, y: &[f64]) -> DataStats {
    let n_rows = x.nrows();
    let n_cols = x.ncols();

    let pos_count = y.iter().filter(|&&v| v > 0.5).count();

    let mut missing_count = 0;
    let mut max_cardinality = 0;

    for col_idx in 0..n_cols {
        let mut unique_vals = std::collections::HashSet::new();
        let mut col_missing = 0;

        for row_idx in 0..n_rows {
            let val = x[[row_idx, col_idx]];
            if val.is_nan() {
                col_missing += 1;
            } else {
                unique_vals.insert(val.to_bits());
            }
        }

        missing_count += col_missing;
        max_cardinality = max_cardinality.max(unique_vals.len());
    }

    DataStats::from_slices(n_rows, n_cols, pos_count, missing_count, max_cardinality)
}

#[derive(Debug, Serialize, Deserialize)]
pub struct OptimizedPKBoostShannon {
    pub n_estimators: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_child_weight: f64,
    pub reg_lambda: f64,       // L2 regularization
    pub gamma: f64,            // complexity penalty
    pub subsample: f64,        // row sampling ratio
    pub colsample_bytree: f64, // column sampling ratio
    pub early_stopping_rounds: usize,
    pub histogram_bins: usize,
    pub mi_weight: f64,        // weight for mutual information (entropy) term
    pub scale_pos_weight: f64, // upweight minority class
    pub trees: Vec<OptimizedTreeShannon>,
    base_score: f64,
    best_iteration: usize,
    #[serde(
        default = "default_best_score",
        skip_serializing_if = "is_neg_infinity"
    )]
    best_score: f64,
    fitted: bool,
    #[serde(default)]
    pub loss_fn: OptimizedShannonLoss,
    pub histogram_builder: Option<OptimizedHistogramBuilder>,
    auto_tuned: bool,
    pub metric_history: Vec<f64>, // for smoothed early stopping
    pub patience_counter: usize,
    #[serde(skip)] // Cache can be rebuilt, no need to serialize
    pub binned_data_cache: Option<TransposedData>,
    #[serde(default)]
    pub random_seed: Option<u64>,
}

fn default_best_score() -> f64 {
    f64::NEG_INFINITY
}

fn is_neg_infinity(value: &f64) -> bool {
    value.is_infinite() && value.is_sign_negative()
}

impl OptimizedPKBoostShannon {
    /// Create auto-tuned model from ArrayView2 (zero-copy from Python)
    pub fn auto(x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Self {
        Self::builder().auto().build_with_data(x, y)
    }

    pub fn new() -> Self {
        Self::builder().build()
    }

    pub fn builder() -> PKBoostBuilder {
        PKBoostBuilder::new()
    }

    pub fn is_auto_tuned(&self) -> bool {
        self.auto_tuned
    }

    /// Main training loop - standard gradient boosting with performance optimizations
    /// Accepts ArrayView2 for zero-copy data transfer from Python
    pub fn fit(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, f64>,
        eval_set: Option<(ArrayView2<'_, f64>, ArrayView1<'_, f64>)>,
        verbose: bool,
    ) -> Result<(), String> {
        let fit_start_time = Instant::now();
        let profile_fit_start = profile_start();
        let n_samples = x.nrows();
        if n_samples == 0 {
            return Err("Input data is empty".to_string());
        }
        let n_features = x.ncols();
        if n_features == 0 {
            return Err("Input data must contain at least one feature".to_string());
        }
        if y.len() != n_samples {
            return Err(format!(
                "x has {} rows but y has {} labels",
                n_samples,
                y.len()
            ));
        }
        let y_slice = y.as_slice().ok_or("y must be contiguous")?;
        let binary = |values: &[f64]| values.iter().all(|&v| v == 0.0 || v == 1.0);
        if !binary(y_slice) {
            return Err("Binary targets must be 0 or 1".into());
        }
        if let Some((x_val, y_val)) = eval_set {
            if x_val.ncols() != n_features {
                return Err(format!(
                    "validation data has {} features but training data has {}",
                    x_val.ncols(),
                    n_features
                ));
            }
            if x_val.nrows() != y_val.len() {
                return Err(format!(
                    "validation data has {} rows but {} labels",
                    x_val.nrows(),
                    y_val.len()
                ));
            }
            let labels = y_val
                .as_slice()
                .ok_or("validation labels must be contiguous")?;
            if !binary(labels) {
                return Err("Binary validation targets must be 0 or 1".into());
            }
            if labels.is_empty() {
                return Err("Explicit validation data must be nonempty".into());
            }
        }

        // `fit` starts a fresh training run. Warm-start behavior, if needed,
        // should be exposed through a separate explicit API.
        self.trees.clear();
        self.histogram_builder = None;
        self.binned_data_cache = None;
        self.best_iteration = 0;
        self.best_score = f64::NEG_INFINITY;
        self.metric_history.clear();
        self.patience_counter = 0;
        self.fitted = false;

        let pos_ratio = y_slice.iter().sum::<f64>() / y_slice.len() as f64;

        if verbose {
            println!("DRB training started");
            println!("Dataset: {} samples, {} features", n_samples, n_features);
            println!("Positive ratio: {:.3}", pos_ratio);
            println!(
                "Hyperparams: lr={:.3}, depth={}, trees={}, scale_pos_weight={:.2}",
                self.learning_rate, self.max_depth, self.n_estimators, self.scale_pos_weight
            );
            if self.auto_tuned {
                println!("Mode: Auto-tuned");
                println!("  Learning rate  : {:.4}", self.learning_rate);
                println!("  Max depth      : {}", self.max_depth);
                println!(
                    "  Estimators     : {} (early stop @ {})",
                    self.n_estimators, self.early_stopping_rounds
                );
                println!("  Col sample     : {:.2}", self.colsample_bytree);
                println!("  Reg lambda     : {:.4}", self.reg_lambda);
                println!("  Min child wt   : {:.2}", self.min_child_weight);
                println!("  Gamma          : {:.2}", self.gamma);
                println!("  MI weight      : {:.2}", self.mi_weight);
            }
            println!(
                "Validation set: {}",
                if eval_set.is_some() { "Yes" } else { "No" }
            );
            println!();
        }

        self.base_score = self.loss_fn.init_score(y_slice);
        let mut train_preds = vec![self.base_score; n_samples]; // raw predictions (log-odds)

        // bin continuous features into histograms for faster splitting
        if self.histogram_builder.is_none() {
            if verbose {
                println!("Building histograms (one-time)...");
            }
            let t_fit = profile_start();
            let mut histogram_builder = OptimizedHistogramBuilder::new(self.histogram_bins);
            histogram_builder.fit(x);
            add_time(&GLOBAL_PROFILER.hb_fit_ns, t_fit);
            self.histogram_builder = Some(histogram_builder);
        }

        let histogram_builder = self.histogram_builder.as_ref().unwrap();

        // OPTIMIZATION: Transform directly to columnar u8 TransposedData
        // Eliminates intermediate row-major buffer, skips transposition, and pins bin edges in L1 cache
        let t_tr = profile_start();
        self.binned_data_cache = Some(histogram_builder.transform_transposed_u8(x));
        add_time(&GLOBAL_PROFILER.hb_transform_ns, t_tr);
        let transposed_data = self.binned_data_cache.as_ref().unwrap();

        let (val_transposed, mut val_preds) = if let Some((x_val, y_val)) = eval_set {
            (
                Some(histogram_builder.transform_transposed_u8(x_val)),
                Some(vec![self.base_score; y_val.len()]),
            )
        } else {
            (None, None)
        };
        let mut val_auc_calculator = AUCCalculator::new();

        if verbose {
            println!("Histogram building complete. Starting boosting iterations...");
            if eval_set.is_some() {
                println!(
                    "{:<8} {:<10} {:<10} {:<8} {:<12} {:<10}",
                    "Iter", "Val-ROC", "Val-PR", "Time(s)", "Samples/sec", "Status"
                );
            }
        }

        // Pre-allocate persistent buffers to avoid allocations per iteration
        let mut sample_indices: Vec<usize> = (0..n_samples).collect();
        let mut feature_indices: Vec<usize> = (0..n_features).collect();
        let mut tree_preds_buf = vec![0.0f64; n_samples];
        let mut grad = vec![0.0f64; n_samples];
        let mut hess = vec![0.0f64; n_samples];
        let mut rng: StdRng = match self.random_seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => rand::make_rng::<StdRng>(),
        };

        let mut last_evaluated_prefix = 0;
        let mut gradient_collapsed = false;
        // boosting iterations
        for iteration in 0..self.n_estimators {
            // stochastic gradient boosting - subsample rows
            let t_sub = profile_start();
            let sample_size = (self.subsample * n_samples as f64) as usize;
            if sample_size < n_samples {
                sample_indices.clear();
                // Fast sorted subsampling: coin flip / Bernoulli selection
                // Generates samples directly in increasing order without shuffle + sort!
                let p = self.subsample;
                for i in 0..n_samples {
                    if rng.random::<f64>() < p {
                        sample_indices.push(i);
                    }
                }
                if sample_indices.is_empty() {
                    sample_indices.extend(0..n_samples);
                }
            } else if sample_indices.len() != n_samples {
                sample_indices.clear();
                sample_indices.extend(0..n_samples);
            }

            let feature_size = ((self.colsample_bytree * n_features as f64) as usize).max(1);
            if feature_size < n_features {
                feature_indices.clear();
                feature_indices.extend(0..n_features);
                feature_indices.shuffle(&mut rng);
                feature_indices.truncate(feature_size);
                feature_indices.sort_unstable();
            } else if feature_indices.len() != n_features {
                feature_indices.clear();
                feature_indices.extend(0..n_features);
            }
            add_time(&GLOBAL_PROFILER.subsample_ns, t_sub);

            // PHASE 1: Compute gradients and hessians in-place (zero allocation)
            let t_loss = profile_start();
            self.loss_fn.compute_gradient_hessian_into(
                y_slice,
                &train_preds,
                self.scale_pos_weight,
                &mut grad,
                &mut hess,
            );
            add_time(&GLOBAL_PROFILER.loss_ns, t_loss);

            let mut tree = OptimizedTreeShannon::new(self.max_depth);

            let tree_params = TreeParams {
                min_samples_split: self.min_samples_split,
                min_child_weight: self.min_child_weight,
                reg_lambda: self.reg_lambda,
                gamma: self.gamma,
                mi_weight: self.mi_weight,
                n_bins_per_feature: feature_indices
                    .iter()
                    .map(|&i| histogram_builder.n_bins_per_feature[i])
                    .collect(),
                feature_elimination_threshold: 0.01,
                #[cfg(feature = "restricted")]
                release: false,
            };

            // PHASE 2 & 3: Tree fitting + direct leaf prediction reuse
            let tree_start = profile_start();
            tree.fit_optimized_with_predictions(
                &transposed_data,
                y_slice,
                &grad,
                &hess,
                &sample_indices,
                &feature_indices,
                &tree_params,
                &mut tree_preds_buf,
            );
            add_time(&GLOBAL_PROFILER.tree_fit_ns, tree_start);

            // Guard against gradient collapse
            if (iteration + 1) % 100 == 0 {
                let grad_norm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
                if grad_norm < 0.001 {
                    // The current tree was constructed but not appended.
                    gradient_collapsed = true;
                    break;
                }
            }

            let adaptive_lr = self.learning_rate;

            // PHASE 4: Fused update and clamping in a single parallel pass
            let t_pred = profile_start();
            train_preds
                .par_iter_mut()
                .zip(tree_preds_buf.par_iter())
                .for_each(|(current_pred, &tree_pred)| {
                    *current_pred = (*current_pred + adaptive_lr * tree_pred).clamp(-10.0, 10.0);
                });
            add_time(&GLOBAL_PROFILER.pred_update_ns, t_pred);

            let mut stop_after_tree = false;
            if let (Some(ref val_transposed_data), Some(ref mut val_preds_ref), Some((_, y_val))) =
                (val_transposed.as_ref(), val_preds.as_mut(), eval_set)
            {
                let y_val_slice = y_val.as_slice().unwrap();
                let val_sample_indices: Vec<usize> = (0..val_transposed_data.n_samples).collect();
                let val_tree_preds = tree.predict_batch(val_transposed_data, &val_sample_indices);

                val_preds_ref
                    .par_iter_mut()
                    .zip(val_tree_preds.par_iter())
                    .for_each(|(current_pred, tree_pred)| {
                        *current_pred += adaptive_lr * tree_pred;
                    });

                // evaluate on validation set periodically (less frequent = faster)
                if (iteration + 1) % 20 == 0 || iteration == 0 || iteration + 1 == self.n_estimators
                {
                    last_evaluated_prefix = iteration + 1;
                    let val_probs = self.loss_fn.sigmoid(val_preds_ref);
                    val_auc_calculator.prepare(&val_probs);
                    let val_roc = val_auc_calculator.roc_auc(y_val_slice);
                    let val_pr = val_auc_calculator.pr_auc(y_val_slice);

                    // smooth metrics over last 3 evaluations to reduce noise
                    if self.metric_history.len() >= 3 {
                        self.metric_history.remove(0);
                    }
                    self.metric_history.push(val_pr);

                    let smoothed_metric =
                        self.metric_history.iter().sum::<f64>() / self.metric_history.len() as f64;

                    if verbose {
                        let total_time = fit_start_time.elapsed().as_secs_f64();
                        let samples_per_sec =
                            (n_samples as f64 * (iteration + 1) as f64) / total_time;
                        println!(
                            "{:<8} {:<10.4} {:<10.4} {:<8.1} {:<12.0} {:<10}",
                            iteration + 1,
                            val_roc,
                            val_pr,
                            total_time,
                            samples_per_sec,
                            "Training"
                        );
                        println!(
                            "  ↳ Smoothed PR-AUC: {:.4} (best: {:.4} @ iter {})",
                            smoothed_metric,
                            self.best_score,
                            self.best_iteration + 1
                        );
                        use std::io::{self, Write};
                        let _ = io::stdout().flush();
                    }

                    // update best score if we improved
                    if smoothed_metric > self.best_score + 1e-5 {
                        self.best_score = smoothed_metric;
                        self.best_iteration = iteration;
                        self.patience_counter = 0;
                    } else {
                        self.patience_counter += 1;
                    }

                    // early stopping if no improvement
                    if self.patience_counter >= self.early_stopping_rounds {
                        if verbose {
                            println!(
                                "\nEarly stopping at iteration {} (no improvement for {} rounds)",
                                iteration + 1,
                                self.early_stopping_rounds
                            );
                        }
                        stop_after_tree = true;
                    }
                }
            } else {
                self.best_iteration = iteration;
            }

            self.trees.push(tree);
            if stop_after_tree {
                break;
            }
        }

        // A collapse skips the append and validation update above. Score only
        // the actual completed prefix, using its accumulated validation margins.
        // Do not score the same prefix twice or alter the normal stopping policy.
        let completed_prefix = self.trees.len();
        if gradient_collapsed && completed_prefix > last_evaluated_prefix {
            if let (Some(vp), Some((_, y_val))) = (val_preds.as_ref(), eval_set) {
                let probabilities = self.loss_fn.sigmoid(vp);
                val_auc_calculator.prepare(&probabilities);
                let val_pr = val_auc_calculator.pr_auc(y_val.as_slice().unwrap());
                if self.metric_history.len() >= 3 {
                    self.metric_history.remove(0);
                }
                self.metric_history.push(val_pr);
                let smoothed_metric =
                    self.metric_history.iter().sum::<f64>() / self.metric_history.len() as f64;
                if smoothed_metric > self.best_score + 1e-5 {
                    self.best_score = smoothed_metric;
                    self.best_iteration = completed_prefix - 1;
                    self.patience_counter = 0;
                } else {
                    self.patience_counter += 1;
                }
                if verbose {
                    println!(
                        "Final completed validation prefix {} (gradient collapse): PR-AUC {:.6}, smoothed {:.6}",
                        completed_prefix, val_pr, smoothed_metric
                    );
                }
            }
        }

        self.fitted = true;
        add_time(&GLOBAL_PROFILER.fit_wall_ns, profile_fit_start);
        self.trees.truncate(self.best_iteration + 1);

        // Keep the final training summary visible even when verbose output is off.
        let final_time = fit_start_time.elapsed().as_secs_f64();
        println!("Training complete");
        println!("Best iteration: {}", self.best_iteration + 1);
        println!("Best score: {:.6}", self.best_score);
        println!("Total time: {:.2}s", final_time);
        println!("Final trees: {}", self.trees.len());

        Ok(())
    }

    /// Predict probabilities from ArrayView2 (zero-copy from Python)
    pub fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>, String> {
        let prediction_start = profile_start();
        if !self.fitted {
            return Err("Model not fitted".to_string());
        }

        let histogram_builder = self
            .histogram_builder
            .as_ref()
            .ok_or("Missing fitted histogram")?;
        if x.ncols() != histogram_builder.n_bins_per_feature.len() {
            return Err("Prediction feature count differs from training".into());
        }
        let transposed_data = histogram_builder.transform_transposed_u8(x);
        let n_samples = transposed_data.n_samples;
        let sample_indices: Vec<usize> = (0..n_samples).collect();

        let mut predictions = vec![self.base_score; n_samples];

        for tree in &self.trees {
            let tree_preds = tree.predict_batch(&transposed_data, &sample_indices);
            predictions
                .par_iter_mut()
                .zip(tree_preds.par_iter())
                .for_each(|(current_pred, tree_pred)| {
                    *current_pred += self.learning_rate * tree_pred;
                });
        }

        add_time(&GLOBAL_PROFILER.predict_ns, prediction_start);
        Ok(Array1::from(self.loss_fn.sigmoid(&predictions)))
    }

    // OPTIMIZATION 5: Memory-mapped prediction for large datasets
    pub fn predict_proba_chunked(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>, String> {
        if !self.fitted {
            return Err("Model not fitted".to_string());
        }

        let histogram_builder = self
            .histogram_builder
            .as_ref()
            .ok_or("Missing fitted histogram")?;
        if x.ncols() != histogram_builder.n_bins_per_feature.len() {
            return Err("Prediction feature count differs from training".into());
        }
        let transposed_data = histogram_builder.transform_transposed_u8(x);

        let n_samples = transposed_data.n_samples;
        let mut predictions = vec![self.base_score; n_samples];

        // OPTIMIZATION: Process trees in chunks for better cache utilization
        const TREE_CHUNK_SIZE: usize = 8;

        for chunk in self.trees.chunks(TREE_CHUNK_SIZE) {
            for tree in chunk {
                // Process all samples for this tree chunk
                for i in 0..n_samples {
                    predictions[i] +=
                        self.learning_rate * tree.predict_from_transposed(&transposed_data, i);
                }
            }
        }

        Ok(Array1::from(self.loss_fn.sigmoid(&predictions)))
    }

    pub fn predict_proba_batch(
        &self,
        x: ArrayView2<'_, f64>,
        batch_size: usize,
    ) -> Result<Array1<f64>, String> {
        if batch_size == 0 {
            return Err("Prediction batch size must be positive".into());
        }
        if !self.fitted {
            return Err("Model not fitted".to_string());
        }

        let histogram_builder = self
            .histogram_builder
            .as_ref()
            .ok_or("Missing fitted histogram")?;
        if x.ncols() != histogram_builder.n_bins_per_feature.len() {
            return Err("Prediction feature count differs from training".into());
        }
        let transposed_data = histogram_builder.transform_transposed_u8(x);
        let mut all_predictions = Vec::with_capacity(transposed_data.n_samples);

        for batch_start in (0..transposed_data.n_samples).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(transposed_data.n_samples);
            let mut batch_preds = vec![self.base_score; batch_end - batch_start];

            for tree in &self.trees {
                let tree_preds: Vec<f64> = (batch_start..batch_end)
                    .into_par_iter()
                    .map(|sample_idx| tree.predict_from_transposed(&transposed_data, sample_idx))
                    .collect();

                batch_preds
                    .par_iter_mut()
                    .zip(tree_preds.par_iter())
                    .for_each(|(current_pred, tree_pred)| {
                        *current_pred += self.learning_rate * tree_pred;
                    });
            }

            all_predictions.extend(batch_preds);
        }

        Ok(Array1::from(self.loss_fn.sigmoid(&all_predictions)))
    }

    // remove trees that depend heavily on dead features
    pub fn prune_trees(&mut self, dead_features: &[usize], threshold: f64) -> usize {
        let initial = self.trees.len();
        self.trees
            .retain(|tree| tree.feature_dependency_score(dead_features) < threshold);
        initial - self.trees.len()
    }

    pub fn get_feature_usage(&self) -> Vec<usize> {
        let n_features = self
            .histogram_builder
            .as_ref()
            .map(|h| h.n_bins_per_feature.len())
            .unwrap_or(0);
        let mut usage = vec![0; n_features];

        for tree in &self.trees {
            for &feat in &tree.get_used_features() {
                if feat < usage.len() {
                    usage[feat] += 1;
                }
            }
        }
        usage
    }
}

impl Default for OptimizedPKBoostShannon {
    fn default() -> Self {
        Self::new()
    }
}

pub fn quick_train(
    x_train: ArrayView2<'_, f64>,
    y_train: ArrayView1<'_, f64>,
    x_val: Option<(ArrayView2<'_, f64>, ArrayView1<'_, f64>)>,
    verbose: bool,
) -> Result<OptimizedPKBoostShannon, String> {
    let mut model = OptimizedPKBoostShannon::auto(x_train, y_train);
    model.fit(x_train, y_train, x_val, verbose)?;
    Ok(model)
}

pub fn train_with_overrides(
    x_train: ArrayView2<'_, f64>,
    y_train: ArrayView1<'_, f64>,
    max_depth: Option<usize>,
    learning_rate: Option<f64>,
    verbose: bool,
) -> Result<OptimizedPKBoostShannon, String> {
    let mut builder = OptimizedPKBoostShannon::builder().auto();

    if let Some(depth) = max_depth {
        builder = builder.max_depth(depth);
    }

    if let Some(lr) = learning_rate {
        builder = builder.learning_rate(lr);
    }

    let mut model = builder.build_with_data(x_train, y_train);
    model.fit(x_train, y_train, None, verbose)?;
    Ok(model)
}

#[cfg(test)]
mod rng_migration_tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn seeded_binary_subsampling_is_repeatable() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            let x = Array2::from_shape_fn((128, 4), |(i, j)| {
                ((i * (j + 3) + j * 11) % 127) as f64 / 127.0
            });
            let y = Array1::from_iter((0..128).map(|i| if x[[i, 0]] > 0.5 { 1.0 } else { 0.0 }));
            let fit = |seed| {
                let mut model = PKBoostBuilder::new()
                    .n_estimators(12)
                    .max_depth(3)
                    .min_samples_split(4)
                    .min_child_weight(0.1)
                    .gamma(0.0)
                    .subsample(0.75)
                    .colsample_bytree(0.75)
                    .random_seed(seed)
                    .build();
                model.fit(x.view(), y.view(), None, false).unwrap();
                assert_eq!(model.trees.len(), 12);
                model.predict_proba(x.view()).unwrap()
            };
            let a = fit(1234);
            let b = fit(1234);
            assert!(a.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p)));
            assert!(a.iter().any(|p| (p - a[0]).abs() > 1e-9));
            assert_eq!(a, b);
        });
    }
}

#[cfg(test)]
mod phase3_float_roundtrip {
    #[test]
    fn finite_float_json_preserves_bits() {
        // A deterministic finite lattice across normal and subnormal magnitudes.
        let mut b = 0x1234_5678_9abc_def0u64;
        for _ in 0..10_000 {
            b = b.wrapping_mul(6364136223846793005).wrapping_add(1);
            let x = f64::from_bits(b);
            if !x.is_finite() {
                continue;
            }
            let y: f64 = serde_json::from_str(&serde_json::to_string(&x).unwrap()).unwrap();
            assert_eq!(x.to_bits(), y.to_bits(), "finite value {x:e}");
        }
    }
}

#[cfg(test)]
mod phase3_binary_final_checkpoint {
    use super::*;
    use crate::metrics::calculate_pr_auc;
    use ndarray::{Array1, Array2};
    fn fixture(start: usize, n: usize) -> (Array2<f64>, Array1<f64>) {
        let x = Array2::from_shape_fn((n, 4), |(ii, j)| {
            let i = ii + start;
            ((i * (j + 3) * 37 + (j * j + 1) * 11 + i * i * (j + 1)) % 1009) as f64 / 1009.0
        });
        let y = Array1::from_shape_fn(n, |i| {
            if x[[i, 0]] + 0.7 * x[[i, 1]] + 0.5 * x[[i, 2]] * x[[i, 3]] > 1.0 {
                1.0
            } else {
                0.0
            }
        });
        (x, y)
    }
    fn model(n: usize) -> OptimizedPKBoostShannon {
        PKBoostBuilder::new()
            .n_estimators(n)
            .learning_rate(0.2)
            .max_depth(2)
            .min_samples_split(4)
            .min_child_weight(0.1)
            .reg_lambda(1.0)
            .gamma(0.0)
            .subsample(1.0)
            .colsample_bytree(1.0)
            .scale_pos_weight(1.0)
            .random_seed(1)
            .build()
    }
    #[test]
    fn improving_short_validation_checks_final_requested_tree() {
        let (x, y) = fixture(0, 512);
        let (v, z) = fixture(1000, 256);
        let mut one = model(1);
        one.fit(x.view(), y.view(), None, false).unwrap();
        let a = one.predict_proba(v.view()).unwrap();
        let mut five = model(5);
        five.fit(x.view(), y.view(), None, false).unwrap();
        let b = five.predict_proba(v.view()).unwrap();
        assert!(
            calculate_pr_auc(z.as_slice().unwrap(), b.as_slice().unwrap())
                > calculate_pr_auc(z.as_slice().unwrap(), a.as_slice().unwrap()) + 0.02,
            "fixture must improve at final budget"
        );
        let mut checked = model(5);
        checked
            .fit(x.view(), y.view(), Some((v.view(), z.view())), false)
            .unwrap();
        assert_eq!(checked.trees.len(), 5);
        assert_eq!(checked.predict_proba(v.view()).unwrap(), b);
    }
}

#[cfg(test)]
mod phase82_n021_checkpoint {
    use super::*;
    use ndarray::{Array1, Array2};

    fn model(n: usize, patience: usize) -> OptimizedPKBoostShannon {
        PKBoostBuilder::new()
            .n_estimators(n)
            .learning_rate(0.25)
            .max_depth(1)
            .min_samples_split(4)
            .min_child_weight(1e-5)
            .reg_lambda(1e-5)
            .gamma(0.)
            .subsample(1.)
            .colsample_bytree(1.)
            .scale_pos_weight(1.)
            .early_stopping_rounds(patience)
            .random_seed(1831)
            .build()
    }
    fn homogeneous() -> (Array2<f64>, Array1<f64>, Array2<f64>, Array1<f64>) {
        let x = Array2::from_shape_fn((32, 1), |(i, _)| i as f64);
        let y = Array1::zeros(32);
        let v = x.mapv(|t| t + 0.25);
        let z = Array1::from_shape_fn(32, |i| if i >= 16 { 1. } else { 0. });
        (x, y, v, z)
    }

    #[test]
    fn actual_completed_prefix_scored_once_at_real_collapse() {
        let (x, y, v, z) = homogeneous();
        let mut complete = model(120, 100);
        complete.fit(x.view(), y.view(), None, false).unwrap();
        assert_eq!(
            complete.trees.len(),
            99,
            "fixture must reach real gradient collapse"
        );
        let mut requested = model(99, 100);
        requested
            .fit(x.view(), y.view(), Some((v.view(), z.view())), false)
            .unwrap();
        // At uniform predictions all checkpoints have AP 1/2. Scheduled
        // evaluations 1,20,40,60,80,99 yield five nonimprovements.
        assert_eq!(requested.patience_counter, 5);
        let mut collapsed = model(120, 100);
        collapsed
            .fit(x.view(), y.view(), Some((v.view(), z.view())), true)
            .unwrap();
        assert_eq!(collapsed.patience_counter, 5);
        assert_eq!(collapsed.metric_history, vec![0.5; 3]);
        assert_eq!(collapsed.best_iteration, 0);
        assert_eq!(collapsed.trees.len(), 1);
        assert_eq!(
            collapsed.predict_proba(v.view()).unwrap(),
            requested.predict_proba(v.view()).unwrap()
        );
        let restored: OptimizedPKBoostShannon =
            serde_json::from_str(&serde_json::to_string(&collapsed).unwrap()).unwrap();
        assert_eq!(
            restored.predict_proba(v.view()).unwrap(),
            collapsed.predict_proba(v.view()).unwrap()
        );
        // Actual early-stop on the cadence checkpoint 20: only two scores.
        let mut early = model(120, 1);
        early
            .fit(x.view(), y.view(), Some((v.view(), z.view())), false)
            .unwrap();
        assert_eq!(early.patience_counter, 1);
        assert_eq!(early.metric_history, vec![0.5; 2]);
        assert_eq!(early.trees.len(), 1);
        println!("actual99: 6 checks; retained1; interval20: 2 checks; retained1");
    }

    // Independently compute grouped thresholds' AP without borrowing DRB's
    // sorting implementation; use exact scores (not arbitrary tie ordering).
    fn ap(labels: &Array1<f64>, p: &Array1<f64>) -> f64 {
        let positive = labels.iter().sum::<f64>();
        if positive == 0. {
            return 0.;
        }
        let mut thresholds = p.to_vec();
        thresholds.sort_by(|a, b| b.total_cmp(a));
        thresholds.dedup();
        let mut prev = 0.;
        let mut result = 0.;
        for threshold in thresholds {
            let mut tp = 0.;
            let mut n = 0.;
            for (&label, &score) in labels.iter().zip(p.iter()) {
                if score >= threshold {
                    n += 1.;
                    tp += label;
                }
            }
            let recall = tp / positive;
            result += (recall - prev) * tp / n;
            prev = recall;
        }
        result
    }
    #[test]
    fn mixed_short_and_cadence_checkpoint_prefix_oracle() {
        let x = Array2::from_shape_fn((96, 2), |(i, j)| {
            ((i * (j + 3) * 17 + j * 31) % 97) as f64 / 97.
        });
        let y = Array1::from_shape_fn(96, |i| if x[[i, 0]] + x[[i, 1]] > 1. { 1. } else { 0. });
        let v = Array2::from_shape_fn((45, 2), |(i, j)| {
            (((i + 144) * (j + 2) * 37 + j * 11) % 101) as f64 / 101.
        });
        let z = Array1::from_shape_fn(45, |i| if v[[i, 0]] + v[[i, 1]] > 1. { 1. } else { 0. });
        for (budget, cadence) in [
            (1, vec![1]),
            (5, vec![1, 5]),
            (20, vec![1, 20]),
            (21, vec![1, 20, 21]),
            (40, vec![1, 20, 40]),
        ] {
            let mut hist = Vec::<f64>::new();
            let mut best_score = f64::NEG_INFINITY;
            let mut best = 0;
            let mut misses = 0;
            let mut expected = None;
            for n in cadence {
                let mut prefix = model(n, 100);
                prefix.fit(x.view(), y.view(), None, false).unwrap();
                let p = prefix.predict_proba(v.view()).unwrap();
                if hist.len() == 3 {
                    hist.remove(0);
                }
                hist.push(ap(&z, &p));
                let smoothed = hist.iter().sum::<f64>() / hist.len() as f64;
                if smoothed > best_score + 1e-5 {
                    best_score = smoothed;
                    best = n;
                    misses = 0;
                    expected = Some(p);
                } else {
                    misses += 1;
                }
            }
            let mut selected = model(budget, 100);
            selected
                .fit(x.view(), y.view(), Some((v.view(), z.view())), false)
                .unwrap();
            assert_eq!(selected.trees.len(), best);
            assert_eq!(selected.patience_counter, misses);
            assert!((selected.best_score - best_score).abs() < 1e-12);
            assert_eq!(selected.predict_proba(v.view()).unwrap(), expected.unwrap());
            println!("mixed planned budget {budget} selected {best}");
        }
    }

    #[test]
    fn n008_complete_empty_validation_preserves_incumbent() {
        let (x, y, v, _) = homogeneous();
        let mut incumbent = model(5, 100);
        incumbent.fit(x.view(), y.view(), None, false).unwrap();
        let before = serde_json::to_string(&incumbent).unwrap();
        let predictions = incumbent.predict_proba(v.view()).unwrap();
        let empty_x = Array2::<f64>::zeros((0, 1));
        let empty_y = Array1::<f64>::zeros(0);
        let err = incumbent
            .fit(
                x.view(),
                y.view(),
                Some((empty_x.view(), empty_y.view())),
                false,
            )
            .unwrap_err();
        assert!(err.contains("nonempty"));
        assert_eq!(serde_json::to_string(&incumbent).unwrap(), before);
        assert_eq!(incumbent.predict_proba(v.view()).unwrap(), predictions);
        incumbent.fit(x.view(), y.view(), None, false).unwrap();
        assert_eq!(incumbent.predict_proba(v.view()).unwrap(), predictions);
    }
}
#[cfg(test)]
mod phase3_empty_validation {
    use super::*;
    use ndarray::{Array1, Array2};
    #[test]
    fn reject_empty_validation_before_fitting() {
        let x = Array2::from_shape_fn((32, 2), |(i, j)| (i + j) as f64);
        let y = Array1::from_shape_fn(32, |i| (i % 2) as f64);
        let xv = Array2::zeros((0, 2));
        let yv = Array1::zeros(0);
        let mut m = PKBoostBuilder::new()
            .n_estimators(2)
            .subsample(1.0)
            .colsample_bytree(1.0)
            .random_seed(38107)
            .build();
        m.fit(x.view(), y.view(), None, false).unwrap();
        let before = m.predict_proba(x.view()).unwrap();
        let n = m.trees.len();
        assert!(m
            .fit(x.view(), y.view(), Some((xv.view(), yv.view())), false)
            .is_err());
        assert_eq!(m.trees.len(), n);
        assert_eq!(m.predict_proba(x.view()).unwrap(), before);
    }
}

#[cfg(test)]
mod phase83_cumulative_static_interactions {
    use super::*;
    use ndarray::{s, Array1, Array2};
    use serde_json::Value;

    fn fixture(offset: usize, n: usize) -> (Array2<f64>, Array1<f64>) {
        let x = Array2::from_shape_fn((n, 4), |(i, j)| {
            let t = i + offset;
            match j {
                0 => ((t * 37 + 11) % 257) as f64 / 257.,
                1 => ((t * 3 + 1) % 7) as f64 / 7.,
                2 => ((t * 19) % 19 + t % 23) as f64 * 2_f64.powi(-54),
                _ => 1.,
            }
        });
        let y = Array1::from_shape_fn(n, |i| {
            if x[[i, 0]] + 0.8 * x[[i, 1]] > 0.94 {
                1.
            } else {
                0.
            }
        });
        (x, y)
    }
    fn setup(bins: usize) -> OptimizedPKBoostShannon {
        PKBoostBuilder::new()
            .n_estimators(23)
            .max_depth(2)
            .learning_rate(0.17)
            .min_samples_split(4)
            .min_child_weight(0.1)
            .reg_lambda(0.8)
            .gamma(0.)
            .subsample(0.8)
            .colsample_bytree(0.75)
            .scale_pos_weight(1.3)
            .histogram_bins(bins)
            .random_seed(41913)
            .early_stopping_rounds(75)
            .build()
    }
    // Independently interpret only genuine serialized fitted data: first edge >=
    // value, then walk serialized topology, then ordered ensemble sum + sigmoid.
    fn score(m: &OptimizedPKBoostShannon, row: ndarray::ArrayView1<'_, f64>) -> f64 {
        let hb = m.histogram_builder.as_ref().unwrap();
        let ids: Vec<i64> = row
            .iter()
            .zip(&hb.bin_edges)
            .map(|(v, es)| es.iter().position(|e| e >= v).unwrap_or(es.len() - 1) as i64)
            .collect();
        let mut raw = m.base_score;
        for tree in &m.trees {
            let t = serde_json::to_value(tree).unwrap();
            let mut idx = 0;
            loop {
                let kind = t["node_types"][idx].as_u64().unwrap();
                if kind == 1 {
                    raw += m.learning_rate * t["leaf_values"][idx].as_f64().unwrap();
                    break;
                }
                assert_eq!(kind, 2);
                let f = t["split_features"][idx].as_u64().unwrap() as usize;
                let side = if ids[f] <= t["split_thresholds"][idx].as_i64().unwrap() {
                    "left_children"
                } else {
                    "right_children"
                };
                idx = t[side][idx].as_u64().unwrap() as usize;
            }
        }
        1. / (1. + (-raw).exp())
    }
    fn verify_interfaces(m: &OptimizedPKBoostShannon, q: ndarray::ArrayView2<'_, f64>) {
        let actual = m.predict_proba(q).unwrap();
        let reference = Array1::from_iter(q.rows().into_iter().map(|r| score(m, r)));
        assert_eq!(actual, reference, "independent ordered tree traversal");
        assert_eq!(m.predict_proba_chunked(q).unwrap(), reference);
        for batch in [1, 64, 127, 499, 500, 601] {
            assert_eq!(
                m.predict_proba_batch(q, batch).unwrap(),
                reference,
                "batch {batch}"
            );
        }
        // Cross the internal 500-sample predict_batch branch and confirm
        // slicing/cohort invariance for both sides.
        assert_eq!(
            m.predict_proba(q.slice(s![..499, ..])).unwrap(),
            reference.slice(s![..499])
        );
        assert_eq!(
            m.predict_proba(q.slice(s![..500, ..])).unwrap(),
            reference.slice(s![..500])
        );
    }

    #[test]
    fn selected_ensemble_row_batch_chunk_serialization_pruning_refit_commute() {
        let (x, y) = fixture(0, 192);
        let (v, z) = fixture(300, 97);
        for bins in [7, 11] {
            let mut m = setup(bins);
            m.fit(x.view(), y.view(), Some((v.view(), z.view())), false)
                .unwrap();
            assert!(!m.trees.is_empty());
            let hb = m.histogram_builder.as_ref().unwrap();
            // Boundary rows explicitly include exact edge, adjacent representable
            // nearby values and out-of-range extremes in each finite feature.
            let packed = Array2::from_shape_fn((503, 8), |(i, j)| {
                if j % 2 == 1 {
                    12345.
                } else {
                    let es = &hb.bin_edges[j / 2];
                    let edge = es[i % es.len()];
                    match i % 5 {
                        0 => edge,
                        1 => edge - 2_f64.powi(-52),
                        2 => edge + 2_f64.powi(-52),
                        3 => -2.,
                        _ => 2.,
                    }
                }
            });
            let q = packed.slice(s![..,..;2]);
            assert!(!q.is_standard_layout());
            verify_interfaces(&m, q);
            let mut restored: OptimizedPKBoostShannon =
                serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
            assert_eq!(
                restored.predict_proba(q).unwrap(),
                m.predict_proba(q).unwrap()
            );
            // Independent prune policy: remove trees using a selected global
            // feature in >=50% of split nodes, computing from fitted JSON.
            let records: Vec<Value> = m
                .trees
                .iter()
                .map(|t| serde_json::to_value(t).unwrap())
                .collect();
            let dependence = |t: &Value, f: usize| {
                let kinds = t["node_types"].as_array().unwrap();
                let features = t["split_features"].as_array().unwrap();
                let (mut relevant, mut total) = (0, 0);
                for (k, feat) in kinds.iter().zip(features) {
                    if k.as_u64() == Some(2) {
                        total += 1;
                        if feat.as_u64() == Some(f as u64) {
                            relevant += 1;
                        }
                    }
                }
                if total == 0 {
                    0.
                } else {
                    relevant as f64 / total as f64
                }
            };
            let f = (0..4)
                .max_by_key(|&f| records.iter().filter(|t| dependence(t, f) >= 0.5).count())
                .unwrap();
            let expected: Vec<_> = records
                .iter()
                .filter(|t| dependence(t, f) < 0.5)
                .cloned()
                .collect();
            let removed = records.len() - expected.len();
            assert!(removed > 0, "fixture must exercise real pruning");
            assert_eq!(restored.prune_trees(&[f], 0.5), removed);
            assert_eq!(
                restored
                    .trees
                    .iter()
                    .map(|t| serde_json::to_value(t).unwrap())
                    .collect::<Vec<_>>(),
                expected
            );
            verify_interfaces(&restored, q);
            // Roundtrip after pruning and then refit on changed feature
            // distributions: no obsolete bin map, pruned trees or history.
            restored = serde_json::from_str(&serde_json::to_string(&restored).unwrap()).unwrap();
            verify_interfaces(&restored, q);
            let (new_x, new_y) = fixture(900, 117);
            let new_x = new_x.mapv(|t| t * 1.3 + 0.41);
            let mut fresh = setup(bins);
            fresh.fit(new_x.view(), new_y.view(), None, false).unwrap();
            restored
                .fit(new_x.view(), new_y.view(), None, false)
                .unwrap();
            assert_eq!(
                serde_json::to_string(&restored).unwrap(),
                serde_json::to_string(&fresh).unwrap()
            );
            assert_eq!(
                restored.predict_proba(q).unwrap(),
                fresh.predict_proba(q).unwrap()
            );
            println!("phase83 bins={bins} removed {removed} of {} genuine trees; all inference paths and refit exact",records.len());
        }
    }
}

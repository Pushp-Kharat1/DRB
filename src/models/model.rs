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

// StdRng's StandardUniform<f64> consumes a u64 and uses its high 53 bits.
// Fill an exact number of u64 words at a time, compare the integer mantissas
// to ceil(p * 2^53), and preserve the same RNG stream and sorted row order.
// Explicit regression tests compare against rand::random::<f64>(), including
// odd u32 offsets, tails, endpoint probabilities and subsequent RNG state.
fn sample_rows_batched(rng: &mut StdRng, n: usize, p: f64, out: &mut Vec<usize>) {
    let cutoff = (p * ((1u64 << 53) as f64)).ceil() as u64;
    let mut scratch = [0u64; 1024];
    out.clear();
    let mut offset = 0;
    while offset < n {
        let len = (n - offset).min(scratch.len());
        rng.fill(&mut scratch[..len]);
        for (i, &bits) in scratch[..len].iter().enumerate() {
            if bits >> 11 < cutoff {
                out.push(offset + i);
            }
        }
        offset += len;
    }
}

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
            y_val
                .as_slice()
                .ok_or("validation labels must be contiguous")?;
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

        // boosting iterations
        for iteration in 0..self.n_estimators {
            // stochastic gradient boosting - subsample rows
            let t_sub = profile_start();
            let sample_size = (self.subsample * n_samples as f64) as usize;
            if sample_size < n_samples {
                // Same sorted Bernoulli sample and exact seeded RNG stream.
                sample_rows_batched(&mut rng, n_samples, self.subsample, &mut sample_indices);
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
                    // Gradients have vanished - continuing would waste time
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
                if (iteration + 1) % 20 == 0 || iteration == 0 {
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

                    if verbose && ((iteration + 1) % 20 == 0 || iteration == 0) {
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
                        break;
                    }
                }
            } else {
                self.best_iteration = iteration;
            }

            self.trees.push(tree);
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

        let histogram_builder = self.histogram_builder.as_ref().unwrap();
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

        let histogram_builder = self.histogram_builder.as_ref().unwrap();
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
        if !self.fitted {
            return Err("Model not fitted".to_string());
        }

        let histogram_builder = self.histogram_builder.as_ref().unwrap();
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
mod batched_sample_tests {
    use super::*;
    #[test]
    fn bulk_sampling_preserves_exact_draws_and_rng_state() {
        for seed in [0, 42, 99, u64::MAX] {
            for offset in 0..3 {
                for n in [0, 1, 2, 7, 8, 1023, 1024, 1025, 4099] {
                    for p in [
                        f64::NAN,
                        -0.1,
                        0.0,
                        f64::from_bits(1),
                        1.0 / (1u64 << 53) as f64,
                        0.2,
                        0.8,
                        0.9999999999999999,
                        1.0,
                    ] {
                        let mut a = StdRng::seed_from_u64(seed);
                        let mut b = StdRng::seed_from_u64(seed);
                        for _ in 0..offset {
                            assert_eq!(a.random::<u32>(), b.random::<u32>());
                        }
                        let expect: Vec<usize> = (0..n).filter(|_| a.random::<f64>() < p).collect();
                        let mut actual = Vec::with_capacity(n);
                        sample_rows_batched(&mut b, n, p, &mut actual);
                        assert_eq!(expect, actual, "seed {seed} offset {offset} n {n} p {p}");
                        for _ in 0..4 {
                            assert_eq!(a.random::<u64>(), b.random::<u64>());
                        }
                        let mut fa: Vec<usize> = (0..23).collect();
                        let mut fb = fa.clone();
                        fa.shuffle(&mut a);
                        fb.shuffle(&mut b);
                        assert_eq!(fa, fb);
                    }
                }
            }
        }
    }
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

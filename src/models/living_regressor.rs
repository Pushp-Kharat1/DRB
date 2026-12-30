// Adaptive regression with drift detection and metamorphosis
// Regression equivalent of AdversarialLivingBooster

use crate::constants::*;
use crate::metabolism::FeatureMetabolism;
use crate::optimized_data::TransposedData;
use crate::regression::calculate_rmse;
use crate::regression::PKBoostRegressor;
use crate::tree::{OptimizedTreeShannon, TreeParams};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SystemState {
    Normal,
    Alert { checks_in_alert: usize },
    Metamorphosis,
}

pub struct RegressionVulnerability {
    pub error: f64,
    pub sample_idx: usize,
}

#[derive(Debug)]
pub struct DriftDiagnostics {
    pub error_entropy: f64,
    pub feature_entropy: Vec<f64>,
    pub drift_type: DriftType,
    pub residual_autocorrelation: f64,
    pub heteroscedasticity_score: f64,
}

#[derive(Debug, Clone, Copy)]
pub enum DriftType {
    Systemic,
    Localized,
    FeatureShift,
}

pub struct AdaptiveRegressor {
    primary: PKBoostRegressor,
    metabolism: FeatureMetabolism,
    state: SystemState,
    alert_trigger_threshold: usize,
    metamorphosis_trigger_threshold: usize,
    vulnerability_alert_threshold: f64,
    baseline_rmse: f64,
    consecutive_vulnerable_checks: usize,
    observations_count: usize,
    metamorphosis_count: usize,
    recent_x: VecDeque<Vec<f64>>, // Keep as Vec for streaming buffer
    recent_y: VecDeque<f64>,
    buffer_size: usize,
    metamorphosis_cooldown: usize,
    iterations_since_metamorphosis: usize,
    recent_rmse: VecDeque<f64>,
    recent_vulnerabilities: VecDeque<RegressionVulnerability>,
    vulnerability_ema: f64,
    ema_alpha: f64,
}

impl AdaptiveRegressor {
    /// Create new AdaptiveRegressor from ArrayView2 (zero-copy from Python)
    pub fn new(x_train: ArrayView2<'_, f64>, y_train: ArrayView1<'_, f64>) -> Self {
        let n_features = x_train.ncols();
        let n_samples = x_train.nrows();

        let (alert_thresh, meta_thresh) = if n_samples < 50_000 {
            (1, 2)
        } else if n_samples < 200_000 {
            (2, 3)
        } else {
            (3, 5)
        };

        let buffer_sz = if n_samples < 50_000 { 10000 } else { 15000 };
        let cooldown = if n_samples < 50_000 { 1000 } else { 5000 };

        println!("Adaptive regressor configuration");
        println!("Dataset: {} samples, {} features", n_samples, n_features);
        println!("Alert trigger: {} checks", alert_thresh);
        println!("Metamorphosis trigger: {} checks", meta_thresh);
        println!("Buffer size: {} samples", buffer_sz);
        println!("Cooldown: {} observations", cooldown);

        Self {
            primary: PKBoostRegressor::auto(x_train, y_train),
            metabolism: FeatureMetabolism::new(n_features),
            state: SystemState::Normal,
            alert_trigger_threshold: alert_thresh,
            metamorphosis_trigger_threshold: meta_thresh,
            vulnerability_alert_threshold: 0.5,
            baseline_rmse: 0.0,
            consecutive_vulnerable_checks: 0,
            observations_count: 0,
            metamorphosis_count: 0,
            recent_x: VecDeque::with_capacity(buffer_sz),
            recent_y: VecDeque::with_capacity(buffer_sz),
            buffer_size: buffer_sz,
            metamorphosis_cooldown: cooldown,
            iterations_since_metamorphosis: 0,
            recent_rmse: VecDeque::with_capacity(5),
            recent_vulnerabilities: VecDeque::with_capacity(5000),
            vulnerability_ema: 0.0,
            ema_alpha: VULNERABILITY_EMA_ALPHA,
        }
    }

    /// Initial training with ArrayView2 (zero-copy from Python)
    pub fn fit_initial(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, f64>,
        eval_set: Option<(ArrayView2<'_, f64>, ArrayView1<'_, f64>)>,
        verbose: bool,
    ) -> Result<(), String> {
        if verbose {
            println!("Initial training: adaptive regressor");
        }
        // Build the replacement locally. A supported fit can train but fail the
        // legacy learning-quality guard; do not destroy the committed model.
        let mut candidate = PKBoostRegressor::new();
        candidate.n_estimators = self.primary.n_estimators;
        candidate.learning_rate = self.primary.learning_rate;
        candidate.max_depth = self.primary.max_depth;
        candidate.min_samples_split = self.primary.min_samples_split;
        candidate.min_child_weight = self.primary.min_child_weight;
        candidate.reg_lambda = self.primary.reg_lambda;
        candidate.gamma = self.primary.gamma;
        candidate.subsample = self.primary.subsample;
        candidate.colsample_bytree = self.primary.colsample_bytree;
        candidate.random_seed = self.primary.random_seed;
        candidate.early_stopping_rounds = self.primary.early_stopping_rounds;
        candidate.histogram_bins = self.primary.histogram_bins;
        candidate.loss_type = self.primary.loss_type;
        candidate.huber_loss = self.primary.huber_loss.clone();
        candidate.fit(x, y, eval_set, verbose)?;

        // Validate model learned
        let train_preds = candidate.predict(x)?;
        let train_preds_slice = train_preds.as_slice().unwrap();
        let y_slice = y.as_slice().ok_or("y must be contiguous")?;
        let train_rmse = calculate_rmse(y_slice, train_preds_slice);
        let y_mean = y_slice.iter().sum::<f64>() / y_slice.len() as f64;
        let y_std = (y_slice.iter().map(|yi| (yi - y_mean).powi(2)).sum::<f64>()
            / y_slice.len() as f64)
            .sqrt();

        if train_rmse > y_std * 0.95 || !train_rmse.is_finite() {
            return Err(format!(
                "Model failed to learn! RMSE: {:.4}, Baseline: {:.4}",
                train_rmse, y_std
            ));
        }

        let baseline_rmse = if let Some((x_val, y_val)) = eval_set {
            let val_preds = candidate.predict(x_val)?;
            let val_preds_slice = val_preds.as_slice().unwrap();
            let y_val_slice = y_val.as_slice().unwrap();
            let mut baseline_rmse = calculate_rmse(y_val_slice, val_preds_slice);

            if baseline_rmse < 0.001 || !baseline_rmse.is_finite() {
                let val_mean = y_val_slice.iter().sum::<f64>() / y_val_slice.len() as f64;
                baseline_rmse = (y_val_slice
                    .iter()
                    .map(|y| (y - val_mean).powi(2))
                    .sum::<f64>()
                    / y_val_slice.len() as f64)
                    .sqrt();
                if verbose {
                    println!(
                        "Invalid baseline; using target standard deviation: {:.4}",
                        baseline_rmse
                    );
                }
            }

            if verbose {
                println!(
                    "Train RMSE: {:.4}, Baseline: {:.4}",
                    train_rmse, baseline_rmse
                );
                println!("Vulnerability threshold: {:.4}", baseline_rmse * 1.5);
            }
            baseline_rmse
        } else {
            train_rmse
        };

        // Commit only after fitting and learning-quality/validation scoring.
        self.primary = candidate;
        self.baseline_rmse = baseline_rmse;
        self.vulnerability_alert_threshold = baseline_rmse * 1.5;
        // Begin a new monitor epoch only after successful explicit refit.
        self.state = SystemState::Normal;
        self.consecutive_vulnerable_checks = 0;
        self.observations_count = 0;
        self.iterations_since_metamorphosis = 0;
        self.metamorphosis_count = 0;
        self.recent_x.clear();
        self.recent_y.clear();
        self.recent_rmse.clear();
        self.recent_vulnerabilities.clear();
        self.vulnerability_ema = 0.0;
        self.metabolism = FeatureMetabolism::new(x.ncols());

        if verbose {
            println!("Initial training complete. Model ready for streaming.");
        }
        Ok(())
    }

    /// Process streaming batch with ArrayView2 (zero-copy from Python)
    pub fn observe_batch(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, f64>,
        verbose: bool,
    ) -> Result<(), String> {
        let n_samples = x.nrows();
        let y_slice = y.as_slice().ok_or("y must be contiguous")?;

        if y_slice.len() != n_samples {
            return Err("target row count differs from input".into());
        }
        self.observations_count += n_samples;
        self.iterations_since_metamorphosis += n_samples;

        // Maintain buffer
        for (i, &target) in y_slice.iter().enumerate() {
            if self.recent_x.len() >= self.buffer_size {
                self.recent_x.pop_front();
                self.recent_y.pop_front();
            }
            self.recent_x.push_back(x.row(i).to_vec());
            self.recent_y.push_back(target);
        }

        let preds = self.primary.predict(x)?;
        let preds_slice = preds.as_slice().unwrap();
        let batch_rmse = calculate_rmse(y_slice, preds_slice);
        self.recent_rmse.push_back(batch_rmse);
        if self.recent_rmse.len() > 5 {
            self.recent_rmse.pop_front();
        }

        // Track vulnerabilities
        for (i, (&pred, &true_y)) in preds_slice.iter().zip(y_slice.iter()).enumerate() {
            let error = (pred - true_y).abs();
            if error > self.baseline_rmse {
                let vuln = RegressionVulnerability {
                    error,
                    sample_idx: i,
                };
                if self.recent_vulnerabilities.len() >= 5000 {
                    self.recent_vulnerabilities.pop_front();
                }
                self.recent_vulnerabilities.push_back(vuln);
                self.vulnerability_ema =
                    self.ema_alpha * error + (1.0 - self.ema_alpha) * self.vulnerability_ema;
            }
        }

        let usage = self.primary.get_feature_usage();
        self.metabolism.update(&usage, self.observations_count);

        if self.iterations_since_metamorphosis > self.metamorphosis_cooldown {
            self.update_state(verbose);
        }

        if let SystemState::Metamorphosis = self.state {
            if verbose {
                println!(
                    "Metamorphosis triggered at observation {}",
                    self.observations_count
                );
            }
            self.execute_metamorphosis(verbose)?;
            self.iterations_since_metamorphosis = 0;
        }

        if verbose && self.observations_count % 5000 < n_samples {
            println!(
                "Status @ {}: RMSE: {:.4}, State: {:?}, Vuln: {:.4}",
                self.observations_count, batch_rmse, self.state, self.vulnerability_ema
            );
        }

        Ok(())
    }

    fn calculate_weighted_rmse(&self) -> Option<f64> {
        if self.recent_rmse.len() < 3 {
            return None;
        }
        let weights = [RMSE_WEIGHT_RECENT, RMSE_WEIGHT_MIDDLE, RMSE_WEIGHT_OLDEST];
        let weighted_sum: f64 = self
            .recent_rmse
            .iter()
            .rev()
            .zip(weights.iter())
            .map(|(r, w)| r * w)
            .sum();
        Some(weighted_sum / (RMSE_WEIGHT_RECENT + RMSE_WEIGHT_MIDDLE + RMSE_WEIGHT_OLDEST))
    }

    fn update_state(&mut self, verbose: bool) {
        let weighted_rmse = match self.calculate_weighted_rmse() {
            Some(r) => r,
            None => return,
        };

        let degradation = (weighted_rmse - self.baseline_rmse) / self.baseline_rmse;

        let adaptive_threshold =
            if self.vulnerability_ema > self.baseline_rmse * NOISE_DETECTION_MULTIPLIER {
                BASE_DEGRADATION_THRESHOLD * NOISY_DATA_THRESHOLD_MULTIPLIER
            } else {
                BASE_DEGRADATION_THRESHOLD
            };

        let is_vulnerable = degradation > adaptive_threshold
            || self.vulnerability_ema > self.vulnerability_alert_threshold;

        match self.state {
            SystemState::Normal => {
                if is_vulnerable {
                    self.consecutive_vulnerable_checks += 1;
                    if self.consecutive_vulnerable_checks >= self.alert_trigger_threshold {
                        if verbose {
                            println!(
                                "Alert: RMSE degradation {:.1}% (threshold: {:.1}%)",
                                degradation * 100.0,
                                adaptive_threshold * 100.0
                            );
                        }
                        self.state = SystemState::Alert { checks_in_alert: 1 };
                    }
                } else {
                    self.consecutive_vulnerable_checks = 0;
                }
            }
            SystemState::Alert { checks_in_alert } => {
                if is_vulnerable {
                    if checks_in_alert + 1 >= self.metamorphosis_trigger_threshold {
                        if verbose {
                            println!("Metamorphosis: persistent degradation");
                        }
                        self.state = SystemState::Metamorphosis;
                    } else {
                        self.state = SystemState::Alert {
                            checks_in_alert: checks_in_alert + 1,
                        };
                    }
                } else {
                    if verbose {
                        println!("System returned to normal");
                    }
                    self.consecutive_vulnerable_checks = 0;
                    self.state = SystemState::Normal;
                }
            }
            SystemState::Metamorphosis => {}
        }
    }

    fn calculate_residual_autocorrelation(&self, errors: &[f64]) -> f64 {
        if errors.len() < 2 {
            return 0.0;
        }
        let mean = errors.iter().sum::<f64>() / errors.len() as f64;
        let mut numerator = 0.0;
        let mut denominator = 0.0;

        for i in 0..errors.len() - 1 {
            numerator += (errors[i] - mean) * (errors[i + 1] - mean);
        }
        for &e in errors {
            denominator += (e - mean).powi(2);
        }

        if denominator < EPSILON {
            0.0
        } else {
            numerator / denominator
        }
    }

    fn calculate_heteroscedasticity(&self, predictions: &[f64], errors: &[f64]) -> f64 {
        if predictions.len() < 10 {
            return 0.0;
        }

        let n_bins = 10.min(predictions.len() / 10);
        let mut pred_sorted: Vec<(f64, f64)> = predictions
            .iter()
            .zip(errors.iter())
            .map(|(&p, &e)| (p, e.abs()))
            .collect();
        pred_sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        let chunk_size = pred_sorted.len() / n_bins;
        let mut bin_vars = Vec::new();

        for chunk in pred_sorted.chunks(chunk_size) {
            let chunk_errors: Vec<f64> = chunk.iter().map(|(_, e)| *e).collect();
            let mean = chunk_errors.iter().sum::<f64>() / chunk_errors.len() as f64;
            let var = chunk_errors.iter().map(|e| (e - mean).powi(2)).sum::<f64>()
                / chunk_errors.len() as f64;
            bin_vars.push(var);
        }

        if bin_vars.is_empty() {
            return 0.0;
        }
        let mean_var = bin_vars.iter().sum::<f64>() / bin_vars.len() as f64;
        bin_vars
            .iter()
            .map(|v| (v - mean_var).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    fn calculate_error_entropy(&self, errors: &[f64]) -> f64 {
        if errors.is_empty() {
            return 0.0;
        }

        let mut sorted_errors: Vec<f64> = errors
            .iter()
            .copied()
            .filter(|e| e.is_finite() && *e >= 0.0)
            .collect();

        if sorted_errors.is_empty() {
            return 0.0;
        }
        sorted_errors.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let n_bins = 10.min(sorted_errors.len());
        let mut bins = vec![0; n_bins];
        let max_error = sorted_errors.last().unwrap() + EPSILON;

        for &err in &sorted_errors {
            let bin_idx = ((err / max_error) * n_bins as f64)
                .floor()
                .min((n_bins - 1) as f64) as usize;
            bins[bin_idx] += 1;
        }

        let total = sorted_errors.len() as f64;
        let entropy: f64 = bins
            .iter()
            .filter(|&&count| count > 0)
            .map(|&count| {
                let p = count as f64 / total;
                -p * p.log2()
            })
            .sum();

        entropy.max(0.0)
    }

    fn diagnose_drift(&self) -> DriftDiagnostics {
        let val_size = 2000.min(self.recent_x.len());
        let val_x: Vec<Vec<f64>> = self.recent_x.iter().rev().take(val_size).cloned().collect();
        let val_y: Vec<f64> = self.recent_y.iter().rev().take(val_size).cloned().collect();

        let val_x_arr = vec_to_array2(&val_x);
        let preds = self.primary.predict(val_x_arr.view()).unwrap_or_default();
        let preds_slice = preds.as_slice().unwrap_or(&[]);
        let errors: Vec<f64> = preds_slice
            .iter()
            .zip(val_y.iter())
            .map(|(p, y)| (p - y).abs())
            .collect();

        let error_entropy = self.calculate_error_entropy(&errors);

        let n_features = val_x.first().map_or(0, |row| row.len());
        let mut feature_entropy = Vec::new();

        for feat_idx in 0..n_features {
            let feat_vals: Vec<f64> = val_x.iter().map(|row| row[feat_idx]).collect();
            let feat_ent = self.calculate_error_entropy(&feat_vals);
            feature_entropy.push(feat_ent);
        }

        let drift_type = if error_entropy > SYSTEMIC_DRIFT_ENTROPY {
            DriftType::Systemic
        } else if error_entropy < LOCALIZED_DRIFT_ENTROPY {
            DriftType::Localized
        } else {
            DriftType::FeatureShift
        };

        let residual_autocorrelation = self.calculate_residual_autocorrelation(&errors);
        let heteroscedasticity_score = self.calculate_heteroscedasticity(preds_slice, &errors);

        DriftDiagnostics {
            error_entropy,
            feature_entropy,
            drift_type,
            residual_autocorrelation,
            heteroscedasticity_score,
        }
    }

    // The legacy batch API has no authoritative event IDs, timestamps or label
    // availability. It cannot produce an eligible independent acceptance cohort.
    // Monitor-only: keep the entire incumbent intact until the reviewed
    // prospective experimental gate is qualified for publication.
    fn execute_metamorphosis(&mut self, verbose: bool) -> Result<(), String> {
        if verbose {
            println!("Adaptation deferred: independent prospective evidence required");
        }
        self.state = SystemState::Normal;
        self.consecutive_vulnerable_checks = 0;
        Ok(())
    }

    #[allow(dead_code)] // Preserve the isolated incremental arithmetic witnesses.
    fn add_incremental_trees(
        &mut self,
        n_trees: usize,
        lr_multiplier: f64,
        verbose: bool,
    ) -> Result<usize, String> {
        let buffer_x_vec: Vec<Vec<f64>> = self.recent_x.iter().cloned().collect();
        let buffer_y: Vec<f64> = self.recent_y.iter().cloned().collect();

        if buffer_x_vec.len() < 1000 {
            return Err(format!(
                "Insufficient buffer: {} samples",
                buffer_x_vec.len()
            ));
        }

        let buffer_x = vec_to_array2(&buffer_x_vec);
        let n_samples = buffer_x.nrows();
        let n_features = buffer_x.ncols();

        // Initialize from exactly the ensemble we will deploy. In particular,
        // Poisson gradients consume the log margin, not the exp-linked response.
        let mut raw_preds = self.primary.predict_raw(buffer_x.view())?.to_vec();
        if raw_preds.iter().any(|p| !p.is_finite()) {
            return Err("Non-finite incumbent raw margin".into());
        }

        let hb = self.primary.histogram_builder.as_ref().unwrap();
        let x_proc = hb.transform(buffer_x.view());
        let transposed = TransposedData::from_binned(x_proc);

        let feature_indices: Vec<usize> = (0..n_features).collect();
        let sample_indices: Vec<usize> = (0..n_samples).collect();

        let params = TreeParams {
            min_samples_split: self.primary.min_samples_split,
            min_child_weight: self.primary.min_child_weight,
            reg_lambda: self.primary.reg_lambda * 5.0,
            gamma: self.primary.gamma * 2.0,
            mi_weight: 0.3,
            n_bins_per_feature: feature_indices
                .iter()
                .map(|&i| hb.n_bins_per_feature[i])
                .collect(),
            feature_elimination_threshold: 0.01,
            #[cfg(feature = "restricted")]
            release: false,
        };

        let ensemble_lr = self.primary.learning_rate;
        let adaptive_lr = (ensemble_lr * lr_multiplier).min(0.05);
        let leaf_scale = adaptive_lr / ensemble_lr;
        if !ensemble_lr.is_finite()
            || ensemble_lr <= 0.0
            || !lr_multiplier.is_finite()
            || lr_multiplier <= 0.0
            || !leaf_scale.is_finite()
            || leaf_scale <= 0.0
        {
            return Err("Invalid adaptive learning rate".into());
        }
        let mut trees_added = 0;

        for tree_idx in 0..n_trees {
            let (mut grad, hess) = self.primary.get_gradient_hessian(&buffer_y, &raw_preds);
            if grad.iter().chain(hess.iter()).any(|p| !p.is_finite()) {
                return Err("Non-finite incremental gradient or Hessian".into());
            }

            let grad_norm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
            if !grad_norm.is_finite() {
                return Err("Non-finite gradient norm".into());
            }
            if grad_norm > GRADIENT_CRITICAL_THRESHOLD {
                let scale = GRADIENT_CRITICAL_THRESHOLD / grad_norm;
                grad = grad.iter().map(|&g| g * scale).collect();
            }

            if grad_norm > GRADIENT_CRITICAL_THRESHOLD * 5.0 {
                if verbose {
                    println!("Stopping early: gradients too large");
                }
                break;
            }

            let mut tree = OptimizedTreeShannon::new(self.primary.max_depth);
            tree.fit_optimized(
                &transposed,
                &buffer_y,
                &grad,
                &hess,
                &sample_indices,
                &feature_indices,
                &params,
            );

            // Store the scaled leaf values, then update training margins using
            // the *same operation and tree* as deployed inference.
            tree.scale_leaf_values(leaf_scale);
            let tree_preds: Vec<f64> = (0..n_samples)
                .into_par_iter()
                .map(|i| tree.predict_from_transposed(&transposed, i))
                .collect();

            for (i, &tp) in tree_preds.iter().enumerate() {
                raw_preds[i] += ensemble_lr * tp;
                if !raw_preds[i].is_finite() {
                    return Err("Non-finite updated raw margin".into());
                }
            }

            self.primary.trees.push(tree);
            trees_added += 1;

            if verbose && (tree_idx + 1) % 5 == 0 {
                println!("    - Added tree {}/{}", tree_idx + 1, n_trees);
            }
        }

        Ok(trees_added)
    }

    /// Predict from ArrayView2 (zero-copy from Python)
    pub fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>, String> {
        self.primary.predict(x)
    }

    pub fn get_state(&self) -> SystemState {
        self.state
    }

    pub fn get_metamorphosis_count(&self) -> usize {
        self.metamorphosis_count
    }

    pub fn get_vulnerability_score(&self) -> f64 {
        self.vulnerability_ema
    }

    pub fn predict_with_uncertainty(
        &self,
        x: ArrayView2<'_, f64>,
    ) -> Result<(Array1<f64>, Array1<f64>), String> {
        self.primary.predict_with_uncertainty(x)
    }
}

/// Helper to convert Vec<Vec<f64>> to Array2 (for internal buffer operations)
fn vec_to_array2(rows: &[Vec<f64>]) -> Array2<f64> {
    if rows.is_empty() {
        return Array2::zeros((0, 0));
    }
    let n_rows = rows.len();
    let n_cols = rows[0].len();
    let mut arr = Array2::zeros((n_rows, n_cols));
    for (i, row) in rows.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            arr[[i, j]] = val;
        }
    }
    arr
}

#[cfg(test)]
mod m005_legacy_abstention {
    use super::*;
    #[test]
    fn m005_failed_legacy_regressor_refit_keeps_committed_model_and_epoch() {
        let x = Array2::from_shape_fn((128, 1), |(i, _)| if i % 2 == 0 { -1. } else { 1. });
        let y = x.column(0).to_owned();
        let mut m = AdaptiveRegressor::new(x.view(), y.view());
        m.primary.n_estimators = 10;
        m.primary.max_depth = 2;
        m.primary.min_samples_split = 2;
        m.primary.subsample = 1.;
        m.primary.colsample_bytree = 1.;
        m.primary.learning_rate = 0.3;
        m.fit_initial(x.view(), y.view(), None, false).unwrap();
        m.observe_batch(x.view(), y.view(), false).unwrap();
        let before = m.predict(x.view()).unwrap();
        let n = m.primary.trees.len();
        let baseline = m.baseline_rmse;
        let observations = m.observations_count;
        let recent_y = m.recent_y.clone();
        let constant_x = Array2::zeros((128, 1));
        let err = m
            .fit_initial(constant_x.view(), y.view(), None, false)
            .unwrap_err();
        assert!(err.contains("Model failed to learn"), "{err}");
        assert_eq!(m.predict(x.view()).unwrap(), before);
        assert_eq!(m.primary.trees.len(), n);
        assert_eq!(m.baseline_rmse.to_bits(), baseline.to_bits());
        assert_eq!(m.observations_count, observations);
        assert_eq!(m.recent_y, recent_y);
    }
    #[test]
    fn timestamp_free_regressor_monitor_retains_incumbent_and_refit_resets_epoch() {
        let x = Array2::from_shape_fn((128, 1), |(i, _)| if i % 2 == 0 { -1. } else { 1. });
        let y = x.column(0).to_owned();
        let mut m = AdaptiveRegressor::new(x.view(), y.view());
        m.primary.n_estimators = 10;
        m.primary.max_depth = 2;
        m.primary.min_samples_split = 2;
        m.primary.subsample = 1.;
        m.primary.colsample_bytree = 1.;
        m.primary.learning_rate = 0.3;
        m.fit_initial(x.view(), y.view(), None, false).unwrap();
        let before = m.predict(x.view()).unwrap();
        let n = m.primary.trees.len();
        m.state = SystemState::Metamorphosis;
        m.observe_batch(x.view(), y.view(), false).unwrap();
        assert_eq!(m.get_state(), SystemState::Normal);
        assert_eq!(m.get_metamorphosis_count(), 0);
        assert_eq!(m.primary.trees.len(), n);
        assert_eq!(m.predict(x.view()).unwrap(), before);
        assert!(!m.recent_x.is_empty());
        m.fit_initial(x.view(), y.view(), None, false).unwrap();
        assert!(m.recent_x.is_empty() && m.recent_y.is_empty() && m.recent_rmse.is_empty());
        assert_eq!(m.observations_count, 0);
        assert_eq!(m.vulnerability_ema, 0.);
    }
}

#[cfg(test)]
mod phase8_ordinary_adaptation {
    use super::*;
    struct Fixture {
        x: Array2<f64>,
        y: Vec<f64>,
    }
    fn update(
        model: &mut AdaptiveRegressor,
        f: &Fixture,
        n: usize,
        rate: f64,
        verbose: bool,
    ) -> Result<usize, String> {
        model.recent_x = f.x.rows().into_iter().map(|r| r.to_vec()).collect();
        model.recent_y = f.y.iter().copied().collect();
        model.add_incremental_trees(n, rate, verbose)
    }
    fn fit_simple(
        loss: crate::regression::RegressionLossType,
        count: usize,
    ) -> (AdaptiveRegressor, Array2<f64>) {
        let x = Array2::from_shape_fn((1024, 1), |(i, _)| (i % 128) as f64);
        let y = x.column(0).mapv(|v| if v < 64.0 { 1.0 } else { 4.0 });
        let mut model = AdaptiveRegressor::new(x.view(), y.view());
        model.primary = PKBoostRegressor::new().with_loss(loss);
        model.primary.n_estimators = count;
        model.primary.learning_rate = 0.1;
        model.primary.max_depth = 2;
        model.primary.min_samples_split = 4;
        model.primary.subsample = 1.0;
        model.primary.colsample_bytree = 1.0;
        model.primary.fit(x.view(), y.view(), None, false).unwrap();
        (model, x)
    }

    #[test]
    fn phase3_adaptive_learning_rate_is_deployed() {
        use crate::regression::RegressionLossType::MSE;
        let (mut small, x) = fit_simple(MSE, 3);
        let (mut large, _) = fit_simple(MSE, 3);
        let before = small.predict(x.view()).unwrap();
        let fit = Fixture {
            x: x.clone(),
            y: before.iter().map(|v| v + 1.0).collect(),
        };
        assert_eq!(update(&mut small, &fit, 1, 0.1, false).unwrap(), 1);
        assert_eq!(update(&mut large, &fit, 1, 0.4, false).unwrap(), 1);
        let a = small.predict(x.view()).unwrap();
        let b = large.predict(x.view()).unwrap();
        assert!((a[0] - before[0]).abs() > 1e-8);
        for i in 0..a.len() {
            assert!(
                (4.0 * (a[i] - before[i]) - (b[i] - before[i])).abs() < 1e-10,
                "scale mismatch a={}, b={}, prior={}",
                a[i],
                b[i],
                before[i]
            );
        }
    }

    #[test]
    fn phase3_two_tree_update_equals_two_sequential_calls() {
        use crate::regression::RegressionLossType::MSE;
        let (mut joint, x) = fit_simple(MSE, 3);
        let (mut separate, _) = fit_simple(MSE, 3);
        let before = joint.predict(x.view()).unwrap();
        let fit = Fixture {
            x: x.clone(),
            y: before.iter().map(|v| v + 1.0).collect(),
        };
        assert_eq!(update(&mut joint, &fit, 2, 0.1, false).unwrap(), 2);
        for _ in 0..2 {
            assert_eq!(update(&mut separate, &fit, 1, 0.1, false).unwrap(), 1);
        }
        let a = joint.predict(x.view()).unwrap();
        let b = separate.predict(x.view()).unwrap();
        for (u, v) in a.iter().zip(b.iter()) {
            assert!((u - v).abs() < 1e-10, "{u}!={v}");
        }
    }

    #[test]
    fn phase3_zero_mean_drift_updates_against_incumbent() {
        use crate::regression::RegressionLossType::MSE;
        let (mut model, x) = fit_simple(MSE, 3);
        let before = model.predict(x.view()).unwrap();
        let fit = Fixture {
            x: x.clone(),
            y: vec![0.0; x.nrows()],
        };
        assert_eq!(update(&mut model, &fit, 2, 0.25, false).unwrap(), 2);
        let after = model.predict(x.view()).unwrap();
        assert!(
            after.iter().zip(before.iter()).all(|(a, b)| a < b),
            "zero response mean still has nonzero incumbent residual: {} -> {}",
            before[0],
            after[0]
        );
    }

    #[test]
    fn phase3_poisson_adaptation_uses_raw_margin() {
        use crate::regression::RegressionLossType::Poisson;
        let (mut m, x) = fit_simple(Poisson, 1);
        let before = m.predict(x.view()).unwrap();
        // An upward shift of response target must generate a positive Newton step.
        // Original code passes linked prediction to exp(), yielding the wrong sign.
        let fit = Fixture {
            x: x.clone(),
            y: before.iter().map(|v| v + 1.0).collect(),
        };
        let count = update(&mut m, &fit, 1, 0.25, false).unwrap();
        assert_eq!(count, 1, "ordinary positive residual must add a tree");
        let after = m.predict(x.view()).unwrap();
        assert!(
            after.iter().zip(before.iter()).all(|(a, b)| a > b),
            "expected upward update, got {} -> {}",
            before[0],
            after[0]
        );
    }

    #[test]
    fn phase8_physical_prune_cap_preserves_order() {
        use crate::regression::RegressionLossType::MSE;
        for cap in [0usize, 1, 3] {
            let (mut m, _) = fit_simple(MSE, 10);
            let before: Vec<_> = m
                .primary
                .trees
                .iter()
                .map(|t| serde_json::to_string(t).unwrap())
                .collect();
            assert!(m
                .primary
                .trees
                .iter()
                .all(|t| t.feature_dependency_score(&[0]) > 0.95));
            let removed = m.primary.prune_trees_capped(&[0], 0.95, cap);
            assert_eq!(removed, cap);
            let after: Vec<_> = m
                .primary
                .trees
                .iter()
                .map(|t| serde_json::to_string(t).unwrap())
                .collect();
            assert_eq!(after, before[cap..]);
        }
    }
}

#[cfg(test)]
mod phase81_cross_patch_adaptive_arithmetic {
    use super::*;

    #[test]
    fn phase81_post_prune_adaptive_raw_and_response_reference() {
        use crate::regression::RegressionLossType;
        // Only ordinary private arithmetic helper (no observation, diagnosis, automatic gate,
        // promotion, or deployment); analytic constant Newton leaf update after capped prune.
        let x = Array2::from_shape_fn((1024, 1), |(i, _)| (i % 64) as f64 / 4.0);
        let y = Array1::from_shape_fn(1024, |i| if i % 64 < 32 { 2.0 } else { 3.0 });
        for loss in [RegressionLossType::MSE, RegressionLossType::Poisson] {
            let mut model = AdaptiveRegressor::new(x.view(), y.view());
            model.primary = PKBoostRegressor::new().with_loss(loss);
            model.primary.n_estimators = 4;
            model.primary.max_depth = 2;
            model.primary.min_samples_split = 4;
            model.primary.learning_rate = 0.12;
            model.primary.reg_lambda = 0.8;
            model.primary.subsample = 1.0;
            model.primary.colsample_bytree = 1.0;
            model.primary.histogram_bins = 11;
            model.primary.fit(x.view(), y.view(), None, false).unwrap();
            let original: Vec<String> = model
                .primary
                .trees
                .iter()
                .map(|t| serde_json::to_string(t).unwrap())
                .collect();
            let before_count = model.primary.trees.len();
            assert_eq!(model.primary.prune_trees_capped(&[0], 0.9, 1), 1);
            let survivors: Vec<String> = model
                .primary
                .trees
                .iter()
                .map(|t| serde_json::to_string(t).unwrap())
                .collect();
            assert_eq!(survivors, original[1..]);
            let raw = model.primary.predict_raw(x.view()).unwrap();
            let mut expected = raw.to_vec();
            // Retain genuine components through serde before trying independent update.
            let hb = model.primary.histogram_builder.take().unwrap();
            model.primary.histogram_builder =
                Some(serde_json::from_str(&serde_json::to_string(&hb).unwrap()).unwrap());
            model.primary.trees =
                serde_json::from_str(&serde_json::to_string(&model.primary.trees).unwrap())
                    .unwrap();
            assert_eq!(raw, model.primary.predict_raw(x.view()).unwrap());
            let targets: Vec<f64> = expected
                .iter()
                .map(|r| {
                    let response = if matches!(loss, RegressionLossType::Poisson) {
                        r.exp()
                    } else {
                        *r
                    };
                    response + 0.125
                })
                .collect();
            // min_samples_split exceeds count so every incremental tree is a single Newton leaf.
            model.primary.min_samples_split = 2048;
            model.recent_x = x.rows().into_iter().map(|r| r.to_vec()).collect();
            model.recent_y = targets.iter().copied().collect();
            // learning-rate multiplier clips at .05 for second step, does not clip first.
            for (mult, lr) in [(0.25, 0.03), (0.75, 0.05)] {
                let mut g = 0.;
                let mut h = 0.;
                for (&r, &target) in expected.iter().zip(&targets) {
                    let response = if matches!(loss, RegressionLossType::Poisson) {
                        r.exp()
                    } else {
                        r
                    };
                    g += response - target;
                    h += if matches!(loss, RegressionLossType::Poisson) {
                        response
                    } else {
                        1.
                    };
                }
                // Uses documented adaptive lambda=5*static lambda, no gradient clipping in this fixture.
                let step = lr * (-g / (h + 4.0));
                assert!(step > 0.0);
                for r in &mut expected {
                    *r += step;
                }
                assert_eq!(model.add_incremental_trees(1, mult, false).unwrap(), 1);
                let again = model.primary.predict_raw(x.view()).unwrap();
                for (a, b) in again.iter().zip(&expected) {
                    assert!((a - b).abs() < 1e-11, "raw: {a} != {b}");
                }
                let response = model.predict(x.view()).unwrap();
                let (p, _) = model.predict_with_uncertainty(x.view()).unwrap();
                assert_eq!(response, p);
                for (&a, &r) in response.iter().zip(&expected) {
                    let wanted = if matches!(loss, RegressionLossType::Poisson) {
                        r.exp()
                    } else {
                        r
                    };
                    assert!((a - wanted).abs() < 1e-10, "response: {a} != {wanted}");
                }
            }
            assert_eq!(model.primary.trees.len(), before_count - 1 + 2);
            let prefix: Vec<String> = model
                .primary
                .trees
                .iter()
                .take(before_count - 1)
                .map(|t| serde_json::to_string(t).unwrap())
                .collect();
            assert_eq!(prefix, survivors);
        }
    }
}

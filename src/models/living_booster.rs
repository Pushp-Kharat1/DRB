// This is the main "living" model that can adapt to data drift in real-time
// The idea is to detect when the model starts failing and trigger a metamorphosis
// to prune bad trees and grow new ones on recent data

use crate::adversarial::{AdversarialEnsemble, Vulnerability};
use crate::constants::METAMORPHOSIS_PERFORMANCE_THRESHOLD;
use crate::metabolism::FeatureMetabolism;
use crate::metrics::calculate_pr_auc;
use crate::model::OptimizedPKBoostShannon;
use crate::optimized_data::TransposedData;
use crate::rollback::{self, Window};
use crate::tree::{OptimizedTreeShannon, TreeParams};
use ndarray::{Array1, ArrayView1, ArrayView2};
use rayon::prelude::*;
use std::collections::VecDeque;

// State machine for the model - tracks if we're doing ok or need to adapt
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SystemState {
    Normal,                           // everything's fine
    Alert { checks_in_alert: usize }, // performance is degrading
    Metamorphosis,                    // time to rebuild parts of the model
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MetamorphosisStrategy {
    Conservative,
    DataAware,
    FeatureAware,
}

pub struct DriftAnalyzer {
    feature_volatility: Vec<f64>,
    minority_class_error_rate: f64,
}

impl DriftAnalyzer {
    pub fn new(n_features: usize) -> Self {
        Self {
            feature_volatility: vec![0.0; n_features],
            minority_class_error_rate: 0.0,
        }
    }

    pub fn update(
        &mut self,
        recent_x: &VecDeque<Vec<f64>>,
        recent_y: &VecDeque<f64>,
        vulnerabilities: &VecDeque<Vulnerability>,
    ) {
        if recent_x.is_empty() {
            return;
        }

        let mut minority_errors = 0;
        let mut minority_total = 0;
        for (i, &true_y) in recent_y.iter().enumerate() {
            if true_y > 0.5 {
                minority_total += 1;
                for vuln in vulnerabilities.iter().take(1000) {
                    if vuln.sample_idx == i && vuln.error > 0.3 {
                        minority_errors += 1;
                        break;
                    }
                }
            }
        }
        self.minority_class_error_rate = if minority_total > 0 {
            minority_errors as f64 / minority_total as f64
        } else {
            0.0
        };

        let n_features = recent_x.get(0).map(|r| r.len()).unwrap_or(0);
        for feat_idx in 0..n_features {
            let mut vals: Vec<f64> = recent_x
                .iter()
                .filter_map(|row| row.get(feat_idx).copied().filter(|v| !v.is_nan()))
                .collect();
            if vals.is_empty() {
                continue;
            }
            vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let median = vals[vals.len() / 2];
            let variance: f64 =
                vals.iter().map(|v| (v - median).powi(2)).sum::<f64>() / vals.len() as f64;
            self.feature_volatility[feat_idx] = variance.sqrt();
        }
    }

    pub fn select_strategy(&self) -> MetamorphosisStrategy {
        let avg_volatility = self.feature_volatility.iter().sum::<f64>()
            / self.feature_volatility.len().max(1) as f64;
        let corruption_score =
            ((avg_volatility / 10.0).min(1.0) * self.minority_class_error_rate * 2.0).min(1.0);
        let concept_drift_score = if avg_volatility < 3.0 && self.minority_class_error_rate > 0.3 {
            0.8
        } else {
            0.0
        };

        if corruption_score > 0.6 && corruption_score > concept_drift_score {
            MetamorphosisStrategy::FeatureAware
        } else if concept_drift_score > 0.7 {
            MetamorphosisStrategy::DataAware
        } else {
            MetamorphosisStrategy::Conservative
        }
    }
}

pub struct AdversarialLivingBooster {
    primary: OptimizedPKBoostShannon, // main gradient boosting model
    adversary: AdversarialEnsemble,   // tracks where the model is failing
    metabolism: FeatureMetabolism,    // monitors which features are still useful
    state: SystemState,
    alert_trigger_threshold: usize,
    metamorphosis_trigger_threshold: usize,
    vulnerability_alert_threshold: f64,
    vulnerability_metamorphosis_threshold: f64,
    baseline_vulnerability: f64,
    consecutive_vulnerable_checks: usize,
    observations_count: usize,
    triggered_at: usize,
    #[cfg(test)]
    trace: rollback::Trace,
    metamorphosis_count: usize,   // how many times we've adapted
    recent_x: VecDeque<Vec<f64>>, // rolling buffer of recent samples (keep as Vec for streaming)
    recent_y: VecDeque<f64>,
    buffer_size: usize,
    metamorphosis_cooldown: usize, // dont adapt too frequently
    iterations_since_metamorphosis: usize,
    #[allow(dead_code)]
    drift_analyzer: DriftAnalyzer,
    #[allow(dead_code)]
    last_strategy: MetamorphosisStrategy,
    recent_pr_aucs: VecDeque<f64>,
    baseline_pr_auc: f64,
}

impl AdversarialLivingBooster {
    /// Create new AdversarialLivingBooster from ArrayView2 (zero-copy from Python)
    pub fn new(x_train: ArrayView2<'_, f64>, y_train: ArrayView1<'_, f64>) -> Self {
        let n_features = x_train.ncols();
        let n_samples = x_train.nrows();
        let y_slice = y_train.as_slice().unwrap();

        // figure out how imbalanced the data is - this affects everything
        let pos_ratio = y_slice.iter().sum::<f64>() / y_slice.len() as f64;
        let imbalance_level = if pos_ratio < 0.02 || pos_ratio > 0.98 {
            "extreme"
        } else if pos_ratio < 0.10 || pos_ratio > 0.90 {
            "high"
        } else if pos_ratio < 0.20 || pos_ratio > 0.80 {
            "moderate"
        } else {
            "balanced"
        };

        // Default thresholds (will be calibrated during fit_initial)
        let vuln_alert_threshold = 0.02;
        let vuln_meta_threshold = 0.03;

        // smaller datasets = be more agressive with adaptation
        let (alert_thresh, meta_thresh) = if n_samples < 50_000 {
            (1, 2) // More aggressive for testing
        } else if n_samples < 200_000 {
            (2, 3)
        } else {
            (3, 5) // larger datasets can afford to wait a bit
        };

        // keep a rolling window of recent data for retraining
        let buffer_sz = if n_samples < 50_000 {
            10000
        } else if n_samples < 200_000 {
            15000
        } else {
            20000
        };

        let cooldown = if n_samples < 50_000 {
            5000
        } else if n_samples < 200_000 {
            10000
        } else {
            15000
        };

        println!("Adaptive metamorphosis configuration");
        println!("Dataset: {} samples, {} features", n_samples, n_features);
        println!(
            "Positive ratio: {:.1}% ({})",
            pos_ratio * 100.0,
            imbalance_level
        );
        println!("Alert trigger: {} consecutive checks", alert_thresh);
        println!("Metamorphosis trigger: {} checks in alert", meta_thresh);
        println!("Buffer size: {} samples", buffer_sz);
        println!("Cooldown period: {} observations", cooldown);
        println!("Note: Vulnerability thresholds will be calibrated during fit_initial");

        Self {
            primary: OptimizedPKBoostShannon::auto(x_train, y_train),
            adversary: AdversarialEnsemble::new(pos_ratio),
            metabolism: FeatureMetabolism::new(n_features),
            state: SystemState::Normal,
            alert_trigger_threshold: alert_thresh,
            metamorphosis_trigger_threshold: meta_thresh,
            vulnerability_alert_threshold: vuln_alert_threshold,
            vulnerability_metamorphosis_threshold: vuln_meta_threshold,
            baseline_vulnerability: 0.0,
            consecutive_vulnerable_checks: 0,
            observations_count: 0,
            triggered_at: 0,
            #[cfg(test)]
            trace: rollback::Trace::default(),
            metamorphosis_count: 0,
            recent_x: VecDeque::with_capacity(buffer_sz),
            recent_y: VecDeque::with_capacity(buffer_sz),
            buffer_size: buffer_sz,
            metamorphosis_cooldown: cooldown,
            iterations_since_metamorphosis: 0,
            drift_analyzer: DriftAnalyzer::new(n_features),
            last_strategy: MetamorphosisStrategy::Conservative,
            recent_pr_aucs: VecDeque::with_capacity(5),
            baseline_pr_auc: 0.0,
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
            println!("Initial training: adversarial living booster");
        }
        self.primary.fit(x, y, eval_set, verbose)?;
        // A new fit invalidates any outstanding gate and stream history.
        self.recent_x.clear();
        self.recent_y.clear();
        self.state = SystemState::Normal;
        self.observations_count = 0;
        self.triggered_at = 0;
        self.iterations_since_metamorphosis = 0;
        self.consecutive_vulnerable_checks = 0;
        self.metamorphosis_count = 0;
        self.metabolism = FeatureMetabolism::new(x.ncols());
        self.recent_pr_aucs.clear();
        self.adversary = AdversarialEnsemble::new(y.sum() / y.len() as f64);
        self.baseline_vulnerability = 0.0;
        self.vulnerability_alert_threshold = 0.02;
        self.vulnerability_metamorphosis_threshold = 0.03;
        self.baseline_pr_auc = 0.0;

        // Calibrate vulnerability thresholds on validation set
        if let Some((x_val, y_val)) = eval_set {
            let y_val_slice = y_val.as_slice().unwrap();
            let calibration = crate::auto_tuner::VulnerabilityCalibration::calibrate_view(
                &self.primary,
                x_val,
                y_val_slice,
            );
            self.baseline_vulnerability = calibration.baseline_vulnerability;
            self.vulnerability_alert_threshold = calibration.alert_threshold;
            self.vulnerability_metamorphosis_threshold = calibration.metamorphosis_threshold;

            // Set baseline PR-AUC for performance tracking
            let val_preds = self.primary.predict_proba(x_val)?;
            self.baseline_pr_auc = calculate_pr_auc(y_val_slice, val_preds.as_slice().unwrap());

            if verbose {
                println!("Baseline PR-AUC: {:.4}", self.baseline_pr_auc);
                println!("Vulnerability thresholds configured based on validation data");
            }
        }

        if verbose {
            println!("Initial training complete. Model ready for streaming.");
        }
        Ok(())
    }

    /// Process new streaming data batch with ArrayView2
    pub fn observe_batch(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, f64>,
        verbose: bool,
    ) -> Result<(), String> {
        let y_slice = y.as_slice().ok_or("y must be contiguous")?;
        let n_samples = x.nrows();

        if n_samples != y_slice.len() {
            return Err("Observation and label counts differ".into());
        }
        if n_samples == 0 {
            return Ok(());
        }
        if self
            .primary
            .histogram_builder
            .as_ref()
            .map(|h| h.n_bins_per_feature.len())
            != Some(x.ncols())
        {
            return Err("Expected the fitted model's feature count".into());
        }
        if !y_slice.iter().all(|label| label.is_finite()) {
            return Err("Observation labels must be finite".into());
        }
        // Predict before mutating stream state.
        let batch_predictions = self.primary.predict_proba(x)?;
        self.observations_count += n_samples;
        self.iterations_since_metamorphosis += n_samples;

        // maintain rolling buffer of recent samples
        for i in 0..n_samples {
            if self.recent_x.len() >= self.buffer_size {
                self.recent_x.pop_front();
                self.recent_y.pop_front();
            }
            let row: Vec<f64> = x.row(i).to_vec();
            self.recent_x.push_back(row);
            self.recent_y.push_back(y_slice[i]);
        }

        let preds_slice = batch_predictions.as_slice().unwrap();

        // Track PR-AUC for performance-based triggering
        let batch_pr_auc = calculate_pr_auc(y_slice, preds_slice);
        self.recent_pr_aucs.push_back(batch_pr_auc);
        if self.recent_pr_aucs.len() > 5 {
            self.recent_pr_aucs.pop_front();
        }

        // check where the model is screwing up
        for (i, (&pred, &true_y)) in preds_slice.iter().zip(y_slice.iter()).enumerate() {
            let vuln = self.adversary.find_vulnerability(true_y, pred, i);
            self.adversary.record_vulnerability(vuln);
        }

        // track which features are actually being used
        let usage = self.primary.get_feature_usage();
        self.metabolism.update(&usage, self.observations_count);

        // dont trigger metamorphosis too often - need cooldown period
        if self.iterations_since_metamorphosis > self.metamorphosis_cooldown {
            self.update_state(verbose);
        } else if verbose && self.observations_count % 5000 < n_samples {
            println!(
                "In cooldown period: {}/{} observations since last metamorphosis",
                self.iterations_since_metamorphosis, self.metamorphosis_cooldown
            );
        }

        if self.state == SystemState::Metamorphosis {
            if let Some((fit, gate)) = rollback::split(
                &self.recent_x,
                &self.recent_y,
                self.observations_count - self.triggered_at,
            ) {
                self.state = SystemState::Normal;
                self.consecutive_vulnerable_checks = 0;
                self.iterations_since_metamorphosis = 0;
                self.execute_metamorphosis(&fit, &gate, verbose)?;
            }
        }

        if verbose && self.observations_count % 5000 < n_samples {
            let vuln_score = self.get_vulnerability_score();
            let dead_features = self.metabolism.get_dead_features();
            println!(
                "Status @ {}: Vuln Score: {:.4}, State: {:?}, Dead Features: {}, Buffer: {}/{}",
                self.observations_count,
                vuln_score,
                self.state,
                dead_features.len(),
                self.recent_x.len(),
                self.buffer_size
            );
        }

        Ok(())
    }

    // state machine logic - decide if we need to go into alert or metamorphosis
    fn update_state(&mut self, verbose: bool) {
        let vuln_score = self.get_vulnerability_score();

        // Performance-based check
        let (performance_degraded, recent_avg) =
            if self.recent_pr_aucs.len() >= 3 && self.baseline_pr_auc > 0.0 {
                let avg: f64 =
                    self.recent_pr_aucs.iter().sum::<f64>() / self.recent_pr_aucs.len() as f64;
                let degradation = (self.baseline_pr_auc - avg) / self.baseline_pr_auc;
                (degradation > 0.10, avg) // 10% drop
            } else {
                (false, 0.0)
            };

        // Trigger if EITHER vulnerability OR performance degraded
        let is_vulnerable = vuln_score > self.vulnerability_alert_threshold || performance_degraded;

        // Reset to Normal only if performance actually recovered (within 5% of baseline)
        let performance_recovered = recent_avg >= self.baseline_pr_auc * 0.95;

        match self.state {
            SystemState::Normal => {
                if is_vulnerable && !performance_recovered {
                    self.consecutive_vulnerable_checks += 1;
                    if self.consecutive_vulnerable_checks >= self.alert_trigger_threshold {
                        if verbose {
                            println!(
                                "Alert: vulnerability score {:.4} > threshold {:.4}",
                                vuln_score, self.vulnerability_alert_threshold
                            );
                        }
                        self.state = SystemState::Alert { checks_in_alert: 1 };
                    }
                } else if performance_recovered {
                    self.consecutive_vulnerable_checks = 0;
                }
            }
            SystemState::Alert { checks_in_alert } => {
                if is_vulnerable && performance_degraded {
                    if checks_in_alert + 1 >= self.metamorphosis_trigger_threshold {
                        if verbose {
                            println!("Metamorphosis: vulnerability {:.4} and performance degraded for {} checks",
                                vuln_score, checks_in_alert + 1);
                        }
                        self.triggered_at = self.observations_count;
                        self.state = SystemState::Metamorphosis;
                    } else {
                        self.state = SystemState::Alert {
                            checks_in_alert: checks_in_alert + 1,
                        };
                    }
                } else if performance_recovered {
                    // Only reset to Normal if performance actually recovered
                    if verbose {
                        println!("System state returned to normal (performance recovered)");
                    }
                    self.consecutive_vulnerable_checks = 0;
                    self.state = SystemState::Normal;
                } else {
                    // Stay in Alert but don't increment counter
                    println!("Staying in alert (performance still degraded)");
                }
            }
            SystemState::Metamorphosis => {
                // Will be reset after metamorphosis completes
            }
        }
    }

    fn gate_score(&self, gate: &Window) -> Result<f64, String> {
        let preds = self.primary.predict_proba(gate.x.view())?;
        if !preds.iter().all(|p| p.is_finite()) {
            return Err("Non-finite rollback prediction".into());
        }
        Ok(calculate_pr_auc(&gate.y, preds.as_slice().unwrap()))
    }

    fn execute_metamorphosis(
        &mut self,
        fit: &Window,
        gate: &Window,
        verbose: bool,
    ) -> Result<(), String> {
        // AP cannot distinguish candidates with only one class. Keep the
        // incumbent and wait for a new trigger rather than reusing the gate.
        if !gate.y.iter().all(|v| v.is_finite())
            || !gate.y.iter().any(|&v| v > 0.5)
            || !gate.y.iter().any(|&v| v <= 0.5)
        {
            if verbose {
                println!("Skipping adaptation: rollback requires both classes");
            }
            return Ok(());
        }
        let before = self.gate_score(gate)?;
        #[cfg(test)]
        {
            self.trace.before = gate.ids();
        }
        let checkpoint = self.primary.trees.clone();
        let dead = self.metabolism.get_dead_features();
        let pruned = if dead.is_empty() {
            0
        } else {
            self.primary.prune_trees(&dead, 0.8)
        };
        let count = if pruned == 0 { 5 } else { pruned.min(10) };
        let candidate = self
            .add_incremental_trees(fit, count, verbose)
            .and_then(|_| {
                let score = self.gate_score(gate)?;
                #[cfg(test)]
                {
                    self.trace.after = gate.ids();
                }
                Ok(score)
            });
        self.finish_candidate(checkpoint, before, candidate, verbose)
    }

    fn finish_candidate(
        &mut self,
        checkpoint: Vec<OptimizedTreeShannon>,
        before: f64,
        candidate: Result<f64, String>,
        verbose: bool,
    ) -> Result<(), String> {
        self.adversary.recent_vulnerabilities.clear();
        match candidate {
            Ok(after) if after.is_finite() && after >= before * METAMORPHOSIS_PERFORMANCE_THRESHOLD => {
                self.baseline_pr_auc = after;
                self.metamorphosis_count += 1;
                if verbose {
                    println!("Accepted: AP {before:.4} -> {after:.4}");
                }
            }
            other => {
                self.primary.trees = checkpoint;
                let after = other?;
                if verbose {
                    println!("Rollback: AP {before:.4} -> {after:.4}");
                }
            }
        }
        Ok(())
    }

    fn add_incremental_trees(
        &mut self,
        fit: &Window,
        n_trees: usize,
        verbose: bool,
    ) -> Result<usize, String> {
        let buffer_y = &fit.y;
        let buffer_x = &fit.x;

        // get current predictions and convert to log-odds for gradient boosting
        let current_probs = self.primary.predict_proba(buffer_x.view())?;
        let current_probs_slice = current_probs.as_slice().unwrap();

        // Check drift severity (for logging only)
        let avg_error: f64 = current_probs_slice
            .iter()
            .zip(buffer_y.iter())
            .map(|(pred, true_y)| (pred - true_y).abs())
            .sum::<f64>()
            / buffer_y.len() as f64;

        if verbose {
            println!("    - Drift assessment: avg error = {:.4}", avg_error);
        }

        // Always use current predictions as base (NEVER reset to zero)
        let mut raw_preds: Vec<f64> = current_probs_slice
            .iter()
            .map(|&p| {
                let p_clamped = p.clamp(1e-7, 1.0 - 1e-7);
                (p_clamped / (1.0 - p_clamped)).ln() // logit transform
            })
            .collect();

        let histogram_builder = self
            .primary
            .histogram_builder
            .as_ref()
            .ok_or("Histogram builder not initialized")?;

        // Transform the buffer once before adding trees.
        let x_processed = histogram_builder.transform(buffer_x.view());
        let transposed_data = TransposedData::from_binned(x_processed);

        let n_features = buffer_x.ncols();
        let feature_indices: Vec<usize> = (0..n_features).collect();
        let sample_indices: Vec<usize> = (0..buffer_x.nrows()).collect();

        let tree_params = TreeParams {
            min_samples_split: self.primary.min_samples_split,
            min_child_weight: self.primary.min_child_weight,
            reg_lambda: self.primary.reg_lambda,
            gamma: self.primary.gamma,
            mi_weight: self.primary.mi_weight,
            n_bins_per_feature: feature_indices
                .iter()
                .map(|&i| histogram_builder.n_bins_per_feature[i])
                .collect(),
            feature_elimination_threshold: 0.01,
        };

        let mut trees_added = 0;

        // standard gradient boosting loop
        for tree_idx in 0..n_trees {
            let grad =
                self.primary
                    .loss_fn
                    .gradient(buffer_y, &raw_preds, self.primary.scale_pos_weight);
            let hess =
                self.primary
                    .loss_fn
                    .hessian(buffer_y, &raw_preds, self.primary.scale_pos_weight);

            let mut new_tree = OptimizedTreeShannon::new(self.primary.max_depth);
            #[cfg(test)]
            {
                self.trace.fit = sample_indices
                    .iter()
                    .map(|&i| buffer_x[[i, 0]] as usize)
                    .collect();
                self.trace.added += 1;
            }
            new_tree.fit_optimized(
                &transposed_data,
                buffer_y,
                &grad,
                &hess,
                &sample_indices,
                &feature_indices,
                &tree_params,
            );

            // get predictions from new tree and update ensemble
            let tree_preds: Vec<f64> = (0..buffer_x.nrows())
                .into_par_iter()
                .map(|i| new_tree.predict_from_transposed(&transposed_data, i))
                .collect();

            for (i, &tree_pred) in tree_preds.iter().enumerate() {
                raw_preds[i] += self.primary.learning_rate * tree_pred;
            }

            self.primary.trees.push(new_tree);
            trees_added += 1;

            if verbose && (tree_idx + 1) % 5 == 0 {
                println!("    - Added tree {}/{}", tree_idx + 1, n_trees);
            }
        }

        Ok(trees_added)
    }

    /// Predict probabilities from ArrayView2 (zero-copy from Python)
    pub fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>, String> {
        self.primary.predict_proba(x)
    }

    pub fn get_state(&self) -> SystemState {
        self.state
    }

    pub fn get_metamorphosis_count(&self) -> usize {
        self.metamorphosis_count
    }

    pub fn get_vulnerability_score(&self) -> f64 {
        self.adversary.get_vulnerability_score()
    }
}

#[cfg(test)]
mod rollback_tests {
    use super::*;
    use ndarray::{s, Array2};

    fn fitted() -> AdversarialLivingBooster {
        let x = Array2::from_shape_fn((256, 2), |(i, j)| {
            if j == 0 { i as f64 } else { (i % 2) as f64 }
        });
        let y = x.column(1).to_owned();
        let mut model = AdversarialLivingBooster::new(x.view(), y.view());
        model.primary.n_estimators = 3;
        model.primary.max_depth = 2;
        model.primary.min_samples_split = 4;
        model.primary.subsample = 1.0;
        model.primary.colsample_bytree = 1.0;
        model.primary.fit(x.view(), y.view(), None, false).unwrap();
        model
    }

    #[test]
    fn incremental_fit_excludes_fresh_paired_gate() {
        let mut model = fitted();
        let x = Array2::from_shape_fn((5_000, 2), |(i, j)| {
            if j == 0 { (256 + i) as f64 } else { (i % 2) as f64 }
        });
        let y = x.column(1).to_owned();
        model.metamorphosis_cooldown = usize::MAX;
        model
            .observe_batch(x.slice(s![..3000, ..]), y.slice(s![..3000]), false)
            .unwrap();
        // Force the real Alert -> Metamorphosis transition independently of model quality.
        model.state = SystemState::Alert { checks_in_alert: 1 };
        model.baseline_pr_auc = 0.9;
        model.recent_pr_aucs = VecDeque::from(vec![0.1; 3]);
        model.update_state(false);
        assert_eq!(model.state, SystemState::Metamorphosis);
        assert_eq!(model.triggered_at, 3000);
        model
            .observe_batch(x.slice(s![3000..4999, ..]), y.slice(s![3000..4999]), false)
            .unwrap();
        assert_eq!(model.trace.added, 0);
        assert_eq!(model.get_metamorphosis_count(), 0);
        model
            .observe_batch(x.slice(s![4999.., ..]), y.slice(s![4999..]), false)
            .unwrap();
        assert_eq!(model.state, SystemState::Normal);
        assert!(model.trace.added > 0);
        assert_eq!(model.trace.fit, (256..3256).collect::<Vec<_>>());
        assert_eq!(model.trace.before, (3256..5256).collect::<Vec<_>>());
        assert_eq!(model.trace.after, model.trace.before);
    }

    #[test]
    fn paired_gate_ignores_history_and_restores_checkpoint_on_error_or_rejection() {
        let mut model = fitted();
        let x = Array2::from_shape_fn((10, 2), |(i, j)| (i * (1 - j) + j * (i % 2)) as f64);
        let original = model.predict_proba(x.view()).unwrap();
        let n = model.primary.trees.len();
        assert!(n > 0);
        model.baseline_pr_auc = 0.6;
        for result in [Ok(2.0 / 3.0), Err(String::from("score failed"))] {
            let checkpoint = std::mem::take(&mut model.primary.trees);
            let failed = result.is_err();
            assert_eq!(model.finish_candidate(checkpoint, 0.8, result, false).is_err(), failed);
            assert_eq!(model.primary.trees.len(), n);
            assert_eq!(model.predict_proba(x.view()).unwrap(), original);
            assert_eq!(model.baseline_pr_auc, 0.6);
            assert_eq!(model.get_metamorphosis_count(), 0);
        }
        model.baseline_pr_auc = 0.9;
        let checkpoint = model.primary.trees.clone();
        model.finish_candidate(checkpoint, 0.5, Ok(2.0 / 3.0), false).unwrap();
        assert_eq!(model.get_metamorphosis_count(), 1);
        assert_eq!(model.baseline_pr_auc, 2.0 / 3.0);
    }

    #[test]
    fn refitting_cancels_pending_gate_and_forgets_old_labels() {
        let mut model = fitted();
        let x = Array2::from_shape_fn((256, 2), |(i, j)| {
            if j == 0 { i as f64 } else { (i % 2) as f64 }
        });
        let y = x.column(1).to_owned();
        model.observe_batch(x.view(), y.view(), false).unwrap();
        model.state = SystemState::Metamorphosis;
        model.triggered_at = model.observations_count;
        model.baseline_pr_auc = 0.8;
        model.fit_initial(x.view(), y.view(), None, false).unwrap();
        assert!(model.recent_x.is_empty() && model.recent_y.is_empty());
        assert_eq!(model.state, SystemState::Normal);
        assert_eq!(model.observations_count, 0);
        assert_eq!(model.baseline_pr_auc, 0.0);
        assert_eq!(model.get_vulnerability_score(), 0.0);
    }

    #[test]
    fn one_class_cannot_approve_or_mutate_a_candidate() {
        let mut model = fitted();
        let fit = Window { x: Array2::zeros((1000, 2)), y: vec![0.0; 1000] };
        let n = model.primary.trees.len();
        for label in [0.0, 1.0] {
            let gate = Window { x: Array2::zeros((2000, 2)), y: vec![label; 2000] };
            model.execute_metamorphosis(&fit, &gate, false).unwrap();
            assert_eq!(model.trace.added, 0);
            assert_eq!(model.primary.trees.len(), n);
            assert_eq!(model.get_metamorphosis_count(), 0);
        }
    }
}

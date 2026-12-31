// Regression support for PKBoost
// Uses MSE loss with L2 regularization

use crate::{
    histogram_builder::OptimizedHistogramBuilder,
    huber_loss::HuberLoss,
    loss::PoissonLoss,
    tree::{OptimizedTreeShannon, TreeParams},
};
use ndarray::{Array1, ArrayView1, ArrayView2};
use rand::{rngs::StdRng, seq::SliceRandom, RngExt, SeedableRng};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub enum RegressionLossType {
    MSE,
    Huber { delta: f64 },
    Poisson,
}

#[derive(Debug)]
pub struct MSELoss;

impl Default for MSELoss {
    fn default() -> Self {
        Self::new()
    }
}

impl MSELoss {
    pub fn new() -> Self {
        Self
    }

    pub fn gradient(&self, y_true: &[f64], y_pred: &[f64]) -> Vec<f64> {
        y_pred
            .par_iter()
            .zip(y_true.par_iter())
            .map(|(&pred, &true_y)| pred - true_y)
            .collect()
    }

    pub fn hessian(&self, y_true: &[f64]) -> Vec<f64> {
        vec![1.0; y_true.len()]
    }

    pub fn init_score(&self, y_true: &[f64]) -> f64 {
        y_true.iter().sum::<f64>() / y_true.len() as f64
    }
}

/// Raw score to response scale. Poisson uses the log link; preserve the
/// existing finite response cap so public inference semantics remain bounded.
fn response_from_raw(loss: RegressionLossType, raw: f64) -> f64 {
    match loss {
        RegressionLossType::Poisson => raw.exp().min(1e15),
        _ => raw,
    }
}

pub fn detect_outliers(y: &[f64]) -> f64 {
    if y.len() < 4 {
        return 0.0;
    }
    let mut sorted = y.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q1 = sorted[sorted.len() / 4];
    let q3 = sorted[3 * sorted.len() / 4];
    let iqr = q3 - q1;
    if iqr < 1e-10 {
        return 0.0;
    }
    let lower = q1 - 1.5 * iqr;
    let upper = q3 + 1.5 * iqr;
    y.iter().filter(|&&v| v < lower || v > upper).count() as f64 / y.len() as f64
}

pub fn calculate_mad(y: &[f64]) -> f64 {
    if y.is_empty() {
        return 1.0;
    }
    let median = {
        let mut sorted = y.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        sorted[sorted.len() / 2]
    };
    let mut abs_devs: Vec<f64> = y.iter().map(|&v| (v - median).abs()).collect();
    abs_devs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    abs_devs[abs_devs.len() / 2]
}

#[derive(Debug)]
pub struct PKBoostRegressor {
    pub n_estimators: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_child_weight: f64,
    pub reg_lambda: f64,
    pub gamma: f64,
    pub subsample: f64,
    pub colsample_bytree: f64,
    pub random_seed: u64,
    pub early_stopping_rounds: usize,
    pub histogram_bins: usize,
    pub trees: Vec<OptimizedTreeShannon>,
    base_score: f64,
    best_iteration: usize,
    best_score: f64,
    fitted: bool,
    pub loss_type: RegressionLossType,
    pub loss_fn: MSELoss,
    pub huber_loss: Option<HuberLoss>,
    pub histogram_builder: Option<OptimizedHistogramBuilder>,
}

impl PKBoostRegressor {
    pub fn new() -> Self {
        Self {
            n_estimators: 1000,
            learning_rate: 0.05,
            max_depth: 6,
            min_samples_split: 100,
            min_child_weight: 1.0,
            reg_lambda: 1.0,
            gamma: 0.0,
            subsample: 0.8,
            colsample_bytree: 0.8,
            random_seed: 42,
            early_stopping_rounds: 50,
            histogram_bins: 32,
            trees: Vec::new(),
            base_score: 0.0,
            best_iteration: 0,
            best_score: f64::INFINITY,
            fitted: false,
            loss_type: RegressionLossType::MSE,
            loss_fn: MSELoss::new(),
            huber_loss: None,
            histogram_builder: None,
        }
    }

    /// Auto-configure regressor from ArrayView2 (zero-copy from Python)
    pub fn auto(x: ArrayView2<'_, f64>, y: ArrayView1<'_, f64>) -> Self {
        let mut model = Self::new();
        let n_samples = x.nrows();
        let n_features = x.ncols();
        let y_slice = y.as_slice().unwrap();

        // Auto-select loss based on outliers
        let outlier_ratio = detect_outliers(y_slice);
        if outlier_ratio > 0.05 {
            let delta = calculate_mad(y_slice) * 1.35;
            model.loss_type = RegressionLossType::Huber { delta };
            model.huber_loss = Some(HuberLoss::new(delta));
        }

        model.learning_rate = if n_samples < 5000 { 0.1 } else { 0.05 };
        model.max_depth = ((n_features as f64).ln() as usize + 3).clamp(4, 8);
        model.reg_lambda = (n_features as f64).sqrt() * 0.1;
        model.n_estimators = ((n_samples as f64).ln() as usize * 100).clamp(200, 2000);

        model
    }

    pub fn get_gradient(&self, y_true: &[f64], y_pred: &[f64]) -> Vec<f64> {
        match self.loss_type {
            RegressionLossType::MSE => self.loss_fn.gradient(y_true, y_pred),
            RegressionLossType::Huber { .. } => {
                self.huber_loss.as_ref().unwrap().gradient(y_true, y_pred)
            }
            RegressionLossType::Poisson => PoissonLoss::gradient_hessian(y_true, y_pred).0,
        }
    }

    pub fn get_hessian(&self, y_true: &[f64], y_pred: &[f64]) -> Vec<f64> {
        match self.loss_type {
            RegressionLossType::MSE => self.loss_fn.hessian(y_true),
            RegressionLossType::Huber { .. } => {
                self.huber_loss.as_ref().unwrap().hessian(y_true, y_pred)
            }
            RegressionLossType::Poisson => PoissonLoss::gradient_hessian(y_true, y_pred).1,
        }
    }

    pub fn get_gradient_hessian(&self, y_true: &[f64], y_pred: &[f64]) -> (Vec<f64>, Vec<f64>) {
        match self.loss_type {
            RegressionLossType::MSE => (
                self.loss_fn.gradient(y_true, y_pred),
                self.loss_fn.hessian(y_true),
            ),
            RegressionLossType::Huber { .. } => {
                let huber = self.huber_loss.as_ref().unwrap();
                (
                    huber.gradient(y_true, y_pred),
                    huber.hessian(y_true, y_pred),
                )
            }
            RegressionLossType::Poisson => PoissonLoss::gradient_hessian(y_true, y_pred),
        }
    }

    /// Fit using ArrayView2 for zero-copy data transfer
    pub fn fit(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, f64>,
        eval_set: Option<(ArrayView2<'_, f64>, ArrayView1<'_, f64>)>,
        verbose: bool,
    ) -> Result<(), String> {
        let n_samples = x.nrows();
        if n_samples == 0 {
            return Err("Empty data".to_string());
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
        let valid_labels = |labels: &[f64]| {
            labels.iter().all(|v| {
                v.is_finite()
                    && (!matches!(self.loss_type, RegressionLossType::Poisson) || *v >= 0.0)
            })
        };
        if !valid_labels(y_slice) {
            return Err("Targets must be finite (and nonnegative for Poisson)".into());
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
            if labels.is_empty() || !valid_labels(labels) {
                return Err(
                    "Validation targets must be nonempty, finite (and nonnegative for Poisson)"
                        .into(),
                );
            }
        }

        let mean = self.loss_fn.init_score(y_slice);
        if !mean.is_finite() {
            return Err("Non-finite initial target mean".into());
        }
        // A new fit replaces the previous ensemble and fitted bin edges.
        self.trees.clear();
        self.histogram_builder = None;
        self.best_iteration = 0;
        self.best_score = f64::INFINITY;
        self.fitted = false;

        self.base_score = match self.loss_type {
            // Mean is the constant response optimum; all-zero counts are a boundary
            // case. Use the existing Poisson Hessian floor as a positive response floor.
            RegressionLossType::Poisson => mean.max(1e-6).ln(),
            _ => mean,
        };
        let mut train_preds = vec![self.base_score; n_samples];

        if self.histogram_builder.is_none() {
            let mut hb = OptimizedHistogramBuilder::new(self.histogram_bins);
            hb.fit(x);
            self.histogram_builder = Some(hb);
        }

        let hb = self.histogram_builder.as_ref().unwrap();
        let transposed = hb.transform_transposed_u8(x);

        let (val_trans, mut val_preds) = if let Some((xv, yv)) = eval_set {
            (
                Some(hb.transform_transposed_u8(xv)),
                Some(vec![self.base_score; yv.len()]),
            )
        } else {
            (None, None)
        };

        if verbose {
            println!("DRB regressor training");
            println!("Samples: {}, Features: {}", n_samples, n_features);
        }

        let mut rng = StdRng::seed_from_u64(self.random_seed);
        let mut sample_indices: Vec<usize> = (0..n_samples).collect();
        let mut feature_indices: Vec<usize> = (0..n_features).collect();
        let mut tree_preds_buf = vec![0.0f64; n_samples];

        for iter in 0..self.n_estimators {
            let sample_size = (self.subsample * n_samples as f64) as usize;
            if sample_size < n_samples {
                sample_indices.clear();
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

            let (grad, hess) = self.get_gradient_hessian(y_slice, &train_preds);

            let mut tree = OptimizedTreeShannon::new(self.max_depth);
            let params = TreeParams {
                min_samples_split: self.min_samples_split,
                min_child_weight: self.min_child_weight,
                reg_lambda: self.reg_lambda,
                gamma: self.gamma,
                mi_weight: 0.3, // Use variance reduction for regression
                n_bins_per_feature: feature_indices
                    .iter()
                    .map(|&i| hb.n_bins_per_feature[i])
                    .collect(),
                feature_elimination_threshold: 0.01,
                #[cfg(feature = "restricted")]
                release: false,
            };

            tree.fit_optimized_with_predictions(
                &transposed,
                y_slice,
                &grad,
                &hess,
                &sample_indices,
                &feature_indices,
                &params,
                &mut tree_preds_buf,
            );

            train_preds
                .par_iter_mut()
                .zip(tree_preds_buf.par_iter())
                .for_each(|(p, &tp)| *p += self.learning_rate * tp);

            let mut stop = false;
            if let (Some(vt), Some(ref mut vp), Some((_, yv))) =
                (val_trans.as_ref(), val_preds.as_mut(), eval_set)
            {
                let yv_slice = yv.as_slice().unwrap();
                let val_tree_preds: Vec<f64> = (0..vt.n_samples)
                    .into_par_iter()
                    .map(|i| tree.predict_from_transposed(vt, i))
                    .collect();

                vp.par_iter_mut()
                    .zip(val_tree_preds.par_iter())
                    .for_each(|(p, &tp)| *p += self.learning_rate * tp);

                if iter == 0 || (iter + 1) % 10 == 0 || iter + 1 == self.n_estimators {
                    let mse: f64 = vp
                        .iter()
                        .zip(yv_slice.iter())
                        .map(|(p, y)| (response_from_raw(self.loss_type, *p) - y).powi(2))
                        .sum::<f64>()
                        / yv_slice.len() as f64;
                    let rmse = mse.sqrt();

                    if verbose && (iter + 1) % 50 == 0 {
                        println!("Iter {}: RMSE = {:.4}", iter + 1, rmse);
                    }

                    if rmse < self.best_score {
                        self.best_score = rmse;
                        self.best_iteration = iter;
                    }

                    if iter - self.best_iteration >= self.early_stopping_rounds {
                        if verbose {
                            println!("Early stopping at iter {}", iter + 1);
                        }
                        stop = true;
                    }
                }
            } else {
                self.best_iteration = iter;
            }

            self.trees.push(tree);
            if stop {
                break;
            }
        }

        self.fitted = true;

        if eval_set.is_some() {
            self.trees.truncate(self.best_iteration + 1);
        }

        if verbose {
            let final_train_rmse = calculate_rmse(y_slice, self.predict(x)?.as_slice().unwrap());
            if eval_set.is_some() {
                println!(
                    "Training complete. Trees: {}, Best Val RMSE: {:.4}, Train RMSE: {:.4}",
                    self.trees.len(),
                    self.best_score,
                    final_train_rmse
                );
            } else {
                println!(
                    "Training complete. Trees: {}, Train RMSE: {:.4}",
                    self.trees.len(),
                    final_train_rmse
                );
            }
        }

        Ok(())
    }

    /// Exact inference identity used only by the trusted experimental checkpoint
    /// protocol. This is an encoder, not a public model loader. No serialized tree
    /// is used to construct a restored model.
    pub(crate) fn prospective_identity_json(&self) -> Result<String, serde_json::Error> {
        #[derive(serde::Serialize)]
        struct InferenceImage<'a> {
            base_bits: u64,
            rate_bits: u64,
            fitted: bool,
            objective: u8,
            huber_delta_bits: Option<u64>,
            trees: &'a [OptimizedTreeShannon],
            histogram: &'a Option<OptimizedHistogramBuilder>,
        }
        let (objective, huber_delta_bits) = match self.loss_type {
            RegressionLossType::MSE => (0, None),
            RegressionLossType::Huber { .. } => {
                (1, self.huber_loss.as_ref().map(|h| h.delta.to_bits()))
            }
            RegressionLossType::Poisson => (2, None),
        };
        serde_json::to_string(&InferenceImage {
            base_bits: self.base_score.to_bits(),
            rate_bits: self.learning_rate.to_bits(),
            fitted: self.fitted,
            objective,
            huber_delta_bits,
            trees: &self.trees,
            histogram: &self.histogram_builder,
        })
    }

    /// Sum the deployed ensemble before any response/link transformation.
    pub(crate) fn predict_raw(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>, String> {
        if !self.fitted {
            return Err("Model not fitted".to_string());
        }

        let hb = self
            .histogram_builder
            .as_ref()
            .ok_or("Missing fitted histogram")?;
        if x.ncols() != hb.n_bins_per_feature.len() {
            return Err("Prediction feature count differs from training".into());
        }
        let transposed = hb.transform_transposed_u8(x);

        let mut preds = vec![self.base_score; transposed.n_samples];

        for tree in &self.trees {
            preds.par_iter_mut().enumerate().for_each(|(i, p)| {
                *p += self.learning_rate * tree.predict_from_transposed(&transposed, i)
            });
        }

        Ok(Array1::from(preds))
    }

    /// Predict on the response scale used by callers and rollback metrics.
    pub fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>, String> {
        let mut preds = self.predict_raw(x)?;
        if matches!(self.loss_type, RegressionLossType::Poisson) {
            preds
                .as_slice_mut()
                .unwrap()
                .par_iter_mut()
                .for_each(|p| *p = response_from_raw(self.loss_type, *p));
        }
        Ok(preds)
    }

    pub fn predict_with_uncertainty(
        &self,
        x: ArrayView2<'_, f64>,
    ) -> Result<(Array1<f64>, Array1<f64>), String> {
        if !self.fitted {
            return Err("Model not fitted".to_string());
        }

        let hb = self
            .histogram_builder
            .as_ref()
            .ok_or("Missing fitted histogram")?;
        if x.ncols() != hb.n_bins_per_feature.len() {
            return Err("Prediction feature count differs from training".into());
        }
        let transposed = hb.transform_transposed_u8(x);
        let n_samples = transposed.n_samples;

        let mut cumulative_preds: Vec<Vec<f64>> =
            vec![Vec::with_capacity(self.trees.len()); n_samples];

        for preds in &mut cumulative_preds {
            preds.push(self.base_score);
        }

        for tree in &self.trees {
            for (sample_idx, stages) in cumulative_preds.iter_mut().enumerate() {
                let tree_pred = tree.predict_from_transposed(&transposed, sample_idx);
                let last_pred = *stages.last().unwrap();
                stages.push(last_pred + self.learning_rate * tree_pred);
            }
        }

        let mut predictions = Vec::with_capacity(n_samples);
        let mut uncertainties = Vec::with_capacity(n_samples);

        for mut sample_preds in cumulative_preds {
            // The dispersion of stage predictions is heuristic, not a calibrated
            // distribution. Express it in the same response units as predict().
            if matches!(self.loss_type, RegressionLossType::Poisson) {
                sample_preds
                    .iter_mut()
                    .for_each(|p| *p = response_from_raw(self.loss_type, *p));
            }
            let final_pred = *sample_preds.last().unwrap();
            predictions.push(final_pred);

            let mean = sample_preds.iter().sum::<f64>() / sample_preds.len() as f64;
            let variance = sample_preds
                .iter()
                .map(|&p| (p - mean).powi(2))
                .sum::<f64>()
                / sample_preds.len() as f64;
            uncertainties.push(variance.sqrt());
        }

        Ok((Array1::from(predictions), Array1::from(uncertainties)))
    }

    pub fn prune_trees(&mut self, dead_features: &[usize], threshold: f64) -> usize {
        let initial = self.trees.len();
        self.trees
            .retain(|tree| tree.feature_dependency_score(dead_features) < threshold);
        initial - self.trees.len()
    }

    /// Remove at most max_remove trees. Prefer highest dependency score;
    /// original insertion order breaks ties and is retained in surviving trees.
    pub(crate) fn prune_trees_capped(
        &mut self,
        features: &[usize],
        threshold: f64,
        max_remove: usize,
    ) -> usize {
        if max_remove == 0 || features.is_empty() {
            return 0;
        }
        let mut candidates: Vec<(usize, f64)> = self
            .trees
            .iter()
            .enumerate()
            .map(|(i, t)| (i, t.feature_dependency_score(features)))
            .filter(|(_, score)| *score >= threshold)
            .collect();
        candidates.sort_by(|(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
        candidates.truncate(max_remove);
        let mut remove = vec![false; self.trees.len()];
        for (i, _) in &candidates {
            remove[*i] = true;
        }
        let mut i = 0;
        self.trees.retain(|_| {
            let keep = !remove[i];
            i += 1;
            keep
        });
        candidates.len()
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

impl PKBoostRegressor {
    pub fn with_loss(mut self, loss_type: RegressionLossType) -> Self {
        self.loss_type = loss_type;
        if let RegressionLossType::Huber { delta } = loss_type {
            self.huber_loss = Some(HuberLoss::new(delta));
        }
        self
    }
}

impl Default for PKBoostRegressor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2};

    #[test]
    fn tiny_dense_regressor_training_smoke_predicts() {
        let x = Array2::from_shape_vec(
            (6, 2),
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0],
        )
        .expect("training features");
        let y = Array1::from_vec(vec![0.0, 1.0, 1.0, 2.0, 3.0, 4.0]);
        let mut model = PKBoostRegressor::auto(x.view(), y.view());
        model.n_estimators = 3;
        model.early_stopping_rounds = 3;
        model.min_samples_split = 2;
        model.subsample = 1.0;
        model.colsample_bytree = 1.0;

        model.fit(x.view(), y.view(), None, false).expect("fit");
        let predictions = model.predict(x.view()).expect("predict");
        assert_eq!(predictions.len(), y.len());
        assert!(
            predictions
                .iter()
                .skip(1)
                .any(|prediction| (prediction - predictions[0]).abs() > 1e-9),
            "a non-constant target should produce a non-constant fit"
        );

        let mut repeated = PKBoostRegressor::auto(x.view(), y.view());
        repeated.n_estimators = model.n_estimators;
        repeated.early_stopping_rounds = model.early_stopping_rounds;
        repeated.min_samples_split = model.min_samples_split;
        repeated.subsample = model.subsample;
        repeated.colsample_bytree = model.colsample_bytree;
        repeated.random_seed = model.random_seed;
        repeated
            .fit(x.view(), y.view(), None, false)
            .expect("repeat fit");
        let repeated_predictions = repeated.predict(x.view()).expect("repeat predict");

        assert_eq!(predictions, repeated_predictions);
    }
}

pub fn calculate_rmse(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let mse: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(yt, yp)| (yt - yp).powi(2))
        .sum::<f64>()
        / y_true.len() as f64;
    mse.sqrt()
}

pub fn calculate_mae(y_true: &[f64], y_pred: &[f64]) -> f64 {
    y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(yt, yp)| (yt - yp).abs())
        .sum::<f64>()
        / y_true.len() as f64
}

pub fn calculate_r2(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let mean = y_true.iter().sum::<f64>() / y_true.len() as f64;
    let ss_tot: f64 = y_true.iter().map(|y| (y - mean).powi(2)).sum();
    let ss_res: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(yt, yp)| (yt - yp).powi(2))
        .sum();
    1.0 - (ss_res / ss_tot)
}

#[cfg(test)]
mod rng_migration_tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn seeded_regression_subsampling_is_repeatable() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            let x = Array2::from_shape_fn((128, 4), |(i, j)| {
                ((i * (j + 3) + j * 11) % 127) as f64 / 127.0
            });
            let y = Array1::from_iter((0..128).map(|i| 2.0 * x[[i, 0]] + x[[i, 1]]));
            let fit = || {
                let mut model = PKBoostRegressor::new();
                model.n_estimators = 12;
                model.max_depth = 3;
                model.min_samples_split = 4;
                model.min_child_weight = 0.1;
                model.subsample = 0.75;
                model.colsample_bytree = 0.75;
                model.random_seed = 1234;
                model.fit(x.view(), y.view(), None, false).unwrap();
                assert_eq!(model.trees.len(), 12);
                model.predict(x.view()).unwrap()
            };
            let a = fit();
            let b = fit();
            assert!(a.iter().all(|p| p.is_finite()));
            assert!(a.iter().any(|p| (p - a[0]).abs() > 1e-9));
            assert_eq!(a, b);
        });
    }
}

#[cfg(test)]
mod phase8_ordinary_regression {
    use super::*;
    use ndarray::{Array1, Array2};

    fn constant_poisson(
        y_value: f64,
        trees: usize,
    ) -> (PKBoostRegressor, Array2<f64>, Array1<f64>) {
        let x = Array2::from_shape_fn((32, 1), |(i, _)| i as f64);
        let y = Array1::from_elem(32, y_value);
        let mut m = PKBoostRegressor::new().with_loss(RegressionLossType::Poisson);
        m.n_estimators = trees;
        m.subsample = 1.0;
        m.colsample_bytree = 1.0;
        m.min_samples_split = 4;
        (m, x, y)
    }

    #[test]
    fn phase3_poisson_intercept_matches_constant_mean() {
        let (mut m, x, y) = constant_poisson(4.0, 1);
        m.fit(x.view(), y.view(), None, false).unwrap();
        let p = m.predict(x.view()).unwrap();
        assert!(p.iter().all(|v| (v - 4.0).abs() < 1e-12), "got {}", p[0]);
    }

    #[test]
    fn phase3_poisson_uncertainty_prediction_matches_response() {
        let (mut m, x, y) = constant_poisson(3.0, 2);
        m.fit(x.view(), y.view(), None, false).unwrap();
        let p = m.predict(x.view()).unwrap();
        let (u, dispersion) = m.predict_with_uncertainty(x.view()).unwrap();
        for (a, b) in p.iter().zip(u.iter()) {
            assert!((a - b).abs() < 1e-12, "{a} != {b}");
        }
        assert!(dispersion.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn phase3_poisson_zero_targets_finite_near_zero() {
        let (mut m, x, y) = constant_poisson(0.0, 2);
        m.fit(x.view(), y.view(), None, false).unwrap();
        let p = m.predict(x.view()).unwrap();
        assert!(p.iter().all(|v| v.is_finite() && *v > 0.0 && *v <= 1e-5));
    }

    #[test]
    fn phase3_short_validation_retains_best_response_prefix() {
        let x = Array2::from_shape_fn((128, 1), |(i, _)| i as f64);
        let y = x.column(0).mapv(|v| if v < 64.0 { 2.0 } else { 5.0 });
        let xv = Array2::from_shape_fn((128, 1), |(i, _)| i as f64 + 0.5);
        let yv = xv.column(0).mapv(|v| if v < 64.0 { 2.0 } else { 5.0 });
        let train = |trees: usize, validation: bool| {
            let mut m = PKBoostRegressor::new().with_loss(RegressionLossType::Poisson);
            m.n_estimators = trees;
            m.max_depth = 1;
            m.min_samples_split = 4;
            m.subsample = 1.0;
            m.colsample_bytree = 1.0;
            m.fit(
                x.view(),
                y.view(),
                validation.then_some((xv.view(), yv.view())),
                false,
            )
            .unwrap();
            m
        };
        let one = train(1, false);
        let five = train(5, false);
        let a = calculate_rmse(
            yv.as_slice().unwrap(),
            one.predict(xv.view()).unwrap().as_slice().unwrap(),
        );
        let b = calculate_rmse(
            yv.as_slice().unwrap(),
            five.predict(xv.view()).unwrap().as_slice().unwrap(),
        );
        assert!(b < a, "fixture must improve");
        let selected = train(5, true);
        assert_eq!(selected.trees.len(), 5);
        assert_eq!(
            selected.predict(x.view()).unwrap(),
            five.predict(x.view()).unwrap()
        );
    }
}

#[cfg(test)]
mod phase81_cross_patch_regression {
    use super::*;
    use ndarray::{Array1, Array2};

    fn fixture(offset: usize, n: usize, d: usize, reverse: bool) -> (Array2<f64>, Array1<f64>) {
        let x = Array2::from_shape_fn((n, d), |(i, j)| {
            let t = i + offset;
            let raw = ((t * t * (j + 3) + t * (j + 5) * 37 + (j + 1) * 11) % 1009) as f64 / 1009.0;
            if j == 2 {
                ((raw * 23.0).floor() - 11.0) * 2.0_f64.powi(-54)
            } else {
                raw
            }
        });
        let y = Array1::from_shape_fn(n, |i| {
            let response = 2.0 + 3.0 * x[[i, 0]] + 0.75 * x[[i, 1]] + 0.2 * x[[i, 0]] * x[[i, 1]];
            if reverse {
                9.0 - response
            } else {
                response
            }
        });
        (x, y)
    }

    fn setup(loss: RegressionLossType, n: usize, bins: usize) -> PKBoostRegressor {
        let mut m = PKBoostRegressor::new().with_loss(loss);
        m.n_estimators = n;
        m.max_depth = 2;
        m.min_samples_split = 6;
        m.min_child_weight = 0.1;
        m.reg_lambda = 0.7;
        m.subsample = 0.8;
        m.colsample_bytree = 0.8;
        m.learning_rate = 0.09;
        m.random_seed = 13571;
        m.histogram_bins = bins;
        m.early_stopping_rounds = 100;
        m
    }

    fn state(m: &PKBoostRegressor) -> (String, String, u64, usize, u64) {
        (
            serde_json::to_string(&m.histogram_builder).unwrap(),
            serde_json::to_string(&m.trees).unwrap(),
            m.base_score.to_bits(),
            m.best_iteration,
            m.best_score.to_bits(),
        )
    }

    fn row_prefix_oracle(m: &PKBoostRegressor, row: ndarray::ArrayView1<'_, f64>) -> Vec<f64> {
        let hb = m.histogram_builder.as_ref().unwrap();
        let bins: Vec<i16> = row
            .iter()
            .zip(&hb.bin_edges)
            .map(|(v, edges)| edges.iter().position(|e| e >= v).unwrap_or(edges.len() - 1) as i16)
            .collect();
        let response = |raw: f64| {
            if matches!(m.loss_type, RegressionLossType::Poisson) {
                raw.exp().min(1e15)
            } else {
                raw
            }
        };
        let mut raw = m.base_score;
        let mut p = vec![response(raw)];
        for t in &m.trees {
            raw += m.learning_rate * t.predict_single(&bins);
            p.push(response(raw));
        }
        p
    }

    #[test]
    fn phase81_all_objective_checkpoint_and_persisted_edge_refit() {
        let (x, y) = fixture(300, 160, 3, false);
        let (xv, yv) = fixture(700, 91, 3, false);
        let (_, yv_reverse) = fixture(700, 91, 3, true);
        let (x2, y2) = fixture(1200, 211, 2, false);
        let (xv2, yv2) = fixture(1500, 117, 2, false);
        for loss in [
            RegressionLossType::MSE,
            RegressionLossType::Huber { delta: 0.75 },
            RegressionLossType::Poisson,
        ] {
            let mut options = vec![];
            for n in [1usize, 10, 20, 23] {
                let mut m = setup(loss, n, 11);
                m.fit(x.view(), y.view(), None, false).unwrap();
                let p = m.predict(xv.view()).unwrap();
                options.push((n, m, p));
            }
            for expected_labels in [&yv, &yv_reverse] {
                let (chosen, expected, _) = options
                    .iter()
                    .min_by(|a, b| {
                        let rmse2 = |p: &Array1<f64>| {
                            p.iter()
                                .zip(expected_labels.iter())
                                .map(|(v, z)| (v - z).powi(2))
                                .sum::<f64>()
                                / (p.len() as f64)
                        };
                        rmse2(&a.2).total_cmp(&rmse2(&b.2))
                    })
                    .unwrap();
                let mut selected = setup(loss, 23, 11);
                selected
                    .fit(
                        x.view(),
                        y.view(),
                        Some((xv.view(), expected_labels.view())),
                        false,
                    )
                    .unwrap();
                assert_eq!(selected.trees.len(), *chosen);
                assert_eq!(selected.best_iteration + 1, *chosen);
                assert_eq!(
                    serde_json::to_string(&selected.trees).unwrap(),
                    serde_json::to_string(&expected.trees).unwrap()
                );
                assert_eq!(
                    selected.predict(xv.view()).unwrap(),
                    expected.predict(xv.view()).unwrap()
                );
                let p = selected.predict(xv.view()).unwrap();
                let (u, disp) = selected.predict_with_uncertainty(xv.view()).unwrap();
                assert_eq!(u, p);
                for (i, row) in xv.rows().into_iter().enumerate() {
                    let stages = row_prefix_oracle(&selected, row);
                    assert_eq!(*stages.last().unwrap(), p[i]);
                    // Independent E[(X-mean)^2]=E[X^2]-E[X]^2 reference in ordinary numerical domain.
                    let mean = stages.iter().sum::<f64>() / stages.len() as f64;
                    let var = (stages.iter().map(|s| s * s).sum::<f64>() / stages.len() as f64
                        - mean * mean)
                        .max(0.0);
                    assert!((disp[i] - var.sqrt()).abs() < 5e-7);
                }
                // Persist *genuine* histogram and fitted tree components. There is no whole
                // Rust PKBoostRegressor serialization API in this revision.
                let hb: OptimizedHistogramBuilder = serde_json::from_str(
                    &serde_json::to_string(selected.histogram_builder.as_ref().unwrap()).unwrap(),
                )
                .unwrap();
                let trees: Vec<OptimizedTreeShannon> =
                    serde_json::from_str(&serde_json::to_string(&selected.trees).unwrap()).unwrap();
                selected.histogram_builder = Some(hb);
                selected.trees = trees;
                assert_eq!(selected.predict(xv.view()).unwrap(), p);

                let mut fresh = setup(loss, 23, 11);
                fresh
                    .fit(x2.view(), y2.view(), Some((xv2.view(), yv2.view())), false)
                    .unwrap();
                selected
                    .fit(x2.view(), y2.view(), Some((xv2.view(), yv2.view())), false)
                    .unwrap();
                assert_eq!(state(&selected), state(&fresh));
                assert_eq!(
                    selected.predict(xv2.view()).unwrap(),
                    fresh.predict(xv2.view()).unwrap()
                );
                println!("phase81 checkpoint selected {} of 23; ordinary component persistence and refit pass",chosen);
            }
        }
    }
}

#[cfg(test)]
mod phase82_n021_regression_cadence {
    use super::*;
    use ndarray::{Array1, Array2};
    #[test]
    fn homogeneous_regression_objectives_stop_at_evaluated_prefix() {
        let x = Array2::from_shape_fn((32, 1), |(i, _)| i as f64);
        let v = x.mapv(|t| t + 0.25);
        let y = Array1::from_elem(32, 4.);
        let z = Array1::from_elem(32, 4.);
        for objective in [
            RegressionLossType::MSE,
            RegressionLossType::Huber { delta: 1. },
            RegressionLossType::Poisson,
        ] {
            let setup = |n: usize, p: usize| {
                let mut m = PKBoostRegressor::new().with_loss(objective);
                m.n_estimators = n;
                m.early_stopping_rounds = p;
                m.learning_rate = 0.25;
                m.max_depth = 1;
                m.min_samples_split = 4;
                m.min_child_weight = 0.1;
                m.subsample = 1.;
                m.colsample_bytree = 1.;
                m.random_seed = 1831;
                m
            };
            let mut one = setup(1, 100);
            one.fit(x.view(), y.view(), None, false).unwrap();
            let expected = one.predict(v.view()).unwrap();
            for n in [1, 5, 10, 11, 120] {
                let mut m = setup(n, 3);
                m.fit(x.view(), y.view(), Some((v.view(), z.view())), false)
                    .unwrap();
                assert_eq!(m.trees.len(), 1);
                assert_eq!(m.best_iteration, 0);
                assert_eq!(m.predict(v.view()).unwrap(), expected);
                println!("{objective:?} budget {n} selected 1");
            }
        }
    }
}

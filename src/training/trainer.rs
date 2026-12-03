use crate::histogram_builder::OptimizedHistogramBuilder;
use crate::loss::Objective;
use crate::metrics_observer::MetricsObserver;
use crate::model::OptimizedPKBoostShannon;
use crate::optimized_data::TransposedData;
use crate::tree::{OptimizedTreeShannon, TreeParams};
use ndarray::{ArrayView1, ArrayView2};
use rand::prelude::*;
use std::time::Instant;

pub struct Trainer;

impl Trainer {
    pub fn new() -> Self {
        Self
    }

    pub fn fit(
        &self,
        model: &mut OptimizedPKBoostShannon,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, f64>,
        eval_set: Option<(ArrayView2<'_, f64>, ArrayView1<'_, f64>)>,
        verbose: bool,
    ) -> Result<(), String> {
        let fit_start_time = Instant::now();
        let n_samples = x.nrows();
        if n_samples == 0 {
            return Err("Input data is empty".to_string());
        }
        let n_features = x.ncols();
        let y_slice = y.as_slice().ok_or("y must be contiguous")?;

        let pos_ratio = y_slice.iter().sum::<f64>() / y_slice.len() as f64;

        if verbose {
            println!("=== PKBoost Training Started ===");
            println!("Dataset: {} samples, {} features", n_samples, n_features);
            println!("Positive ratio: {:.3}", pos_ratio);
            println!(
                "Hyperparams: lr={:.3}, depth={}, trees={}, scale_pos_weight={:.2}",
                model.learning_rate, model.max_depth, model.n_estimators, model.scale_pos_weight
            );
            println!(
                "Validation set: {}",
                if eval_set.is_some() { "Yes" } else { "No" }
            );
            println!();
        }

        model.base_score = model.loss_fn.init_score(y_slice);
        let mut train_preds = vec![model.base_score; n_samples];

        if model.histogram_builder.is_none() {
            if verbose {
                println!("Building histograms (one-time)...");
            }
            let mut histogram_builder = OptimizedHistogramBuilder::new(model.histogram_bins);
            histogram_builder.fit(x);
            model.histogram_builder = Some(histogram_builder);
        }

        let histogram_builder = model.histogram_builder.as_ref().unwrap();

        model.binned_data_cache = Some(histogram_builder.transform_transposed_u8(x));
        let transposed_data = model.binned_data_cache.as_ref().unwrap();

        let (val_transposed, mut val_preds) = if let Some((x_val, y_val)) = eval_set {
            (
                Some(histogram_builder.transform_transposed_u8(x_val)),
                Some(vec![model.base_score; y_val.len()]),
            )
        } else {
            (None, None)
        };

        let mut observer = MetricsObserver::new(
            model.early_stopping_rounds,
            model.best_score,
            model.best_iteration,
            model.metric_history.clone(),
            model.patience_counter,
        );

        if verbose {
            println!("Histogram building complete. Starting boosting iterations...");
            if eval_set.is_some() {
                println!(
                    "{:<8} {:<10} {:<10} {:<8} {:<12} {:<10}",
                    "Iter", "Val-ROC", "Val-PR", "Time(s)", "Samples/sec", "Status"
                );
                println!("{}", "-".repeat(65));
            }
        }

        let mut grad_f32 = vec![0.0f32; n_samples];
        let mut hess_f32 = vec![0.0f32; n_samples];
        let all_sample_indices: Vec<u32> = (0..n_samples as u32).collect();
        let mut sample_indices: Vec<u32> = (0..n_samples as u32).collect();
        let mut feature_indices: Vec<usize> = (0..n_features).collect();
        let mut tree_preds_buf = vec![0.0f64; n_samples];
        let mut bins_buf: Vec<usize> = Vec::with_capacity(n_features);

        for iteration in 0..model.n_estimators {
            let mut rng = rand::thread_rng();

            let sample_size = (model.subsample * n_samples as f64) as usize;
            sample_indices.clear();
            sample_indices.extend(0..n_samples as u32);
            sample_indices.shuffle(&mut rng);
            sample_indices.truncate(sample_size);
            sample_indices.sort_unstable();

            let feature_size = ((model.colsample_bytree * n_features as f64) as usize).max(1);
            feature_indices.clear();
            feature_indices.extend(0..n_features);
            feature_indices.shuffle(&mut rng);
            feature_indices.truncate(feature_size);
            feature_indices.sort_unstable();

            model.loss_fn.gradient_hessian_into_f32(
                y_slice,
                &train_preds,
                &mut grad_f32,
                &mut hess_f32,
            );

            let mut tree = OptimizedTreeShannon::new(model.max_depth);

            bins_buf.clear();
            bins_buf.extend(
                feature_indices
                    .iter()
                    .map(|&i| histogram_builder.n_bins_per_feature[i]),
            );

            let tree_params = TreeParams {
                min_samples_split: model.min_samples_split,
                min_child_weight: model.min_child_weight,
                reg_lambda: model.reg_lambda,
                gamma: model.gamma,
                mi_weight: model.mi_weight,
                n_bins_per_feature: std::mem::take(&mut bins_buf),
                feature_elimination_threshold: 0.01,
            };

            tree.fit_optimized(
                &transposed_data,
                y_slice,
                &grad_f32,
                &hess_f32,
                &sample_indices,
                &feature_indices,
                &tree_params,
            );

            bins_buf = tree_params.n_bins_per_feature;

            // Guard against gradient collapse every 100 iterations
            if (iteration + 1) % 100 == 0 {
                let grad_norm: f64 = grad_f32
                    .iter()
                    .map(|g| (*g as f64) * (*g as f64))
                    .sum::<f64>()
                    .sqrt();
                if grad_norm < 0.001 {
                    break;
                }
            }

            tree.predict_batch_into(&transposed_data, &all_sample_indices, &mut tree_preds_buf);

            let adaptive_lr = model.learning_rate;

            for (current_pred, &tree_pred) in train_preds.iter_mut().zip(tree_preds_buf.iter()) {
                *current_pred = (*current_pred + adaptive_lr * tree_pred).clamp(-10.0, 10.0);
            }

            if let (Some(ref val_transposed_data), Some(ref mut val_preds_ref), Some((_, y_val))) =
                (val_transposed.as_ref(), val_preds.as_mut(), eval_set)
            {
                let y_val_slice = y_val.as_slice().unwrap();
                let val_sample_indices: Vec<usize> =
                    (0..val_transposed_data.n_samples).collect();
                let val_tree_preds = tree.predict_batch(val_transposed_data, &val_sample_indices);

                for (current_pred, &tree_pred) in
                    val_preds_ref.iter_mut().zip(val_tree_preds.iter())
                {
                    *current_pred += adaptive_lr * tree_pred;
                }

                if (iteration + 1) % 20 == 0 || iteration == 0 {
                    let val_probs = model.loss_fn.sigmoid(val_preds_ref);
                    
                    let (val_roc, val_pr, smoothed_metric, should_stop) = observer.evaluate(
                        iteration,
                        y_val_slice,
                        &val_probs,
                        verbose,
                    );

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
                            observer.best_score,
                            observer.best_iteration + 1
                        );
                        use std::io::{self, Write};
                        let _ = io::stdout().flush();
                    }

                    if should_stop {
                        break;
                    }
                }
            } else {
                observer.best_iteration = iteration;
            }

            model.trees.push(tree);
        }

        model.fitted = true;
        model.trees.truncate(observer.best_iteration + 1);
        
        // Update model metrics history state
        model.metric_history = observer.metric_history;
        model.best_score = observer.best_score;
        model.best_iteration = observer.best_iteration;
        model.patience_counter = observer.patience_counter;

        // Always print training results - these are essential output
        let final_time = fit_start_time.elapsed().as_secs_f64();
        println!("\n=== Training Complete ===");
        println!("Best iteration: {}", model.best_iteration + 1);
        println!("Best score: {:.6}", model.best_score);
        println!("Total time: {:.2}s", final_time);
        println!("Final trees: {}", model.trees.len());

        Ok(())
    }
}

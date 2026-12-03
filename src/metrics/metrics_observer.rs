use crate::metrics::{calculate_pr_auc, calculate_roc_auc};

#[derive(Debug, Clone)]
pub struct MetricsObserver {
    pub metric_history: Vec<f64>,
    pub patience_counter: usize,
    pub best_score: f64,
    pub best_iteration: usize,
    pub early_stopping_rounds: usize,
}

impl MetricsObserver {
    pub fn new(
        early_stopping_rounds: usize,
        best_score: f64,
        best_iteration: usize,
        metric_history: Vec<f64>,
        patience_counter: usize,
    ) -> Self {
        Self {
            metric_history,
            patience_counter,
            best_score,
            best_iteration,
            early_stopping_rounds,
        }
    }

    /// Evaluates metrics, tracks smoothed histories, and checks for early stopping.
    /// Returns (val_roc, val_pr, smoothed_metric, should_stop)
    pub fn evaluate(
        &mut self,
        iteration: usize,
        y_val: &[f64],
        val_probs: &[f64],
        verbose: bool,
    ) -> (f64, f64, f64, bool) {
        let val_roc = calculate_roc_auc(y_val, val_probs);
        let val_pr = calculate_pr_auc(y_val, val_probs);

        // Smooth metrics over last 3 evaluations to reduce noise
        if self.metric_history.len() >= 3 {
            self.metric_history.remove(0);
        }
        self.metric_history.push(val_pr);

        let smoothed_metric =
            self.metric_history.iter().sum::<f64>() / self.metric_history.len() as f64;

        let mut should_stop = false;

        // Update best score if we improved
        if smoothed_metric > self.best_score + 1e-5 {
            self.best_score = smoothed_metric;
            self.best_iteration = iteration;
            self.patience_counter = 0;
        } else {
            self.patience_counter += 1;
        }

        // Early stopping if no improvement
        if self.patience_counter >= self.early_stopping_rounds {
            if verbose {
                println!(
                    "\nEarly stopping at iteration {} (no improvement for {} rounds)",
                    iteration + 1,
                    self.early_stopping_rounds
                );
            }
            should_stop = true;
        }

        (val_roc, val_pr, smoothed_metric, should_stop)
    }
}

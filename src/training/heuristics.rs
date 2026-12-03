use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeuristicsConfig {
    /// Threshold to switch to parallel batch prediction
    pub parallel_predict_threshold: usize,
    /// Threshold for considering a dataset "small"
    pub small_dataset_threshold: usize,
    /// Threshold for considering a dataset "medium"
    pub medium_dataset_threshold: usize,
    /// Threshold for buffer size when n_samples < small_dataset_threshold
    pub buffer_size_small: usize,
    /// Threshold for buffer size when n_samples < 200_000
    pub buffer_size_medium: usize,
    /// Threshold for buffer size when n_samples >= 200_000
    pub buffer_size_large: usize,
    /// Cooldown when n_samples < 50_000 (booster)
    pub cooldown_small_booster: usize,
    /// Cooldown when n_samples < 200_000 (booster)
    pub cooldown_medium_booster: usize,
    /// Cooldown when n_samples >= 200_000 (booster)
    pub cooldown_large_booster: usize,
    /// Cooldown when n_samples < 50_000 (regressor)
    pub cooldown_small_regressor: usize,
    /// Cooldown when n_samples < 200_000 (regressor)
    pub cooldown_medium_regressor: usize,
    /// Cooldown when n_samples >= 200_000 (regressor)
    pub cooldown_large_regressor: usize,
    /// Alert/metamorphosis trigger thresholds
    pub alert_thresh_small: usize,
    pub meta_thresh_small: usize,
    pub alert_thresh_medium: usize,
    pub meta_thresh_medium: usize,
    pub alert_thresh_large: usize,
    pub meta_thresh_large: usize,
}

impl Default for HeuristicsConfig {
    fn default() -> Self {
        Self {
            parallel_predict_threshold: 50_000,
            small_dataset_threshold: 50_000,
            medium_dataset_threshold: 200_000,
            buffer_size_small: 10_000,
            buffer_size_medium: 15_000,
            buffer_size_large: 20_000,
            cooldown_small_booster: 5_000,
            cooldown_medium_booster: 10_000,
            cooldown_large_booster: 15_000,
            cooldown_small_regressor: 1_000,
            cooldown_medium_regressor: 5_000,
            cooldown_large_regressor: 10_000,
            alert_thresh_small: 1,
            meta_thresh_small: 2,
            alert_thresh_medium: 2,
            meta_thresh_medium: 3,
            alert_thresh_large: 3,
            meta_thresh_large: 5,
        }
    }
}

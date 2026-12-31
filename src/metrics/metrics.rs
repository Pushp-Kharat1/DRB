#[inline(always)]
pub fn calculate_shannon_entropy(count0: f64, count1: f64) -> f64 {
    let total = count0 + count1;
    if total < 1e-9 {
        return 0.0;
    }
    let p1 = count1 / total;

    // Use fast lookup table for binary entropy
    fast_binary_entropy_from_ratio(p1)
}

use crate::entropy_table::{ENTROPY_LOOKUP, ENTROPY_LUT_SIZE};

#[inline(always)]
pub fn fast_binary_entropy_from_ratio(positive_ratio: f64) -> f64 {
    if positive_ratio <= 0.0 || positive_ratio >= 1.0 {
        return 0.0;
    }
    let idx = ((positive_ratio * ENTROPY_LUT_SIZE as f64) as usize).min(ENTROPY_LUT_SIZE - 1);
    unsafe { *ENTROPY_LOOKUP.get_unchecked(idx) }
}

pub struct AUCCalculator {
    sorted_indices: Vec<usize>,
    scores: Vec<f64>,
}

impl Default for AUCCalculator {
    fn default() -> Self {
        Self::new()
    }
}

impl AUCCalculator {
    pub fn new() -> Self {
        Self {
            sorted_indices: Vec::new(),
            scores: Vec::new(),
        }
    }

    pub fn prepare(&mut self, y_scores: &[f64]) {
        let n = y_scores.len();
        self.scores.clear();
        self.scores.extend_from_slice(y_scores);

        if self.sorted_indices.len() != n {
            self.sorted_indices = (0..n).collect();
        }

        self.sorted_indices
            .sort_unstable_by(|&a, &b| y_scores[b].total_cmp(&y_scores[a]));
    }

    #[cfg(any(test, not(feature = "restricted")))]
    pub fn roc_auc(&self, y_true: &[f64]) -> f64 {
        let total_pos = y_true.iter().filter(|&&label| label > 0.5).count() as f64;
        let total_neg = (y_true.len() as f64) - total_pos;

        if total_pos < 1e-9 || total_neg < 1e-9 {
            return 0.5;
        }

        let mut higher_score_neg = 0.0;
        let mut auc_numerator = 0.0;
        let mut start = 0;
        while start < self.sorted_indices.len() {
            let score = self.scores[self.sorted_indices[start]];
            let mut end = start + 1;
            while end < self.sorted_indices.len()
                && same_score(score, self.scores[self.sorted_indices[end]])
            {
                end += 1;
            }

            let group_pos = self.sorted_indices[start..end]
                .iter()
                .filter(|&&idx| y_true[idx] > 0.5)
                .count() as f64;
            let group_neg = (end - start) as f64 - group_pos;
            // Each positive beats all lower-scored negatives and receives half
            // credit against negatives tied in this score group.
            auc_numerator += group_pos * (total_neg - higher_score_neg - 0.5 * group_neg);
            higher_score_neg += group_neg;
            start = end;
        }

        auc_numerator / (total_pos * total_neg)
    }

    pub fn pr_auc(&self, y_true: &[f64]) -> f64 {
        let total_pos = y_true.iter().filter(|&&label| label > 0.5).count() as f64;
        if total_pos < 1e-9 {
            return 0.0;
        }

        let mut tp = 0.0;
        let mut fp = 0.0;
        let mut auc = 0.0;
        let mut prev_recall = 0.0;

        let mut start = 0;
        while start < self.sorted_indices.len() {
            let score = self.scores[self.sorted_indices[start]];
            let mut end = start + 1;
            while end < self.sorted_indices.len()
                && same_score(score, self.scores[self.sorted_indices[end]])
            {
                end += 1;
            }

            for &idx in &self.sorted_indices[start..end] {
                if y_true[idx] > 0.5 {
                    tp += 1.0;
                } else {
                    fp += 1.0;
                }
            }

            let recall = tp / total_pos;
            let precision = if tp + fp > 0.0 { tp / (tp + fp) } else { 1.0 };

            auc += precision * (recall - prev_recall);
            prev_recall = recall;
            start = end;
        }

        auc
    }
}

#[inline]
fn same_score(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

#[cfg(any(test, not(feature = "restricted")))]
pub fn calculate_roc_auc(y_true: &[f64], y_scores: &[f64]) -> f64 {
    let mut calculator = AUCCalculator::new();
    calculator.prepare(y_scores);
    calculator.roc_auc(y_true)
}

#[cfg(any(test, not(feature = "restricted")))]
pub fn calculate_pr_auc(y_true: &[f64], y_scores: &[f64]) -> f64 {
    let mut calculator = AUCCalculator::new();
    calculator.prepare(y_scores);
    calculator.pr_auc(y_true)
}

#[cfg(test)]
mod tests {
    use super::{calculate_pr_auc, calculate_roc_auc, AUCCalculator};

    #[test]
    fn shared_auc_ranking_preserves_tied_score_metrics() {
        let labels = [1.0, 0.0, 1.0, 0.0];
        let scores = [0.9, 0.9, 0.5, 0.1];

        let mut calculator = AUCCalculator::new();
        calculator.prepare(&scores);
        let roc_auc = calculator.roc_auc(&labels);
        let pr_auc = calculator.pr_auc(&labels);

        assert!((roc_auc - 0.625).abs() < 1e-12);
        assert!((pr_auc - (7.0 / 12.0)).abs() < 1e-12);
        assert_eq!(roc_auc, calculate_roc_auc(&labels, &scores));
        assert_eq!(pr_auc, calculate_pr_auc(&labels, &scores));
    }

    #[test]
    fn shared_auc_ranking_preserves_degenerate_class_results() {
        let scores = [0.8, 0.3, 0.3];
        let mut calculator = AUCCalculator::new();
        calculator.prepare(&scores);
        assert_eq!(
            (
                calculator.roc_auc(&[1.0, 1.0, 1.0]),
                calculator.pr_auc(&[1.0, 1.0, 1.0])
            ),
            (0.5, 1.0)
        );
        assert_eq!(
            (
                calculator.roc_auc(&[0.0, 0.0, 0.0]),
                calculator.pr_auc(&[0.0, 0.0, 0.0])
            ),
            (0.5, 0.0)
        );
    }

    #[test]
    fn auc_calculator_reuses_buffers_without_reusing_old_score_order() {
        let mut calculator = AUCCalculator::new();
        let first_labels = [1.0, 0.0, 1.0, 0.0];
        let first_scores = [0.9, 0.9, 0.5, 0.1];
        calculator.prepare(&first_scores);
        let first = (
            calculator.roc_auc(&first_labels),
            calculator.pr_auc(&first_labels),
        );
        assert_eq!(first.0, calculate_roc_auc(&first_labels, &first_scores));
        assert_eq!(first.1, calculate_pr_auc(&first_labels, &first_scores));

        let second_labels = [0.0, 1.0, 0.0, 1.0];
        let second_scores = [0.1, 0.8, 0.8, 0.2];
        calculator.prepare(&second_scores);
        let second = (
            calculator.roc_auc(&second_labels),
            calculator.pr_auc(&second_labels),
        );
        assert_eq!(second.0, calculate_roc_auc(&second_labels, &second_scores));
        assert_eq!(second.1, calculate_pr_auc(&second_labels, &second_scores));
    }
}

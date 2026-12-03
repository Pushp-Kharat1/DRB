// Multi-class classification using One-vs-Rest with softmax
use crate::model::OptimizedPKBoostShannon;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;

pub struct MultiClassPKBoost {
    classifiers: Vec<OptimizedPKBoostShannon>,
    n_classes: usize,
    fitted: bool,
}

impl MultiClassPKBoost {
    pub fn new(n_classes: usize) -> Self {
        Self {
            classifiers: Vec::new(),
            n_classes,
            fitted: false,
        }
    }

    /// Fit using ArrayView2 (zero-copy from Python)
    pub fn fit(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, f64>,
        eval_set: Option<(ArrayView2<'_, f64>, ArrayView1<'_, f64>)>,
        verbose: bool,
    ) -> Result<(), String> {
        if self.n_classes < 2 {
            return Err("n_classes must be >= 2".to_string());
        }
        if x.nrows() != y.len() {
            return Err(format!(
                "x has {} rows but y has {} labels",
                x.nrows(),
                y.len()
            ));
        }
        let y_slice = y.as_slice().ok_or("y must be contiguous")?;
        validate_class_indices(y_slice, self.n_classes, "training")?;
        if let Some((x_val, y_val)) = eval_set {
            if x_val.ncols() != x.ncols() {
                return Err(format!(
                    "validation data has {} features but training data has {}",
                    x_val.ncols(),
                    x.ncols()
                ));
            }
            if x_val.nrows() != y_val.len() {
                return Err(format!(
                    "validation data has {} rows but {} labels",
                    x_val.nrows(),
                    y_val.len()
                ));
            }
            let y_val_slice = y_val.as_slice().ok_or("validation labels must be contiguous")?;
            validate_class_indices(y_val_slice, self.n_classes, "validation")?;
        }

        if verbose {
            println!("Training {} OvR classifiers...", self.n_classes);
        }

        // We need to convert to owned data for parallel iteration since we can't share views
        let x_owned: Array2<f64> = x.to_owned();
        let eval_owned = eval_set.map(|(x_val, y_val)| (x_val.to_owned(), y_val.to_owned()));

        let classifiers: Result<Vec<_>, String> = (0..self.n_classes)
            .into_par_iter()
            .map(|class_idx| -> Result<OptimizedPKBoostShannon, String> {
                let y_binary: Array1<f64> = Array1::from_iter(y_slice.iter().map(|&label| {
                    if label as usize == class_idx {
                        1.0
                    } else {
                        0.0
                    }
                }));

                let eval_binary = eval_owned.as_ref().map(|(x_val, y_val)| {
                    let y_val_slice = y_val.as_slice().unwrap();
                    let y_val_binary: Array1<f64> =
                        Array1::from_iter(y_val_slice.iter().map(|&label| {
                            if label as usize == class_idx {
                                1.0
                            } else {
                                0.0
                            }
                        }));
                    (x_val.clone(), y_val_binary)
                });

                let mut clf = OptimizedPKBoostShannon::auto(x_owned.view(), y_binary.view());

                let eval_ref = eval_binary
                    .as_ref()
                    .map(|(x_v, y_v)| (x_v.view(), y_v.view()));
                clf.fit(x_owned.view(), y_binary.view(), eval_ref, false)?;

                if verbose {
                    println!("  Class {} trained", class_idx);
                }
                Ok(clf)
            })
            .collect();

        self.classifiers = classifiers?;
        self.fitted = true;
        if verbose {
            println!("Multi-class training complete");
        }
        Ok(())
    }

    /// Predict probabilities from ArrayView2 (zero-copy from Python)
    /// Returns Array2 where each column is class probabilities
    pub fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>, String> {
        if !self.fitted {
            return Err("Model not fitted".to_string());
        }

        let n_samples = x.nrows();

        // Collect class probabilities from every classifier and propagate errors.
        let class_probs: Result<Vec<Array1<f64>>, String> = self
            .classifiers
            .par_iter()
            .map(|clf| clf.predict_proba(x))
            .collect();
        let class_probs = class_probs?;

        // Build output array (n_samples, n_classes)
        let mut probs = Array2::zeros((n_samples, self.n_classes));

        for i in 0..n_samples {
            let row_sum: f64 = class_probs.iter().map(|scores| scores[i]).sum();
            if !row_sum.is_finite() || row_sum <= 0.0 {
                return Err(format!("invalid one-vs-rest probability sum for sample {i}"));
            }
            for (class_idx, scores) in class_probs.iter().enumerate() {
                probs[[i, class_idx]] = scores[i] / row_sum;
            }
        }

        Ok(probs)
    }

    /// Predict class labels from ArrayView2 (zero-copy from Python)
    pub fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<usize>, String> {
        let probs = self.predict_proba(x)?;
        let predictions: Vec<usize> = probs
            .rows()
            .into_iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            })
            .collect();
        Ok(Array1::from(predictions))
    }
}

fn validate_class_indices(labels: &[f64], n_classes: usize, split: &str) -> Result<(), String> {
    for (index, &label) in labels.iter().enumerate() {
        if !label.is_finite()
            || label.fract() != 0.0
            || label < 0.0
            || label >= n_classes as f64
        {
            return Err(format!(
                "{split} label at index {index} must be an integer in [0, {}), got {label}",
                n_classes
            ));
        }
    }
    Ok(())
}

use crate::optimized_data::TransposedData;
use ndarray::{Array2, ArrayView2, Axis};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Controls how a value is mapped to the fitted edge array.
///
/// `Legacy` preserves the historical <=8 linear / >8 binary behavior for
/// existing models. `ConsistentLowerBound` uses the linear convention for all
/// edge counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinConvention {
    #[default]
    Legacy,
    ConsistentLowerBound,
}

fn legacy_bin_convention() -> BinConvention {
    BinConvention::Legacy
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "restricted", serde(deny_unknown_fields))]
pub struct OptimizedHistogramBuilder {
    pub max_bins: usize,
    #[cfg_attr(
        feature = "restricted",
        serde(deserialize_with = "crate::restricted::decode::edges")
    )]
    pub bin_edges: Vec<Vec<f64>>,
    #[cfg_attr(
        feature = "restricted",
        serde(deserialize_with = "crate::restricted::decode::bounded::<_,_,4096>")
    )]
    pub n_bins_per_feature: Vec<usize>,
    #[cfg_attr(
        feature = "restricted",
        serde(deserialize_with = "crate::restricted::decode::bounded::<_,_,4096>")
    )]
    pub medians: Vec<f64>,
    #[serde(default = "legacy_bin_convention")]
    pub bin_convention: BinConvention,
}

impl OptimizedHistogramBuilder {
    pub fn new(max_bins: usize) -> Self {
        Self {
            // u8 stores bin ids in 0..=255. Clamp the configured number of
            // bins here so every transform path agrees on its representable range.
            max_bins: max_bins.clamp(1, 255),
            bin_edges: Vec::new(),
            n_bins_per_feature: Vec::new(),
            medians: Vec::new(),
            // New fits use the consistent lower-bound convention. The serde
            // default above remains Legacy so previously saved models retain
            // their original prediction behavior.
            #[cfg(feature = "codex-legacy-bin-convention")]
            bin_convention: BinConvention::Legacy,
            #[cfg(not(feature = "codex-legacy-bin-convention"))]
            bin_convention: BinConvention::ConsistentLowerBound,
        }
    }

    /// Select the edge-to-bin mapping used by transforms.
    #[cfg(any(test, not(feature = "restricted")))]
    pub fn with_bin_convention(mut self, convention: BinConvention) -> Self {
        self.bin_convention = convention;
        self
    }

    // Use a strided sample for large columns and an exact median for small columns.
    #[inline]
    fn calculate_median(feature_values: &mut [f64]) -> f64 {
        if feature_values.is_empty() {
            return 0.0;
        }

        // Sample at a fixed stride for large columns.
        if feature_values.len() > 10000 {
            let sample_size = 1000;
            let step = feature_values.len() / sample_size;

            let mut sample: Vec<f64> = feature_values
                .iter()
                .step_by(step)
                .take(sample_size)
                .cloned()
                .collect();

            // Select the middle value without fully sorting the sample.
            let mid = sample.len() / 2;
            sample.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
            return sample[mid];
        }

        // Exact median for small arrays
        let mid = feature_values.len() / 2;
        feature_values.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
        feature_values[mid]
    }

    /// Fit the histogram builder on input data (ArrayView2 - zero-copy from Python)
    pub fn fit(&mut self, x: ArrayView2<'_, f64>) -> &mut Self {
        self.max_bins = self.max_bins.clamp(1, 255);
        if x.is_empty() {
            return self;
        }
        let n_features = x.ncols();

        // Use Rayon's into_par_iter for parallel feature binning
        let results: Vec<(Vec<f64>, usize, f64)> = (0..n_features)
            .into_par_iter()
            .map(|feature_idx| {
                // Get column view and extract valid (non-NaN) values
                let column = x.column(feature_idx);
                let mut valid_values: Vec<f64> = column
                    .iter()
                    .filter(|&&val| !val.is_nan())
                    .cloned()
                    .collect();

                if valid_values.is_empty() {
                    return (vec![0.0], 1, 0.0);
                }

                let median = Self::calculate_median(&mut valid_values);

                valid_values.sort_by(|a, b| a.partial_cmp(b).unwrap());
                valid_values.dedup_by(|a, b| *a == *b);

                let edges = if valid_values.len() <= self.max_bins {
                    valid_values
                } else {
                    Self::create_adaptive_bins_static(&valid_values, self.max_bins)
                };

                (edges.clone(), edges.len(), median)
            })
            .collect();

        // A fitted builder may be reused on new data; replace its old schema.
        self.bin_edges.clear();
        self.n_bins_per_feature.clear();
        self.medians.clear();
        for (edges, n_bins, median) in results {
            self.bin_edges.push(edges);
            self.n_bins_per_feature.push(n_bins);
            self.medians.push(median);
        }
        self
    }

    // Retained experimental radix sort; fit currently uses the standard sort.
    #[inline]
    #[allow(dead_code)]
    fn radix_sort_f64(arr: &mut [f64]) {
        if arr.len() < 64 {
            // Insertion sort for tiny arrays (cache-friendly)
            for i in 1..arr.len() {
                let mut j = i;
                while j > 0 && arr[j - 1] > arr[j] {
                    arr.swap(j - 1, j);
                    j -= 1;
                }
            }
            return;
        }

        // Convert to sortable u64 (flip sign bit for negatives)
        let mut keys: Vec<(u64, usize)> = arr
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let bits = v.to_bits();
                let sortable = if (bits >> 63) == 1 {
                    !bits // Flip all bits for negatives
                } else {
                    bits ^ (1u64 << 63) // Flip sign bit for positives
                };
                (sortable, i)
            })
            .collect();

        // Sort the integer keys in four 16-bit passes.
        radix_sort_u64(&mut keys);

        // Reorder original array
        let original = arr.to_vec();
        for (i, (_, orig_idx)) in keys.iter().enumerate() {
            arr[i] = original[*orig_idx];
        }
    }

    #[inline]
    #[allow(dead_code)]
    fn create_adaptive_bins(&self, sorted_values: &[f64]) -> Vec<f64> {
        Self::create_adaptive_bins_static(sorted_values, self.max_bins)
    }

    /// Static version for use in closures that can't capture self
    #[inline]
    fn create_adaptive_bins_static(sorted_values: &[f64], max_bins: usize) -> Vec<f64> {
        if sorted_values.is_empty() {
            return vec![0.0];
        }

        let n = sorted_values.len();
        let len_minus_1 = n - 1;
        let mut bins = Vec::with_capacity(max_bins + 1);

        for i in 0..=max_bins {
            let q = if max_bins % 4 == 0 {
                // Preserve the historical edge positions for existing divisible-by-four budgets.
                if i < max_bins / 4 {
                    (i as f64 / (max_bins as f64 / 4.0)) * 0.10
                } else if i > 3 * max_bins / 4 {
                    0.90 + ((i - 3 * max_bins / 4) as f64 / (max_bins as f64 / 4.0)) * 0.10
                } else {
                    0.10 + ((i - max_bins / 4) as f64 / (max_bins as f64 / 2.0)) * 0.80
                }
            } else {
                let t = i as f64 / max_bins as f64;
                if t < 0.25 {
                    0.4 * t
                } else if t <= 0.75 {
                    0.10 + 1.6 * (t - 0.25)
                } else {
                    0.90 + 0.4 * (t - 0.75)
                }
            };

            let idx = (len_minus_1 as f64 * q).round() as usize;
            bins.push(sorted_values[idx.min(len_minus_1)]);
        }

        bins.dedup_by(|a, b| *a == *b);
        bins
    }

    /// Transform input data to binned representation (ArrayView2 -> Array2<i16>)
    /// This is zero-copy on input, returns owned binned data
    #[cfg(any(test, not(feature = "restricted")))]
    pub fn transform(&self, x: ArrayView2<'_, f64>) -> Array2<i16> {
        let n_samples = x.nrows();
        let n_features = x.ncols();

        if n_samples == 0 || n_features == 0 {
            return Array2::zeros((0, 0));
        }

        // Pre-allocate output array
        let mut result = Array2::<i16>::zeros((n_samples, n_features));

        // Process in parallel by rows using Rayon
        result
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(x.axis_iter(Axis(0)).into_par_iter())
            .for_each(|(mut out_row, in_row)| {
                for (feature_idx, (&value, out_val)) in
                    in_row.iter().zip(out_row.iter_mut()).enumerate()
                {
                    let imputed_value = if value.is_nan() {
                        self.medians[feature_idx]
                    } else {
                        value
                    };

                    let edges = &self.bin_edges[feature_idx];
                    let bin_idx = self.find_bin_fast(edges, imputed_value);
                    let n_edges = self.n_bins_per_feature[feature_idx];

                    let final_bin_idx = if n_edges > 0 {
                        bin_idx.min(n_edges - 1).min(255)
                    } else {
                        0
                    };
                    *out_val = final_bin_idx as i16;
                }
            });

        result
    }

    /// Direct columnar transform into `TransposedData` (shape: n_features x n_samples as u8).
    /// Column-by-column binning ensures bin edges for each feature remain pinned in L1 cache,
    /// eliminates intermediate row-major buffers and transposition, and halves memory footprint.
    pub fn transform_transposed_u8(&self, x: ArrayView2<'_, f64>) -> TransposedData {
        let n_samples = x.nrows();
        let n_features = x.ncols();

        if n_samples == 0 || n_features == 0 {
            return TransposedData::from_binned_transposed_u8(Array2::<u8>::zeros((
                n_features, n_samples,
            )));
        }

        let mut result = Array2::<u8>::zeros((n_features, n_samples));

        result
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(feature_idx, mut out_row)| {
                let edges = &self.bin_edges[feature_idx];
                let median = self.medians[feature_idx];
                let n_edges = self.n_bins_per_feature[feature_idx];
                let max_bin = if n_edges > 0 {
                    (n_edges - 1).min(255) as u8
                } else {
                    0
                };

                let out_slice = out_row.as_slice_mut().unwrap();
                let col = x.column(feature_idx);

                if let Some(slice) = col.as_slice() {
                    for i in 0..n_samples {
                        let val = slice[i];
                        let imputed = if val.is_nan() { median } else { val };
                        let b = self.find_bin_fast(edges, imputed);
                        out_slice[i] = b.min(max_bin as usize) as u8;
                    }
                } else {
                    for i in 0..n_samples {
                        let val = col[i];
                        let imputed = if val.is_nan() { median } else { val };
                        let b = self.find_bin_fast(edges, imputed);
                        out_slice[i] = b.min(max_bin as usize) as u8;
                    }
                }
            });

        TransposedData::from_binned_transposed_u8(result)
    }

    /// Transform a single row (for incremental prediction)
    #[inline]
    #[cfg(any(test, not(feature = "restricted")))]
    pub fn transform_row(&self, row: &[f64]) -> Vec<i16> {
        row.iter()
            .enumerate()
            .map(|(feature_idx, &value)| {
                let imputed_value = if value.is_nan() {
                    self.medians[feature_idx]
                } else {
                    value
                };

                let edges = &self.bin_edges[feature_idx];
                let bin_idx = self.find_bin_fast(edges, imputed_value);
                let n_edges = self.n_bins_per_feature[feature_idx];

                let final_bin_idx = if n_edges > 0 {
                    bin_idx.min(n_edges - 1).min(255)
                } else {
                    0
                };
                final_bin_idx as i16
            })
            .collect()
    }

    /// Batched transform for memory-constrained environments
    #[cfg(any(test, not(feature = "restricted")))]
    pub fn transform_batched(&self, x: ArrayView2<'_, f64>, batch_size: usize) -> Array2<i16> {
        assert!(batch_size > 0, "batch_size must be greater than zero");
        let config = crate::adaptive_parallel::get_parallel_config();
        let n_samples = x.nrows();

        if config.memory_efficient_mode && n_samples > batch_size {
            let n_features = x.ncols();
            let mut result = Array2::<i16>::zeros((n_samples, n_features));

            for chunk_start in (0..n_samples).step_by(batch_size) {
                let chunk_end = (chunk_start + batch_size).min(n_samples);
                let chunk = x.slice(ndarray::s![chunk_start..chunk_end, ..]);
                let batch_result = self.transform(chunk);

                // Copy batch result into final array
                for (i, row) in batch_result.axis_iter(Axis(0)).enumerate() {
                    for (j, &val) in row.iter().enumerate() {
                        result[[chunk_start + i, j]] = val;
                    }
                }
            }
            result
        } else {
            self.transform(x)
        }
    }

    #[inline(always)]
    fn find_bin_fast(&self, edges: &[f64], value: f64) -> usize {
        if edges.is_empty() {
            return 0;
        }

        if self.bin_convention == BinConvention::ConsistentLowerBound {
            return if edges.len() <= 8 {
                Self::find_bin_linear(edges, value)
            } else {
                Self::find_bin_binary_consistent(edges, value)
            };
        }

        // Linear search for tiny arrays (cache-friendly)
        if edges.len() <= 8 {
            return edges
                .iter()
                .position(|&x| x >= value)
                .unwrap_or(edges.len() - 1);
        }

        // Legacy branchless binary search. Keep this exact behavior for old
        // serialized models whose `bin_convention` field is absent.
        let mut base = 0usize;
        let mut size = edges.len();

        while size > 1 {
            let half = size / 2;
            let mid = base + half;

            // Branchless: base = (edges[mid] < value) ? mid : base
            let cmp = (edges[mid] < value) as usize;
            base = cmp * mid + (1 - cmp) * base;
            size -= half;
        }

        base.min(edges.len() - 1)
    }

    #[inline]
    fn find_bin_linear(edges: &[f64], value: f64) -> usize {
        if edges.is_empty() {
            return 0;
        }
        edges
            .iter()
            .position(|&edge| edge >= value)
            .unwrap_or(edges.len() - 1)
    }

    #[inline]
    fn find_bin_binary_consistent(edges: &[f64], value: f64) -> usize {
        if edges.is_empty() {
            return 0;
        }
        edges
            .partition_point(|&edge| edge < value)
            .min(edges.len() - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::{BinConvention, OptimizedHistogramBuilder};
    use ndarray::Array2;

    #[test]
    fn new_builder_uses_build_selected_default_convention() {
        let builder = OptimizedHistogramBuilder::new(32);
        #[cfg(feature = "codex-legacy-bin-convention")]
        assert_eq!(builder.bin_convention, BinConvention::Legacy);
        #[cfg(not(feature = "codex-legacy-bin-convention"))]
        assert_eq!(builder.bin_convention, BinConvention::ConsistentLowerBound);
    }

    #[test]
    fn consistent_binary_search_matches_linear_reference_for_sorted_edges() {
        // Deterministic property-style coverage without adding a test RNG.
        let mut state = 0x9e37_79b9_u64;
        for edge_count in 0..=96 {
            let mut edges = Vec::with_capacity(edge_count);
            let mut current = -500.0;
            for _ in 0..edge_count {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                current += ((state >> 33) as u32 % 17 + 1) as f64 / 7.0;
                edges.push(current);
            }
            for _ in 0..256 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let value = -510.0 + ((state >> 32) as u32 % 4096) as f64 / 3.0;
                assert_eq!(
                    OptimizedHistogramBuilder::find_bin_linear(&edges, value),
                    OptimizedHistogramBuilder::find_bin_binary_consistent(&edges, value),
                    "edge_count={edge_count}, value={value}"
                );
            }
        }
    }

    #[test]
    fn absent_bin_convention_deserializes_as_legacy() {
        let old_model =
            r#"{"max_bins":32,"bin_edges":[[1.0,2.0]],"n_bins_per_feature":[2],"medians":[1.5]}"#;
        let builder: OptimizedHistogramBuilder = serde_json::from_str(old_model).unwrap();
        assert_eq!(builder.bin_convention, BinConvention::Legacy);
        assert_eq!(
            builder.find_bin_fast(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], 2.0),
            0
        );
    }

    #[test]
    fn consistent_convention_is_serialized_and_round_trips() {
        let builder = OptimizedHistogramBuilder::new(300)
            .with_bin_convention(BinConvention::ConsistentLowerBound);
        assert_eq!(builder.max_bins, 255);
        assert_eq!(OptimizedHistogramBuilder::new(0).max_bins, 1);
        let encoded = serde_json::to_string(&builder).unwrap();
        let decoded: OptimizedHistogramBuilder = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.bin_convention, BinConvention::ConsistentLowerBound);
    }

    #[test]
    #[should_panic(expected = "batch_size must be greater than zero")]
    fn transform_batched_rejects_zero_batch_size() {
        let builder = OptimizedHistogramBuilder::new(8);
        let x = Array2::<f64>::zeros((1, 1));
        let _ = builder.transform_batched(x.view(), 0);
    }
}

//  Helper: 4-pass radix sort for u64 (O(n) with 16-bit radix)
#[inline]
fn radix_sort_u64(arr: &mut [(u64, usize)]) {
    const RADIX_BITS: u32 = 16;
    const RADIX_SIZE: usize = 1 << RADIX_BITS;
    const RADIX_MASK: u64 = (RADIX_SIZE - 1) as u64;

    let mut tmp = vec![(0u64, 0usize); arr.len()];

    for shift in (0..64).step_by(RADIX_BITS as usize) {
        let mut counts = vec![0usize; RADIX_SIZE];

        // Count occurrences
        for &(key, _) in arr.iter() {
            let digit = ((key >> shift) & RADIX_MASK) as usize;
            counts[digit] += 1;
        }

        // Prefix sum
        for i in 1..RADIX_SIZE {
            counts[i] += counts[i - 1];
        }

        // Place elements into tmp
        for &item in arr.iter().rev() {
            let digit = ((item.0 >> shift) & RADIX_MASK) as usize;
            counts[digit] -= 1;
            tmp[counts[digit]] = item;
        }

        // copy tmp back into arr for the next pass
        arr.copy_from_slice(&tmp);
    }
}

#[cfg(test)]
mod phase3_monotone_bins {
    use super::*;
    #[test]
    fn monotone_all_supported_bin_counts() {
        let x: Vec<f64> = (0..100_003).map(|i| i as f64).collect();
        let mut broken = Vec::new();
        for k in 1..=255 {
            let e = OptimizedHistogramBuilder::create_adaptive_bins_static(&x, k);
            if !e.windows(2).all(|w| w[0] <= w[1]) {
                broken.push(k);
            }
            assert!(e.len() <= 256);
            if k % 4 == 0 {
                let mut legacy = Vec::new();
                for i in 0..=k {
                    let q = if i < k / 4 {
                        (i as f64 / (k as f64 / 4.0)) * 0.10
                    } else if i > 3 * k / 4 {
                        0.90 + ((i - 3 * k / 4) as f64 / (k as f64 / 4.0)) * 0.10
                    } else {
                        0.10 + ((i - k / 4) as f64 / (k as f64 / 2.0)) * 0.80
                    };
                    legacy.push(x[((x.len() - 1) as f64 * q).round() as usize]);
                }
                assert_eq!(e, legacy, "legacy divisible-by-four count {k}");
            }
        }
        assert!(broken.is_empty(), "nonmonotone bin counts {:?}", broken);
        for k in 1..=255 {
            let e = OptimizedHistogramBuilder::create_adaptive_bins_static(&x, k);
            assert_eq!(e.first(), x.first());
            assert_eq!(e.last(), x.last());
        }
    }
}

#[cfg(test)]
mod phase3_exact_dedup {
    use super::*;
    #[test]
    fn preserve_small_finite_scale_rank() {
        let x = Array2::from_shape_fn((1000, 1), |(i, _)| i as f64);
        let y = x.mapv(|v| v * 1e-150);
        let mut a = OptimizedHistogramBuilder::new(32);
        let mut b = OptimizedHistogramBuilder::new(32);
        a.fit(x.view());
        b.fit(y.view());
        assert_eq!(a.transform(x.view()), b.transform(y.view()));
    }
    #[test]
    fn preserve_distinct_small_values_with_ties_and_missing() {
        let x = Array2::from_shape_vec(
            (7, 1),
            vec![0.0, -0.0, 0.0, f64::NAN, 1e-150, 2e-150, 2e-150],
        )
        .unwrap();
        let mut b = OptimizedHistogramBuilder::new(32);
        b.fit(x.view());
        assert_eq!(b.bin_edges[0], vec![0.0, 1e-150, 2e-150]);
        let z = b.transform(x.view());
        assert_eq!(z[[0, 0]], z[[1, 0]]);
        assert_eq!(z[[5, 0]], z[[6, 0]]);
    }
}

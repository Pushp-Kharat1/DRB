use ndarray::{Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;

/// A node's immutable index slice and its cached maximum. Safe callers cannot
/// forge the cached maximum, and every raw-pointer kernel checks its own
/// buffer bounds against it before access. No skipped-validation feature is
/// required by the optimized training path.
#[derive(Clone, Copy)]
pub(crate) struct ValidatedIndices<'a> {
    indices: &'a [usize],
    max_idx: Option<usize>,
}

impl<'a> ValidatedIndices<'a> {
    pub(crate) fn new(indices: &'a [usize]) -> Self {
        Self {
            indices,
            max_idx: indices.iter().copied().max(),
        }
    }

    #[inline]
    fn assert_len(self, n: usize) {
        if let Some(max_idx) = self.max_idx {
            if max_idx >= n {
                invalid_sample_index(max_idx, n);
            }
        }
    }
}

/// Map a stored bin value to a histogram slot.
#[inline(always)]
fn bin_index(value: u8, max_bin: usize) -> usize {
    (value as usize).min(max_bin)
}

/// Convert a legacy `i32` bin to the stored `u8` form.
#[inline]
fn saturate_bin(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// In-place gather per-sample `[grad, hess, y, 1.0]` into a pre-allocated/pooled buffer.
pub fn gather_node_stats_into(
    indices: &[usize],
    grad: &[f64],
    hess: &[f64],
    y: &[f64],
    out: &mut Vec<[f64; 4]>,
) {
    gather_node_stats_into_validated(ValidatedIndices::new(indices), grad, hess, y, out)
}

pub(crate) fn gather_node_stats_into_validated(
    checked: ValidatedIndices<'_>,
    grad: &[f64],
    hess: &[f64],
    y: &[f64],
    out: &mut Vec<[f64; 4]>,
) {
    checked.assert_len(grad.len().min(hess.len()).min(y.len()));
    let indices = checked.indices;
    out.clear();
    if out.capacity() < indices.len() {
        out.reserve(indices.len());
    }
    unsafe {
        out.set_len(indices.len());
    }
    for (d, &i) in out.iter_mut().zip(indices) {
        unsafe {
            *d = [
                *grad.get_unchecked(i),
                *hess.get_unchecked(i),
                *y.get_unchecked(i),
                1.0,
            ];
        }
    }
}

/// In-place parallel gather per-sample `[grad, hess, y, 1.0]` into a pre-allocated/pooled buffer.
pub fn gather_node_stats_par_into(
    indices: &[usize],
    grad: &[f64],
    hess: &[f64],
    y: &[f64],
    out: &mut Vec<[f64; 4]>,
) {
    gather_node_stats_par_into_validated(ValidatedIndices::new(indices), grad, hess, y, out)
}

pub(crate) fn gather_node_stats_par_into_validated(
    checked: ValidatedIndices<'_>,
    grad: &[f64],
    hess: &[f64],
    y: &[f64],
    out: &mut Vec<[f64; 4]>,
) {
    checked.assert_len(grad.len().min(hess.len()).min(y.len()));
    let indices = checked.indices;
    out.clear();
    if out.capacity() < indices.len() {
        out.reserve(indices.len());
    }
    unsafe {
        out.set_len(indices.len());
    }
    out.par_chunks_mut(GATHER_CHUNK)
        .zip(indices.par_chunks(GATHER_CHUNK))
        .for_each(|(dst, idx)| {
            for (d, &i) in dst.iter_mut().zip(idx) {
                unsafe {
                    *d = [
                        *grad.get_unchecked(i),
                        *hess.get_unchecked(i),
                        *y.get_unchecked(i),
                        1.0,
                    ];
                }
            }
        });
}

/// Gather per-sample `[grad, hess, y, 1.0]` for one tree node, in `indices`
/// order, so every feature's histogram can read them sequentially instead of
/// re-gathering three random-access arrays per feature. Bounds-checked: this
/// runs once per node, not once per feature.
pub fn gather_node_stats(
    indices: &[usize],
    grad: &[f64],
    hess: &[f64],
    y: &[f64],
) -> Vec<[f64; 4]> {
    let mut out = Vec::with_capacity(indices.len());
    gather_node_stats_into(indices, grad, hess, y, &mut out);
    out
}

/// Chunk size for [`gather_node_stats_par`].
pub const GATHER_CHUNK: usize = 8192;

/// Parallel version of [`gather_node_stats`]. Output position `k` always holds
/// the stats for `indices[k]`: each output chunk is paired with the input
/// chunk at the same offset via `zip` and written in place, so correctness
/// does not depend on the order in which Rayon collects or flattens results.
pub fn gather_node_stats_par(
    indices: &[usize],
    grad: &[f64],
    hess: &[f64],
    y: &[f64],
) -> Vec<[f64; 4]> {
    let mut out = Vec::with_capacity(indices.len());
    gather_node_stats_par_into(indices, grad, hess, y, &mut out);
    out
}

#[cold]
#[inline(never)]
#[cfg(not(feature = "codex-skip-index-validation"))]
fn invalid_sample_index(idx: usize, n_samples: usize) -> ! {
    panic!("Invalid sample index found: {idx} >= n_samples ({n_samples})")
}

#[derive(Debug, Clone)]
pub struct TransposedData {
    pub features: Array2<u8>, // Transposed: (n_features, n_samples), u8 for cache efficiency
    pub n_samples: usize,
    pub n_features: usize,
}

// Single maintained loop body; instantiate scalar and AVX variants.
macro_rules! histogram_vectorized_impl {
    ($name:ident, $sample:path, $stat:path $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
        &self,
        feature_idx: usize,
        checked: ValidatedIndices<'_>,
        grad: &ArrayView1<f64>,
        hess: &ArrayView1<f64>,
        y: &ArrayView1<f64>,
        n_bins: usize,
    ) -> CachedHistogram {
        let indices = checked.indices;
        if n_bins == 0 {
            return CachedHistogram::from_bins(vec![]);
        }

        assert!(
            feature_idx < self.n_features,
            "feature_idx {feature_idx} out of range (n_features = {})",
            self.n_features
        );

        let feature_values = self.get_feature_values(feature_idx);
        let grad_slice = grad.as_slice().unwrap();
        let hess_slice = hess.as_slice().unwrap();
        let y_slice = y.as_slice().unwrap();

        assert_eq!(feature_values.len(), self.n_samples);
        assert!(
            grad_slice.len() >= self.n_samples
                && hess_slice.len() >= self.n_samples
                && y_slice.len() >= self.n_samples,
            "grad/hess/y must have at least n_samples ({}) elements",
            self.n_samples
        );

        let max_bin = n_bins - 1;

        checked.assert_len(self.n_samples);

        // 4 sub-accumulators (bins_0..bins_3) to completely eliminate
        // Read-After-Write (RAW) pipeline dependency stalls on identical bins.
        let mut bins_0 = vec![[0.0f64; 4]; n_bins];
        let mut bins_1 = vec![[0.0f64; 4]; n_bins];
        let mut bins_2 = vec![[0.0f64; 4]; n_bins];
        let mut bins_3 = vec![[0.0f64; 4]; n_bins];

        let p_bins_0 = bins_0.as_mut_ptr();
        let p_bins_1 = bins_1.as_mut_ptr();
        let p_bins_2 = bins_2.as_mut_ptr();
        let p_bins_3 = bins_3.as_mut_ptr();
        let p_feats = feature_values.as_ptr();
        let p_grad = grad_slice.as_ptr();
        let p_hess = hess_slice.as_ptr();
        let p_y = y_slice.as_ptr();

        let mut chunks = indices.chunks_exact(8);
        for chunk in &mut chunks {
            unsafe {
                let idx0 = *chunk.get_unchecked(0);
                let idx1 = *chunk.get_unchecked(1);
                let idx2 = *chunk.get_unchecked(2);
                let idx3 = *chunk.get_unchecked(3);
                let idx4 = *chunk.get_unchecked(4);
                let idx5 = *chunk.get_unchecked(5);
                let idx6 = *chunk.get_unchecked(6);
                let idx7 = *chunk.get_unchecked(7);

                let bin0 = bin_index(*p_feats.add(idx0), max_bin);
                let bin1 = bin_index(*p_feats.add(idx1), max_bin);
                let bin2 = bin_index(*p_feats.add(idx2), max_bin);
                let bin3 = bin_index(*p_feats.add(idx3), max_bin);
                let bin4 = bin_index(*p_feats.add(idx4), max_bin);
                let bin5 = bin_index(*p_feats.add(idx5), max_bin);
                let bin6 = bin_index(*p_feats.add(idx6), max_bin);
                let bin7 = bin_index(*p_feats.add(idx7), max_bin);

                $sample(
                    p_bins_0.add(bin0),
                    *p_grad.add(idx0),
                    *p_hess.add(idx0),
                    *p_y.add(idx0),
                );
                $sample(
                    p_bins_1.add(bin1),
                    *p_grad.add(idx1),
                    *p_hess.add(idx1),
                    *p_y.add(idx1),
                );
                $sample(
                    p_bins_2.add(bin2),
                    *p_grad.add(idx2),
                    *p_hess.add(idx2),
                    *p_y.add(idx2),
                );
                $sample(
                    p_bins_3.add(bin3),
                    *p_grad.add(idx3),
                    *p_hess.add(idx3),
                    *p_y.add(idx3),
                );
                $sample(
                    p_bins_0.add(bin4),
                    *p_grad.add(idx4),
                    *p_hess.add(idx4),
                    *p_y.add(idx4),
                );
                $sample(
                    p_bins_1.add(bin5),
                    *p_grad.add(idx5),
                    *p_hess.add(idx5),
                    *p_y.add(idx5),
                );
                $sample(
                    p_bins_2.add(bin6),
                    *p_grad.add(idx6),
                    *p_hess.add(idx6),
                    *p_y.add(idx6),
                );
                $sample(
                    p_bins_3.add(bin7),
                    *p_grad.add(idx7),
                    *p_hess.add(idx7),
                    *p_y.add(idx7),
                );
            }
        }
        for &idx in chunks.remainder() {
            unsafe {
                let bin = bin_index(*p_feats.add(idx), max_bin);
                $sample(
                    p_bins_0.add(bin),
                    *p_grad.add(idx),
                    *p_hess.add(idx),
                    *p_y.add(idx),
                );
            }
        }

        // Merge 4 sub-accumulators
        for i in 0..n_bins {
            unsafe {
                let p0 = p_bins_0.add(i);
                $stat(p0, &bins_1[i]);
                $stat(p0, &bins_2[i]);
                $stat(p0, &bins_3[i]);
            }
        }

        CachedHistogram::from_bins(bins_0)
    }
    };
}

// Single maintained loop body; instantiate scalar and AVX variants.
macro_rules! histogram_ordered_impl {
    ($name:ident, $sample:path, $stat:path $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
        &self,
        feature_idx: usize,
        checked: ValidatedIndices<'_>,
        stats: &[[f64; 4]],
        n_bins: usize,
    ) -> CachedHistogram {
        let indices = checked.indices;
        if n_bins == 0 {
            return CachedHistogram::from_bins(vec![]);
        }
        assert!(
            feature_idx < self.n_features,
            "feature_idx {feature_idx} out of range (n_features = {})",
            self.n_features
        );
        assert_eq!(
            stats.len(),
            indices.len(),
            "stats must be gathered for the same indices"
        );

        let feature_values = self.get_feature_values(feature_idx);
        assert_eq!(feature_values.len(), self.n_samples);
        let max_bin = n_bins - 1;

        checked.assert_len(self.n_samples);

        // 4 sub-accumulators (bins_0..bins_3) to completely eliminate RAW stalls
        let mut bins_0 = vec![[0.0f64; 4]; n_bins];
        let mut bins_1 = vec![[0.0f64; 4]; n_bins];
        let mut bins_2 = vec![[0.0f64; 4]; n_bins];
        let mut bins_3 = vec![[0.0f64; 4]; n_bins];

        let p_bins_0 = bins_0.as_mut_ptr();
        let p_bins_1 = bins_1.as_mut_ptr();
        let p_bins_2 = bins_2.as_mut_ptr();
        let p_bins_3 = bins_3.as_mut_ptr();
        let p_feats = feature_values.as_ptr();

        let mut idx_chunks = indices.chunks_exact(8);
        let mut stat_chunks = stats.chunks_exact(8);
        for (ic, sc) in (&mut idx_chunks).zip(&mut stat_chunks) {
            unsafe {
                let idx0 = *ic.get_unchecked(0);
                let idx1 = *ic.get_unchecked(1);
                let idx2 = *ic.get_unchecked(2);
                let idx3 = *ic.get_unchecked(3);
                let idx4 = *ic.get_unchecked(4);
                let idx5 = *ic.get_unchecked(5);
                let idx6 = *ic.get_unchecked(6);
                let idx7 = *ic.get_unchecked(7);

                let bin0 = bin_index(*p_feats.add(idx0), max_bin);
                let bin1 = bin_index(*p_feats.add(idx1), max_bin);
                let bin2 = bin_index(*p_feats.add(idx2), max_bin);
                let bin3 = bin_index(*p_feats.add(idx3), max_bin);
                let bin4 = bin_index(*p_feats.add(idx4), max_bin);
                let bin5 = bin_index(*p_feats.add(idx5), max_bin);
                let bin6 = bin_index(*p_feats.add(idx6), max_bin);
                let bin7 = bin_index(*p_feats.add(idx7), max_bin);

                $stat(p_bins_0.add(bin0), sc.get_unchecked(0));
                $stat(p_bins_1.add(bin1), sc.get_unchecked(1));
                $stat(p_bins_2.add(bin2), sc.get_unchecked(2));
                $stat(p_bins_3.add(bin3), sc.get_unchecked(3));
                $stat(p_bins_0.add(bin4), sc.get_unchecked(4));
                $stat(p_bins_1.add(bin5), sc.get_unchecked(5));
                $stat(p_bins_2.add(bin6), sc.get_unchecked(6));
                $stat(p_bins_3.add(bin7), sc.get_unchecked(7));
            }
        }
        for (&idx, st) in idx_chunks.remainder().iter().zip(stat_chunks.remainder()) {
            unsafe {
                let bin = bin_index(*p_feats.add(idx), max_bin);
                $stat(p_bins_0.add(bin), st);
            }
        }

        // Merge sub-accumulators
        for i in 0..n_bins {
            unsafe {
                let p0 = p_bins_0.add(i);
                $stat(p0, &bins_1[i]);
                $stat(p0, &bins_2[i]);
                $stat(p0, &bins_3[i]);
            }
        }

        CachedHistogram::from_bins(bins_0)
    }
    };
}

// Single maintained loop body; instantiate scalar and AVX variants.
macro_rules! histogram_ordered_pair_impl {
    ($name:ident, $sample:path, $stat:path $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
        &self,
        feat_a: usize,
        feat_b: usize,
        checked: ValidatedIndices<'_>,
        stats: &[[f64; 4]],
        n_bins_a: usize,
        n_bins_b: usize,
    ) -> (CachedHistogram, CachedHistogram) {
        let indices = checked.indices;
        if n_bins_a == 0 || n_bins_b == 0 {
            return (
                self.build_histogram_ordered_validated(feat_a, checked, stats, n_bins_a),
                self.build_histogram_ordered_validated(feat_b, checked, stats, n_bins_b),
            );
        }
        assert!(
            feat_a < self.n_features && feat_b < self.n_features,
            "feature indices out of range"
        );
        assert_eq!(stats.len(), indices.len());

        let features_a = self.get_feature_values(feat_a);
        let features_b = self.get_feature_values(feat_b);
        assert_eq!(features_a.len(), self.n_samples);
        assert_eq!(features_b.len(), self.n_samples);
        let p_feats_a = features_a.as_ptr();
        let p_feats_b = features_b.as_ptr();
        let max_bin_a = n_bins_a - 1;
        let max_bin_b = n_bins_b - 1;

        checked.assert_len(self.n_samples);

        let mut a_0 = vec![[0.0f64; 4]; n_bins_a];
        let mut a_1 = vec![[0.0f64; 4]; n_bins_a];
        let mut a_2 = vec![[0.0f64; 4]; n_bins_a];
        let mut a_3 = vec![[0.0f64; 4]; n_bins_a];

        let mut b_0 = vec![[0.0f64; 4]; n_bins_b];
        let mut b_1 = vec![[0.0f64; 4]; n_bins_b];
        let mut b_2 = vec![[0.0f64; 4]; n_bins_b];
        let mut b_3 = vec![[0.0f64; 4]; n_bins_b];

        let pa_0 = a_0.as_mut_ptr();
        let pa_1 = a_1.as_mut_ptr();
        let pa_2 = a_2.as_mut_ptr();
        let pa_3 = a_3.as_mut_ptr();

        let pb_0 = b_0.as_mut_ptr();
        let pb_1 = b_1.as_mut_ptr();
        let pb_2 = b_2.as_mut_ptr();
        let pb_3 = b_3.as_mut_ptr();

        let mut idx_chunks = indices.chunks_exact(8);
        let mut stat_chunks = stats.chunks_exact(8);
        for (ic, sc) in (&mut idx_chunks).zip(&mut stat_chunks) {
            unsafe {
                let idx0 = *ic.get_unchecked(0);
                let idx1 = *ic.get_unchecked(1);
                let idx2 = *ic.get_unchecked(2);
                let idx3 = *ic.get_unchecked(3);
                let idx4 = *ic.get_unchecked(4);
                let idx5 = *ic.get_unchecked(5);
                let idx6 = *ic.get_unchecked(6);
                let idx7 = *ic.get_unchecked(7);

                let ba0 = bin_index(*p_feats_a.add(idx0), max_bin_a);
                let bb0 = bin_index(*p_feats_b.add(idx0), max_bin_b);
                let ba1 = bin_index(*p_feats_a.add(idx1), max_bin_a);
                let bb1 = bin_index(*p_feats_b.add(idx1), max_bin_b);
                let ba2 = bin_index(*p_feats_a.add(idx2), max_bin_a);
                let bb2 = bin_index(*p_feats_b.add(idx2), max_bin_b);
                let ba3 = bin_index(*p_feats_a.add(idx3), max_bin_a);
                let bb3 = bin_index(*p_feats_b.add(idx3), max_bin_b);

                let ba4 = bin_index(*p_feats_a.add(idx4), max_bin_a);
                let bb4 = bin_index(*p_feats_b.add(idx4), max_bin_b);
                let ba5 = bin_index(*p_feats_a.add(idx5), max_bin_a);
                let bb5 = bin_index(*p_feats_b.add(idx5), max_bin_b);
                let ba6 = bin_index(*p_feats_a.add(idx6), max_bin_a);
                let bb6 = bin_index(*p_feats_b.add(idx6), max_bin_b);
                let ba7 = bin_index(*p_feats_a.add(idx7), max_bin_a);
                let bb7 = bin_index(*p_feats_b.add(idx7), max_bin_b);

                let s0 = sc.get_unchecked(0);
                $stat(pa_0.add(ba0), s0);
                $stat(pb_0.add(bb0), s0);

                let s1 = sc.get_unchecked(1);
                $stat(pa_1.add(ba1), s1);
                $stat(pb_1.add(bb1), s1);

                let s2 = sc.get_unchecked(2);
                $stat(pa_2.add(ba2), s2);
                $stat(pb_2.add(bb2), s2);

                let s3 = sc.get_unchecked(3);
                $stat(pa_3.add(ba3), s3);
                $stat(pb_3.add(bb3), s3);

                let s4 = sc.get_unchecked(4);
                $stat(pa_0.add(ba4), s4);
                $stat(pb_0.add(bb4), s4);

                let s5 = sc.get_unchecked(5);
                $stat(pa_1.add(ba5), s5);
                $stat(pb_1.add(bb5), s5);

                let s6 = sc.get_unchecked(6);
                $stat(pa_2.add(ba6), s6);
                $stat(pb_2.add(bb6), s6);

                let s7 = sc.get_unchecked(7);
                $stat(pa_3.add(ba7), s7);
                $stat(pb_3.add(bb7), s7);
            }
        }
        for (&idx, st) in idx_chunks.remainder().iter().zip(stat_chunks.remainder()) {
            unsafe {
                let ba = bin_index(*p_feats_a.add(idx), max_bin_a);
                let bb = bin_index(*p_feats_b.add(idx), max_bin_b);
                $stat(pa_0.add(ba), st);
                $stat(pb_0.add(bb), st);
            }
        }

        // Merge sub-accumulators
        for i in 0..n_bins_a {
            unsafe {
                let p = pa_0.add(i);
                $stat(p, &a_1[i]);
                $stat(p, &a_2[i]);
                $stat(p, &a_3[i]);
            }
        }
        for i in 0..n_bins_b {
            unsafe {
                let p = pb_0.add(i);
                $stat(p, &b_1[i]);
                $stat(p, &b_2[i]);
                $stat(p, &b_3[i]);
            }
        }

        (
            CachedHistogram::from_bins(a_0),
            CachedHistogram::from_bins(b_0),
        )
    }
    };
}

impl TransposedData {
    /// Create TransposedData from already-transposed Array2<u8> produced by histogram_builder.
    /// Input: (n_features, n_samples). Zero copies!
    pub fn from_binned_transposed_u8(features: Array2<u8>) -> Self {
        let (n_features, n_samples) = features.dim();
        Self {
            features,
            n_samples,
            n_features,
        }
    }

    /// Create TransposedData from row-major binned Array2<u8>.
    /// Input: (n_samples, n_features), Output: transposed to (n_features, n_samples).
    pub fn from_binned_u8(binned: Array2<u8>) -> Self {
        Self::from_feature_major(binned.reversed_axes().as_standard_layout().into_owned())
    }

    /// Create TransposedData from binned Array2<i16> produced by histogram_builder.
    /// Input: (n_samples, n_features), Output: transposed to (n_features, n_samples) as u8.
    pub fn from_binned(binned: Array2<i16>) -> Self {
        let binned_u8 = binned.mapv(|v| v.clamp(0, 255) as u8);
        Self::from_feature_major(binned_u8.reversed_axes().as_standard_layout().into_owned())
    }

    /// Create TransposedData from binned ArrayView2<i16> (avoids extra allocation)
    pub fn from_binned_view(binned: ArrayView2<'_, i16>) -> Self {
        let binned_u8 = binned.map(|&v| v.clamp(0, 255) as u8);
        Self::from_feature_major(binned_u8.t().as_standard_layout().into_owned())
    }

    /// Create TransposedData from binned ArrayView2<u8>
    pub fn from_binned_view_u8(binned: ArrayView2<'_, u8>) -> Self {
        Self::from_feature_major(binned.t().as_standard_layout().into_owned())
    }

    /// `features` is already (n_features, n_samples) in standard layout.
    /// Empty inputs keep their real dimensions, e.g. (n_features, 0).
    fn from_feature_major(features: Array2<u8>) -> Self {
        debug_assert!(features.is_standard_layout());
        let (n_features, n_samples) = features.dim();
        Self {
            features,
            n_samples,
            n_features,
        }
    }

    /// Legacy: Create from Vec<Vec<i32>> (deprecated, use from_binned instead)
    #[deprecated(note = "Use from_binned() with Array2<u8> for zero-copy performance")]
    pub fn from_rows(rows: &[Vec<i32>]) -> Self {
        if rows.is_empty() {
            return Self {
                features: Array2::zeros((0, 0)),
                n_samples: 0,
                n_features: 0,
            };
        }

        const BLOCK_SIZE: usize = 64;

        let n_samples = rows.len();
        let n_features = rows[0].len();
        let mut features = Array2::zeros((n_features, n_samples));

        // Block-based transposition for better cache locality
        for feature_block_start in (0..n_features).step_by(BLOCK_SIZE) {
            let feature_block_end = (feature_block_start + BLOCK_SIZE).min(n_features);

            for sample_block_start in (0..n_samples).step_by(BLOCK_SIZE) {
                let sample_block_end = (sample_block_start + BLOCK_SIZE).min(n_samples);

                for sample_idx in sample_block_start..sample_block_end {
                    let row = &rows[sample_idx];
                    for feature_idx in feature_block_start..feature_block_end {
                        if feature_idx < row.len() {
                            features[[feature_idx, sample_idx]] = saturate_bin(row[feature_idx]);
                        }
                    }
                }
            }
        }

        Self {
            features,
            n_samples,
            n_features,
        }
    }

    pub fn get_feature_values(&self, feature_idx: usize) -> &[u8] {
        self.features.row(feature_idx).to_slice().unwrap()
    }

    #[inline]
    pub fn build_histogram_vectorized(
        &self,
        feature_idx: usize,
        indices: &[usize],
        grad: &ArrayView1<f64>,
        hess: &ArrayView1<f64>,
        y: &ArrayView1<f64>,
        n_bins: usize,
    ) -> CachedHistogram {
        self.build_histogram_vectorized_validated(
            feature_idx,
            ValidatedIndices::new(indices),
            grad,
            hess,
            y,
            n_bins,
        )
    }

    #[inline]
    pub(crate) fn build_histogram_vectorized_validated(
        &self,
        feature_idx: usize,
        checked: ValidatedIndices<'_>,
        grad: &ArrayView1<f64>,
        hess: &ArrayView1<f64>,
        y: &ArrayView1<f64>,
        n_bins: usize,
    ) -> CachedHistogram {
        // Dispatch once, before scanning indices and bins.
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx") {
            return unsafe {
                self.build_histogram_vectorized_avx(feature_idx, checked, grad, hess, y, n_bins)
            };
        }
        // Both implementations perform the original input validation.
        unsafe {
            self.build_histogram_vectorized_scalar(feature_idx, checked, grad, hess, y, n_bins)
        }
    }

    histogram_vectorized_impl!(
        build_histogram_vectorized_scalar,
        crate::histogram_scalar::add_sample,
        crate::histogram_scalar::add_stat
    );
    #[cfg(target_arch = "x86_64")]
    histogram_vectorized_impl!(build_histogram_vectorized_avx, crate::histogram_avx::add_sample_avx_impl, crate::histogram_avx::add_stat_avx, #[target_feature(enable = "avx")]);

    /// Build one feature's histogram from stats pre-gathered by
    /// [`gather_node_stats`] for the same `indices`. Use this when building
    /// histograms for many features over the same node: the random-access
    /// reads drop from four per sample per feature to one.
    #[inline]
    pub fn build_histogram_ordered(
        &self,
        feature_idx: usize,
        indices: &[usize],
        stats: &[[f64; 4]],
        n_bins: usize,
    ) -> CachedHistogram {
        self.build_histogram_ordered_validated(
            feature_idx,
            ValidatedIndices::new(indices),
            stats,
            n_bins,
        )
    }

    #[inline]
    pub(crate) fn build_histogram_ordered_validated(
        &self,
        feature_idx: usize,
        checked: ValidatedIndices<'_>,
        stats: &[[f64; 4]],
        n_bins: usize,
    ) -> CachedHistogram {
        // Dispatch once, before scanning indices and bins.
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx") {
            return unsafe {
                self.build_histogram_ordered_avx(feature_idx, checked, stats, n_bins)
            };
        }
        // Both implementations perform the original input validation.
        unsafe { self.build_histogram_ordered_scalar(feature_idx, checked, stats, n_bins) }
    }

    histogram_ordered_impl!(
        build_histogram_ordered_scalar,
        crate::histogram_scalar::add_sample,
        crate::histogram_scalar::add_stat
    );
    #[cfg(target_arch = "x86_64")]
    histogram_ordered_impl!(build_histogram_ordered_avx, crate::histogram_avx::add_sample_avx_impl, crate::histogram_avx::add_stat_avx, #[target_feature(enable = "avx")]);

    /// Build two features' histograms simultaneously in a single pass over `indices` and `stats`.
    /// Reading `stats` and `indices` once for two features cuts memory bus streaming traffic in half!
    #[inline]
    pub fn build_histogram_ordered_pair(
        &self,
        feat_a: usize,
        feat_b: usize,
        indices: &[usize],
        stats: &[[f64; 4]],
        n_bins_a: usize,
        n_bins_b: usize,
    ) -> (CachedHistogram, CachedHistogram) {
        self.build_histogram_ordered_pair_validated(
            feat_a,
            feat_b,
            ValidatedIndices::new(indices),
            stats,
            n_bins_a,
            n_bins_b,
        )
    }

    #[inline]
    pub(crate) fn build_histogram_ordered_pair_validated(
        &self,
        feat_a: usize,
        feat_b: usize,
        checked: ValidatedIndices<'_>,
        stats: &[[f64; 4]],
        n_bins_a: usize,
        n_bins_b: usize,
    ) -> (CachedHistogram, CachedHistogram) {
        // Dispatch once, before scanning indices and bins.
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx") {
            return unsafe {
                self.build_histogram_ordered_pair_avx(
                    feat_a, feat_b, checked, stats, n_bins_a, n_bins_b,
                )
            };
        }
        // Both implementations perform the original input validation.
        unsafe {
            self.build_histogram_ordered_pair_scalar(
                feat_a, feat_b, checked, stats, n_bins_a, n_bins_b,
            )
        }
    }

    histogram_ordered_pair_impl!(
        build_histogram_ordered_pair_scalar,
        crate::histogram_scalar::add_sample,
        crate::histogram_scalar::add_stat
    );
    #[cfg(target_arch = "x86_64")]
    histogram_ordered_pair_impl!(build_histogram_ordered_pair_avx, crate::histogram_avx::add_sample_avx_impl, crate::histogram_avx::add_stat_avx, #[target_feature(enable = "avx")]);
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct CachedHistogram {
    pub bins: Vec<[f64; 4]>,
}

impl CachedHistogram {
    pub fn new(grad: Vec<f64>, hess: Vec<f64>, y: Vec<f64>, count: Vec<f64>) -> Self {
        let n = grad.len();
        assert!(
            hess.len() == n && y.len() == n && count.len() == n,
            "histogram length mismatch in CachedHistogram::new"
        );
        let mut bins = Vec::with_capacity(n);
        for i in 0..n {
            bins.push([grad[i], hess[i], y[i], count[i]]);
        }
        Self { bins }
    }

    #[inline(always)]
    pub fn from_bins(bins: Vec<[f64; 4]>) -> Self {
        Self { bins }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.bins.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.bins.is_empty()
    }

    #[inline(always)]
    pub fn as_bins(&self) -> &[[f64; 4]] {
        &self.bins
    }

    pub fn build_vectorized(
        transposed_data: &TransposedData,
        y: &ArrayView1<f64>,
        grad: &ArrayView1<f64>,
        hess: &ArrayView1<f64>,
        indices: &[usize],
        feature_idx: usize,
        n_bins: usize,
    ) -> Self {
        transposed_data.build_histogram_vectorized(feature_idx, indices, grad, hess, y, n_bins)
    }

    /// Fast subtraction (parent - sibling = other_child)
    /// Operates on contiguous [f64; 4] bins (vectorized with AVX-256).
    #[inline]
    pub fn subtract(&self, other: &Self) -> Self {
        let n = self.bins.len();
        assert_eq!(n, other.bins.len(), "histogram length mismatch in subtract");

        let mut out = vec![[0.0f64; 4]; n];
        let self_slice = &self.bins;
        let other_slice = &other.bins;

        for i in 0..n {
            let s = self_slice[i];
            let o = other_slice[i];
            out[i] = [s[0] - o[0], s[1] - o[1], s[2] - o[2], s[3] - o[3]];
        }

        Self { bins: out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array1};

    fn sample() -> TransposedData {
        // 4 samples x 2 features
        TransposedData::from_binned(array![[0i16, 1], [1, 1], [2, 0], [1, 0]])
    }

    #[test]
    fn transposes_layout() {
        let t = sample();
        assert_eq!((t.n_features, t.n_samples), (2, 4));
        assert_eq!(t.get_feature_values(0), &[0, 1, 2, 1]);
        assert_eq!(t.get_feature_values(1), &[1, 1, 0, 0]);
    }

    #[test]
    fn histogram_matches_naive() {
        let n = 37; // exercises both the 8x unrolled loop and the tail
        let binned = Array2::from_shape_fn((n, 1), |(i, _)| (i % 5) as i16);
        let t = TransposedData::from_binned(binned);
        let g = Array1::from_shape_fn(n, |i| i as f64 * 0.5);
        let h = Array1::from_shape_fn(n, |i| 1.0 + i as f64);
        let y = Array1::from_shape_fn(n, |i| (i % 2) as f64);
        let idx: Vec<usize> = (0..n).rev().collect();
        let hist = t.build_histogram_vectorized(0, &idx, &g.view(), &h.view(), &y.view(), 5);
        for b in 0..5 {
            let members: Vec<usize> = (0..n).filter(|i| i % 5 == b).collect();
            assert_eq!(hist.bins[b][3], members.len() as f64);
            assert_eq!(hist.bins[b][0], members.iter().map(|&i| g[i]).sum::<f64>());
            assert_eq!(hist.bins[b][1], members.iter().map(|&i| h[i]).sum::<f64>());
            assert_eq!(hist.bins[b][2], members.iter().map(|&i| y[i]).sum::<f64>());
        }
    }

    #[test]
    #[should_panic(expected = "Invalid sample index")]
    fn rejects_out_of_range_index() {
        let t = sample();
        let v = Array1::<f64>::zeros(4);
        t.build_histogram_vectorized(0, &[0, 4], &v.view(), &v.view(), &v.view(), 3);
    }

    #[test]
    #[should_panic(expected = "at least n_samples")]
    fn rejects_short_gradients() {
        let t = sample();
        let v = Array1::<f64>::zeros(4);
        let short = Array1::<f64>::zeros(2);
        t.build_histogram_vectorized(0, &[0], &short.view(), &v.view(), &v.view(), 3);
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn subtract_rejects_mismatched_lengths() {
        let a = CachedHistogram::new(vec![1.0; 5], vec![1.0; 5], vec![1.0; 5], vec![1.0; 5]);
        let b = CachedHistogram::new(vec![1.0; 3], vec![1.0; 3], vec![1.0; 3], vec![1.0; 3]);
        a.subtract(&b);
    }

    #[test]
    fn subtract_roundtrip() {
        let p = CachedHistogram::new(vec![5.0; 6], vec![4.0; 6], vec![3.0; 6], vec![2.0; 6]);
        let c = CachedHistogram::new(vec![1.0; 6], vec![1.0; 6], vec![1.0; 6], vec![1.0; 6]);
        let d = p.subtract(&c);
        assert!(d.bins.iter().all(|b| b[0] == 4.0 && b[3] == 1.0));
    }

    #[test]
    fn bin_index_clamps_to_max_bin() {
        assert_eq!(bin_index(3, 4), 3);
        assert_eq!(bin_index(4, 4), 4);
        assert_eq!(bin_index(9, 4), 4);
        assert_eq!(bin_index(255, 4), 4);
    }

    #[test]
    fn constructors_normalize_negative_bins() {
        let b = array![[-1i16, 3], [i16::MIN, -7], [2, 0]];
        let a = TransposedData::from_binned(b.clone());
        let v = TransposedData::from_binned_view(b.view());
        assert_eq!(a.features, array![[0u8, 0, 2], [3, 0, 0]]);
        assert_eq!(a.features, v.features);
    }

    #[test]
    fn rejects_bad_index_in_unrolled_and_tail_loops() {
        let n = 20;
        let t = TransposedData::from_binned(Array2::<i16>::zeros((n, 1)));
        let v = Array1::<f64>::zeros(n);
        // position 3 is inside the 8x block, position 17 is in the tail
        for pos in [3usize, 17] {
            let mut idx: Vec<usize> = (0..18).collect();
            idx[pos] = n;
            let r = std::panic::catch_unwind(|| {
                t.build_histogram_vectorized(0, &idx, &v.view(), &v.view(), &v.view(), 2)
            });
            assert!(r.is_err(), "bad index at {pos} accepted");
        }
    }

    #[test]
    fn histogram_negative_and_overflow_bins() {
        // bins: -1 -> 0, 7 -> 2 (n_bins = 3), 1 -> 1
        let t = TransposedData::from_binned(array![[-1i16], [7], [1], [-5]]);
        let g = array![1.0, 10.0, 100.0, 1000.0];
        let ones = Array1::<f64>::ones(4);
        let hist = t.build_histogram_vectorized(
            0,
            &[0, 1, 2, 3],
            &g.view(),
            &ones.view(),
            &ones.view(),
            3,
        );
        assert_eq!(
            hist.bins.iter().map(|b| b[0]).collect::<Vec<_>>(),
            vec![1001.0, 100.0, 10.0]
        );
        assert_eq!(
            hist.bins.iter().map(|b| b[3]).collect::<Vec<_>>(),
            vec![2.0, 1.0, 1.0]
        );
    }

    #[test]
    fn zero_samples_keeps_feature_count() {
        let t = TransposedData::from_binned(Array2::<i16>::zeros((0, 5)));
        assert_eq!((t.n_features, t.n_samples), (5, 0));
        assert_eq!(t.features.dim(), (5, 0));
        assert!(t.get_feature_values(4).is_empty());
        let e = Array1::<f64>::zeros(0);
        let hist = t.build_histogram_vectorized(2, &[], &e.view(), &e.view(), &e.view(), 4);
        assert_eq!(
            hist.bins.iter().map(|b| b[3]).collect::<Vec<_>>(),
            vec![0.0; 4]
        );
    }

    #[test]
    fn zero_features_keeps_sample_count() {
        let t = TransposedData::from_binned_view(Array2::<i16>::zeros((7, 0)).view());
        assert_eq!((t.n_features, t.n_samples), (0, 7));
        assert_eq!(t.features.dim(), (0, 7));
    }

    #[test]
    fn owned_and_view_paths_agree() {
        let b = Array2::from_shape_fn((13, 6), |(i, j)| (i * 7 + j) as i16);
        let a = TransposedData::from_binned(b.clone());
        let v = TransposedData::from_binned_view(b.view());
        assert_eq!(a.features, v.features);
        assert_eq!(a.features, b.mapv(|v| v as u8).t());
        assert!(a.features.is_standard_layout());
    }

    #[test]
    #[should_panic(expected = "feature_idx 2 out of range")]
    fn rejects_invalid_feature_index() {
        let t = sample();
        let v = Array1::<f64>::zeros(4);
        t.build_histogram_vectorized(2, &[0], &v.view(), &v.view(), &v.view(), 3);
    }

    #[test]
    fn rejects_each_short_input() {
        let t = sample();
        let ok = Array1::<f64>::zeros(4);
        let short = Array1::<f64>::zeros(3);
        for which in 0..3 {
            let (g, h, y) = match which {
                0 => (&short, &ok, &ok),
                1 => (&ok, &short, &ok),
                _ => (&ok, &ok, &short),
            };
            let r = std::panic::catch_unwind(|| {
                t.build_histogram_vectorized(0, &[0], &g.view(), &h.view(), &y.view(), 3)
            });
            assert!(r.is_err(), "short input #{which} was accepted");
        }
    }

    #[test]
    fn new_rejects_each_mismatched_field() {
        let full = || (vec![1.0; 5], vec![1.0; 5], vec![1.0; 5], vec![1.0; 5]);
        let short = vec![1.0; 3];
        for field in 0..4 {
            let (mut g, mut h, mut y, mut c) = full();
            match field {
                0 => g = short.clone(),
                1 => h = short.clone(),
                2 => y = short.clone(),
                _ => c = short.clone(),
            }
            let r = std::panic::catch_unwind(|| {
                CachedHistogram::new(g, h, y, c);
            });
            assert!(r.is_err(), "mismatch field={field} was accepted");
        }
    }

    #[test]
    #[allow(deprecated)]
    fn from_rows_normalizes_like_other_constructors() {
        let rows = vec![
            vec![-1, 3],
            vec![i32::MIN, 40_000],
            vec![2, i16::MAX as i32],
        ];
        let t = TransposedData::from_rows(&rows);
        assert_eq!(t.features, array![[0u8, 0, 2], [3, 255, 255]]);
        let from_binned = TransposedData::from_binned(array![[-1i16, 3], [i16::MIN, 0], [2, 0]]);
        assert_eq!(t.features.row(0), from_binned.features.row(0));
        // negative -> bin 0, saturated -> last bin
        let ones = Array1::<f64>::ones(3);
        let h0 = t.build_histogram_vectorized(
            0,
            &[0, 1, 2],
            &ones.view(),
            &ones.view(),
            &ones.view(),
            3,
        );
        assert_eq!(
            h0.bins.iter().map(|b| b[3]).collect::<Vec<_>>(),
            vec![2.0, 0.0, 1.0]
        );
        let h1 = t.build_histogram_vectorized(
            1,
            &[0, 1, 2],
            &ones.view(),
            &ones.view(),
            &ones.view(),
            4,
        );
        assert_eq!(
            h1.bins.iter().map(|b| b[3]).collect::<Vec<_>>(),
            vec![0.0, 0.0, 0.0, 3.0]
        );
    }

    fn random_case(
        n: usize,
        nb: usize,
        seed: u64,
    ) -> (
        TransposedData,
        Array1<f64>,
        Array1<f64>,
        Array1<f64>,
        Vec<usize>,
    ) {
        let mut s = seed;
        let mut next = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as usize
        };
        let t = TransposedData::from_binned(Array2::from_shape_fn((n, 3), |_| {
            (next() % (nb + 2)) as i16
        }));
        let g = Array1::from_shape_fn(n, |_| (next() % 1000) as f64 / 7.0 - 50.0);
        let h = Array1::from_shape_fn(n, |_| (next() % 1000) as f64 / 13.0);
        let y = Array1::from_shape_fn(n, |_| (next() % 2) as f64);
        let idx: Vec<usize> = (0..n).filter(|_| next() % 3 != 0).collect();
        (t, g, h, y, idx)
    }

    #[test]
    fn dispatched_histogram_backends_preserve_exact_bits() {
        fn equal_bits(a: &CachedHistogram, b: &CachedHistogram) {
            assert_eq!(a.bins.len(), b.bins.len());
            for (u, v) in a.bins.iter().zip(&b.bins) {
                for i in 0..4 {
                    assert_eq!(u[i].to_bits(), v[i].to_bits());
                }
            }
        }
        for &(n, nb) in &[(0, 0), (0, 4), (5, 1), (37, 5), (1000, 32), (4099, 2)] {
            let (t, g, h, y, idx) = random_case(n, nb, n as u64 + 42);
            let checked = ValidatedIndices::new(&idx);
            let stats = gather_node_stats(
                &idx,
                g.as_slice().unwrap(),
                h.as_slice().unwrap(),
                y.as_slice().unwrap(),
            );
            unsafe {
                let a = t.build_histogram_vectorized_scalar(
                    0,
                    checked,
                    &g.view(),
                    &h.view(),
                    &y.view(),
                    nb,
                );
                let b = t.build_histogram_ordered_scalar(0, checked, &stats, nb);
                let (c, d) =
                    t.build_histogram_ordered_pair_scalar(0, 1, checked, &stats, nb, nb + 1);
                equal_bits(&a, &b);
                equal_bits(&b, &c);
                equal_bits(
                    &d,
                    &t.build_histogram_ordered_scalar(1, checked, &stats, nb + 1),
                );
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx") {
                    equal_bits(
                        &a,
                        &t.build_histogram_vectorized_avx(
                            0,
                            checked,
                            &g.view(),
                            &h.view(),
                            &y.view(),
                            nb,
                        ),
                    );
                    equal_bits(&b, &t.build_histogram_ordered_avx(0, checked, &stats, nb));
                    let (e, f) =
                        t.build_histogram_ordered_pair_avx(0, 1, checked, &stats, nb, nb + 1);
                    equal_bits(&c, &e);
                    equal_bits(&d, &f);
                }
            }
        }
    }

    #[test]
    fn cached_validation_checks_each_consumer_bound() {
        let idx = [0usize, 4];
        let token = ValidatedIndices::new(&idx);
        let t = sample(); // four samples, max index 4 is invalid.
        let stats = [[1.0; 4]; 2];
        assert!(std::panic::catch_unwind(|| {
            t.build_histogram_ordered_validated(0, token, &stats, 3);
        })
        .is_err());
        assert!(std::panic::catch_unwind(|| {
            t.build_histogram_ordered_pair_validated(0, 1, token, &stats, 3, 3);
        })
        .is_err());
        let g = [0.0; 5];
        let h = [1.0; 4];
        let y = [1.0; 5];
        assert!(std::panic::catch_unwind(|| {
            let mut out = vec![];
            gather_node_stats_par_into_validated(token, &g, &h, &y, &mut out);
        })
        .is_err());
    }

    #[test]
    fn pair_rejects_inconsistent_declared_sample_dimension() {
        let mut t = sample();
        t.n_samples = 100;
        // Actual features contain four values; a public mutable metadata field
        // must not cause unchecked access beyond that row.
        let stats = [[1.0; 4]];
        assert!(std::panic::catch_unwind(|| {
            t.build_histogram_ordered_pair(0, 1, &[99], &stats, 4, 4);
        })
        .is_err());
    }

    #[test]
    fn ordered_matches_vectorized_bit_for_bit() {
        for &(n, nb) in &[(0usize, 4usize), (5, 1), (37, 5), (1000, 32), (4099, 2)] {
            let (t, g, h, y, idx) = random_case(n, nb, n as u64 + 1);
            let stats = gather_node_stats(
                &idx,
                g.as_slice().unwrap(),
                h.as_slice().unwrap(),
                y.as_slice().unwrap(),
            );
            for f in 0..3 {
                let a = t.build_histogram_vectorized(f, &idx, &g.view(), &h.view(), &y.view(), nb);
                let b = t.build_histogram_ordered(f, &idx, &stats, nb);
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn ordered_rejects_bad_inputs() {
        let (t, g, h, y, idx) = random_case(50, 4, 9);
        let stats = gather_node_stats(
            &idx,
            g.as_slice().unwrap(),
            h.as_slice().unwrap(),
            y.as_slice().unwrap(),
        );
        assert!(
            std::panic::catch_unwind(|| t.build_histogram_ordered(3, &idx, &stats, 4)).is_err()
        );
        assert!(
            std::panic::catch_unwind(|| t.build_histogram_ordered(0, &idx[1..], &stats, 4))
                .is_err()
        );
        for pos in [2usize, idx.len() - 1] {
            let mut bad = idx.clone();
            bad[pos] = 50;
            assert!(
                std::panic::catch_unwind(|| t.build_histogram_ordered(0, &bad, &stats, 4)).is_err()
            );
        }
        // gather itself is bounds-checked
        assert!(std::panic::catch_unwind(|| gather_node_stats(
            &[50],
            g.as_slice().unwrap(),
            h.as_slice().unwrap(),
            y.as_slice().unwrap()
        ))
        .is_err());
    }

    /// Distinct, position-dependent values so any misplaced element is caught.
    fn distinct_inputs(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let g = (0..n).map(|i| i as f64 + 0.25).collect();
        let h = (0..n).map(|i| -(i as f64) - 0.5).collect();
        let y = (0..n).map(|i| (i as f64) * 3.0 + 0.125).collect();
        (g, h, y)
    }

    #[test]
    fn parallel_gather_matches_sequential_across_chunk_boundaries() {
        let n = 100_000;
        let (g, h, y) = distinct_inputs(n);
        // A non-monotonic permutation-like order, so chunk misplacement or
        // within-chunk reordering cannot accidentally line up.
        let perm: Vec<usize> = (0..n).map(|k| (k * 7919 + 13) % n).collect();
        let c = GATHER_CHUNK;
        for len in [0, 1, c - 1, c, c + 1, 3 * c + 17, n] {
            let idx = &perm[..len];
            let seq = gather_node_stats(idx, &g, &h, &y);
            let par = pool(4).install(|| gather_node_stats_par(idx, &g, &h, &y));
            assert_eq!(par, seq, "len {len}");
            for (k, &i) in idx.iter().enumerate() {
                assert_eq!(par[k], [g[i], h[i], y[i], 1.0]);
            }
        }
    }

    #[test]
    fn parallel_gather_is_bounds_checked() {
        let (g, h, y) = distinct_inputs(10);
        let r = std::panic::catch_unwind(|| gather_node_stats_par(&[0, 10], &g, &h, &y));
        assert!(r.is_err());
    }

    pub(crate) fn pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }
}

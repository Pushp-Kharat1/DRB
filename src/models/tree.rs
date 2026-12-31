// Decision tree implementation with histogram-based splitting
// OPTIMIZED VERSION with ~30-40% speed improvement

use crate::metrics::calculate_shannon_entropy;
use crate::optimized_data::{
    gather_node_stats_into, gather_node_stats_par_into, CachedHistogram, TransposedData,
};
use crate::profiler::{add_time, profile_start, GLOBAL_PROFILER};
use ndarray::ArrayView1;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
#[cfg(any(test, not(feature = "restricted")))]
use std::collections::HashSet;
#[cfg(feature = "codex-node-order-instrumentation")]
use std::fs::{File, OpenOptions};
#[cfg(feature = "codex-node-order-instrumentation")]
use std::io::{BufWriter, Write};
#[cfg(feature = "codex-node-order-instrumentation")]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "codex-node-order-instrumentation")]
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "codex-node-order-instrumentation")]
static NODE_ORDER_EVENT: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "codex-node-order-instrumentation")]
static NODE_ORDER_WRITER: OnceLock<Mutex<BufWriter<File>>> = OnceLock::new();

#[cfg(feature = "codex-node-order-instrumentation")]
fn record_node_index_order(node_id: usize, depth: usize, indices: &[usize]) {
    if std::env::var_os("PKBOOST_INDEX_ORDER_CSV").is_none() {
        return;
    }

    let writer = NODE_ORDER_WRITER.get_or_init(|| {
        let path = std::env::var_os("PKBOOST_INDEX_ORDER_CSV")
            .expect("PKBOOST_INDEX_ORDER_CSV disappeared during node profiling");
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .expect("could not create node-order CSV");
        writeln!(file, "run_tag,event_id,node_id,depth,node_size,monotonic_steps,step_count,monotonic_fraction,mean_abs_gap,median_abs_gap")
            .expect("could not write node-order CSV header");
        Mutex::new(BufWriter::new(file))
    });

    let mut gaps = Vec::with_capacity(indices.len().saturating_sub(1));
    let mut monotonic_steps = 0usize;
    for pair in indices.windows(2) {
        monotonic_steps += usize::from(pair[0] <= pair[1]);
        gaps.push(pair[0].abs_diff(pair[1]));
    }
    let step_count = gaps.len();
    let monotonic_fraction = if step_count == 0 {
        1.0
    } else {
        monotonic_steps as f64 / step_count as f64
    };
    let mean_abs_gap = if step_count == 0 {
        0.0
    } else {
        gaps.iter().map(|&gap| gap as f64).sum::<f64>() / step_count as f64
    };
    let median_abs_gap = if step_count == 0 {
        0.0
    } else {
        let mid = step_count / 2;
        let upper = *gaps.select_nth_unstable(mid).1;
        if step_count % 2 == 1 {
            upper as f64
        } else {
            let lower = *gaps[..mid]
                .iter()
                .max()
                .expect("even gap set has lower half") as f64;
            (lower + upper as f64) / 2.0
        }
    };
    let run_tag = std::env::var("PKBOOST_INDEX_ORDER_TAG")
        .unwrap_or_default()
        .replace(',', "_");
    let event_id = NODE_ORDER_EVENT.fetch_add(1, Ordering::Relaxed);
    let mut output = writer.lock().expect("node-order writer mutex poisoned");
    writeln!(
        output,
        "{run_tag},{event_id},{node_id},{depth},{},{monotonic_steps},{step_count},{monotonic_fraction:.8},{mean_abs_gap:.4},{median_abs_gap:.4}",
        indices.len()
    )
    .expect("could not append node-order CSV row");
}
#[cfg(feature = "codex-node-order-instrumentation")]
pub fn flush_node_order_profile() -> std::io::Result<()> {
    if let Some(writer) = NODE_ORDER_WRITER.get() {
        writer
            .lock()
            .expect("node-order writer mutex poisoned")
            .flush()?;
    }
    Ok(())
}
#[derive(Debug, Clone, Copy)]
pub struct HistSplitResult {
    pub best_gain: f64,
    pub best_bin_idx: i16,
}

impl Default for HistSplitResult {
    fn default() -> Self {
        Self {
            best_gain: f64::NEG_INFINITY,
            best_bin_idx: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "restricted", serde(deny_unknown_fields))]
pub struct OptimizedTreeShannon {
    max_depth: usize,
    // Struct of Arrays (SoA) - excellent for cache locality
    #[cfg_attr(
        feature = "restricted",
        serde(deserialize_with = "crate::restricted::decode::bounded::<_,_,131072>")
    )]
    node_types: Vec<u8>,
    #[cfg_attr(
        feature = "restricted",
        serde(deserialize_with = "crate::restricted::decode::bounded::<_,_,131072>")
    )]
    leaf_values: Vec<f64>,
    #[cfg_attr(
        feature = "restricted",
        serde(deserialize_with = "crate::restricted::decode::bounded::<_,_,131072>")
    )]
    split_features: Vec<usize>,
    #[cfg_attr(
        feature = "restricted",
        serde(deserialize_with = "crate::restricted::decode::bounded::<_,_,131072>")
    )]
    split_thresholds: Vec<i16>,
    #[cfg_attr(
        feature = "restricted",
        serde(deserialize_with = "crate::restricted::decode::bounded::<_,_,131072>")
    )]
    left_children: Vec<usize>,
    #[cfg_attr(
        feature = "restricted",
        serde(deserialize_with = "crate::restricted::decode::bounded::<_,_,131072>")
    )]
    right_children: Vec<usize>,
    #[cfg_attr(
        feature = "restricted",
        serde(deserialize_with = "crate::restricted::decode::bounded::<_,_,4096>")
    )]
    pub feature_indices: Vec<usize>,
}

// Keep aligned target and derivative inputs in one borrowed group.
pub(crate) struct TrainingRows<T> {
    pub(crate) y: T,
    pub(crate) grad: T,
    pub(crate) hess: T,
}

impl OptimizedTreeShannon {
    pub fn new(max_depth: usize) -> Self {
        let max_nodes = 2_usize.pow(max_depth as u32 + 1);
        Self {
            max_depth,
            node_types: vec![0; max_nodes],
            leaf_values: vec![0.0; max_nodes],
            split_features: vec![0; max_nodes],
            split_thresholds: vec![0; max_nodes],
            left_children: vec![0; max_nodes],
            right_children: vec![0; max_nodes],
            feature_indices: Vec::new(),
        }
    }

    /// Scale terminal values so an adaptive tree can be stored under the
    /// ensemble's single learning-rate coefficient without changing that coefficient.
    pub(crate) fn scale_leaf_values(&mut self, factor: f64) {
        for (kind, value) in self.node_types.iter().zip(self.leaf_values.iter_mut()) {
            if *kind == 1 {
                *value *= factor;
            }
        }
    }

    #[inline(always)]
    fn set_leaf(&mut self, node_idx: usize, value: f64) {
        self.node_types[node_idx] = 1;
        self.leaf_values[node_idx] = value;
    }

    #[inline(always)]
    fn set_split(
        &mut self,
        node_idx: usize,
        feature: usize,
        threshold: i16,
        left_child: usize,
        right_child: usize,
    ) {
        self.node_types[node_idx] = 2;
        self.split_features[node_idx] = feature;
        self.split_thresholds[node_idx] = threshold;
        self.left_children[node_idx] = left_child;
        self.right_children[node_idx] = right_child;
    }

    #[inline(always)]
    #[cfg(any(test, not(feature = "restricted")))]
    pub fn predict_single(&self, x_binned_row: &[i16]) -> f64 {
        let mut current_node_index = 0;

        loop {
            match self.node_types[current_node_index] {
                1 => return self.leaf_values[current_node_index],
                2 => {
                    let feature = self.split_features[current_node_index];
                    let threshold = self.split_thresholds[current_node_index];
                    let feature_value = x_binned_row.get(feature).copied().unwrap_or(0);

                    current_node_index = if feature_value <= threshold {
                        self.left_children[current_node_index]
                    } else {
                        self.right_children[current_node_index]
                    };
                }
                _ => return 0.0,
            }
        }
    }

    #[inline(always)]
    pub fn predict_from_transposed(
        &self,
        transposed_data: &TransposedData,
        sample_idx: usize,
    ) -> f64 {
        let mut current_node_index = 0;

        loop {
            match self.node_types[current_node_index] {
                1 => return self.leaf_values[current_node_index],
                2 => {
                    let feature = self.split_features[current_node_index];
                    let threshold = self.split_thresholds[current_node_index];

                    let feature_value = if feature < transposed_data.n_features
                        && sample_idx < transposed_data.n_samples
                    {
                        transposed_data.features[[feature, sample_idx]] as i16
                    } else {
                        0
                    };

                    current_node_index = if feature_value <= threshold {
                        self.left_children[current_node_index]
                    } else {
                        self.right_children[current_node_index]
                    };
                }
                _ => return 0.0,
            }
        }
    }

    // OPTIMIZATION: Batch prediction with SIMD-friendly memory access
    #[cfg(any(test, not(feature = "restricted")))]
    pub fn predict_batch(
        &self,
        transposed_data: &TransposedData,
        sample_indices: &[usize],
    ) -> Vec<f64> {
        // Use parallelism for medium to large batches
        if sample_indices.len() >= 500 {
            sample_indices
                .par_iter()
                .map(|&sample_idx| self.predict_from_transposed(transposed_data, sample_idx))
                .collect()
        } else {
            sample_indices
                .iter()
                .map(|&sample_idx| self.predict_from_transposed(transposed_data, sample_idx))
                .collect()
        }
    }

    #[cfg(any(test, not(feature = "restricted")))]
    pub fn count_splits_on_features(&self, features: &[usize]) -> usize {
        let feature_set: HashSet<_> = features.iter().copied().collect();
        self.node_types
            .iter()
            .enumerate()
            .filter(|(idx, &node_type)| {
                node_type == 2 && feature_set.contains(&self.split_features[*idx])
            })
            .count()
    }

    pub fn count_total_splits(&self) -> usize {
        self.node_types.iter().filter(|&&t| t == 2).count()
    }

    #[cfg(any(test, not(feature = "restricted")))]
    pub fn feature_dependency_score(&self, features: &[usize]) -> f64 {
        let total = self.count_total_splits();
        if total == 0 {
            return 0.0;
        }
        let dependent = self.count_splits_on_features(features);
        dependent as f64 / total as f64
    }

    pub fn get_used_features(&self) -> Vec<usize> {
        let mut features = Vec::new();
        for (idx, &node_type) in self.node_types.iter().enumerate() {
            if node_type == 2 {
                let feature = self.split_features[idx];
                if !features.contains(&feature) {
                    features.push(feature);
                }
            }
        }
        features
    }

    #[cfg(any(test, not(feature = "restricted")))]
    pub fn fit_optimized(
        &mut self,
        transposed_data: &TransposedData,
        y: &[f64],
        grad: &[f64],
        hess: &[f64],
        sample_indices: &[usize],
        feature_indices: &[usize],
        params: &TreeParams,
    ) {
        self.fit_optimized_internal(
            transposed_data,
            TrainingRows { y, grad, hess },
            sample_indices,
            feature_indices,
            params,
            None,
        );
    }

    #[cfg(any(test, not(feature = "restricted")))]
    pub fn fit_optimized_with_predictions(
        &mut self,
        transposed_data: &TransposedData,
        y: &[f64],
        grad: &[f64],
        hess: &[f64],
        sample_indices: &[usize],
        feature_indices: &[usize],
        params: &TreeParams,
        tree_preds: &mut [f64],
    ) {
        self.fit_optimized_internal(
            transposed_data,
            TrainingRows { y, grad, hess },
            sample_indices,
            feature_indices,
            params,
            Some(tree_preds),
        );
    }

    pub(crate) fn fit_optimized_internal(
        &mut self,
        transposed_data: &TransposedData,
        rows: TrainingRows<&[f64]>,
        sample_indices: &[usize],
        feature_indices: &[usize],
        params: &TreeParams,
        mut tree_preds: Option<&mut [f64]>,
    ) {
        let TrainingRows { y, grad, hess } = rows;
        if transposed_data.n_samples == 0 || sample_indices.is_empty() {
            return;
        }

        self.feature_indices = feature_indices
            .iter()
            .filter(|&&idx| idx < transposed_data.n_features)
            .copied()
            .collect();

        if self.feature_indices.is_empty() {
            return;
        }

        let y_view = ArrayView1::from(y);
        let grad_view = ArrayView1::from(grad);
        let hess_view = ArrayView1::from(hess);

        // OPTIMIZATION 1: Build root histogram once (parallel over features)
        let t_root = profile_start();
        let root_hists = build_hists_optimized(
            &self.feature_indices,
            transposed_data,
            TrainingRows {
                y: &y_view,
                grad: &grad_view,
                hess: &hess_view,
            },
            sample_indices,
            params,
            true,
        );
        add_time(&GLOBAL_PROFILER.root_hist_ns, t_root);

        let mut current_level = vec![SplitTask {
            node_index: 0,
            sample_indices: sample_indices.to_vec(),
            histogram: root_hists,
            depth: 0,
        }];

        let mut next_node_in_vec = 1;
        let max_nodes = self.node_types.len();

        // LAYER-WISE (BREADTH-FIRST) TREE NODE PARALLELISM
        // Nodes at each depth are processed in parallel across Rayon worker threads.
        for current_depth in 0..self.max_depth {
            if current_level.is_empty() {
                break;
            }

            let num_nodes = current_level.len();
            // When few nodes exist (< num_threads), parallelize across features so all cores stay saturated.
            // When many nodes exist (>= num_threads), parallelize across nodes.
            let parallel_features = num_nodes < rayon::current_num_threads();
            let parallelize_nodes = num_nodes > 1;

            let feature_indices = &self.feature_indices;
            let max_depth = self.max_depth;

            let results: Vec<NodeProcessResult> = if parallelize_nodes {
                current_level
                    .into_par_iter()
                    .map(|task| {
                        process_split_task(
                            task,
                            feature_indices,
                            transposed_data,
                            TrainingRows {
                                y: &y_view,
                                grad: &grad_view,
                                hess: &hess_view,
                            },
                            params,
                            max_depth,
                            parallel_features,
                        )
                    })
                    .collect()
            } else {
                current_level
                    .into_iter()
                    .map(|task| {
                        process_split_task(
                            task,
                            feature_indices,
                            transposed_data,
                            TrainingRows {
                                y: &y_view,
                                grad: &grad_view,
                                hess: &hess_view,
                            },
                            params,
                            max_depth,
                            parallel_features,
                        )
                    })
                    .collect()
            };

            let mut next_level = Vec::with_capacity(results.len() * 2);

            for res in results {
                match res {
                    NodeProcessResult::Leaf {
                        node_index,
                        leaf_val,
                        sample_indices,
                    } => {
                        let t_leaf = profile_start();
                        self.set_leaf(node_index, leaf_val);
                        if let Some(ref mut out_preds) = tree_preds {
                            for &idx in &sample_indices {
                                out_preds[idx] = leaf_val;
                            }
                        }
                        INDEX_POOL.with(|p| p.borrow_mut().release(sample_indices));
                        add_time(&GLOBAL_PROFILER.leaf_assign_ns, t_leaf);
                    }
                    NodeProcessResult::Split {
                        node_index,
                        best_feature_global_idx,
                        best_bin_idx,
                        left_indices,
                        right_indices,
                        left_hists,
                        right_hists,
                        leaf_val_fallback,
                    } => {
                        let left_child_index = next_node_in_vec;
                        let right_child_index = next_node_in_vec + 1;

                        if right_child_index >= max_nodes {
                            INDEX_POOL.with(|p| {
                                let mut pool = p.borrow_mut();
                                pool.release(left_indices);
                                pool.release(right_indices);
                            });
                            self.set_leaf(node_index, leaf_val_fallback);
                            continue;
                        }

                        next_node_in_vec += 2;

                        self.set_split(
                            node_index,
                            best_feature_global_idx,
                            best_bin_idx,
                            left_child_index,
                            right_child_index,
                        );

                        next_level.push(SplitTask {
                            node_index: left_child_index,
                            sample_indices: left_indices,
                            histogram: left_hists,
                            depth: current_depth + 1,
                        });
                        next_level.push(SplitTask {
                            node_index: right_child_index,
                            sample_indices: right_indices,
                            histogram: right_hists,
                            depth: current_depth + 1,
                        });
                    }
                }
            }

            current_level = next_level;
        }

        // Convert any leaf tasks remaining at max_depth into leaves
        let t_leaf = profile_start();
        for task in current_level {
            #[cfg(feature = "codex-node-order-instrumentation")]
            record_node_index_order(task.node_index, task.depth, &task.sample_indices);
            let (g_total, h_total) = task.histogram[0]
                .bins
                .iter()
                .fold((0.0, 0.0), |(g, h), b| (g + b[0], h + b[1]));
            let leaf_val = -g_total / (h_total + params.reg_lambda);
            self.set_leaf(task.node_index, leaf_val);
            if let Some(ref mut out_preds) = tree_preds {
                for &idx in &task.sample_indices {
                    out_preds[idx] = leaf_val;
                }
            }
            INDEX_POOL.with(|p| p.borrow_mut().release(task.sample_indices));
        }
        add_time(&GLOBAL_PROFILER.leaf_assign_ns, t_leaf);

        // OPTIMIZATION: Predict out-of-bag rows in parallel across Rayon worker threads
        let t_oob = profile_start();
        if let Some(ref mut out_preds) = tree_preds {
            if sample_indices.len() < transposed_data.n_samples {
                let n_total = transposed_data.n_samples;
                let mut in_bag = vec![false; n_total];
                for &i in sample_indices {
                    if i < n_total {
                        in_bag[i] = true;
                    }
                }
                out_preds.par_iter_mut().enumerate().for_each(|(i, pred)| {
                    if !in_bag[i] {
                        *pred = self.predict_from_transposed(transposed_data, i);
                    }
                });
            }
        }
        add_time(&GLOBAL_PROFILER.oob_predict_ns, t_oob);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeParams {
    pub min_samples_split: usize,
    pub min_child_weight: f64,
    pub reg_lambda: f64,
    pub gamma: f64,
    pub mi_weight: f64,
    pub n_bins_per_feature: Vec<usize>,
    pub feature_elimination_threshold: f64,
    #[cfg(feature = "restricted")]
    #[serde(skip)]
    pub(crate) release: bool,
}

impl Default for TreeParams {
    fn default() -> Self {
        Self {
            min_samples_split: 20,
            min_child_weight: 1.0,
            reg_lambda: 1.0,
            gamma: 0.0,
            mi_weight: 0.3,
            n_bins_per_feature: Vec::new(),
            feature_elimination_threshold: 0.01,
            #[cfg(feature = "restricted")]
            release: false,
        }
    }
}

struct SplitTask {
    node_index: usize,
    sample_indices: Vec<usize>,
    histogram: Vec<CachedHistogram>,
    depth: usize,
}

// OPTIMIZATION 7: Thread-local memory pooling
thread_local! {
    static INDEX_POOL: RefCell<IndexPool> = RefCell::new(IndexPool::new());
    static STATS_POOL: RefCell<StatsPool> = RefCell::new(StatsPool::new());
}

struct StatsPool {
    buffers: Vec<Vec<[f64; 4]>>,
}

impl StatsPool {
    fn new() -> Self {
        Self {
            buffers: Vec::with_capacity(8),
        }
    }

    fn acquire(&mut self, capacity: usize) -> Vec<[f64; 4]> {
        self.buffers
            .pop()
            .map(|mut buf| {
                buf.clear();
                if buf.capacity() < capacity {
                    // reserve_exact is relative to length, now zero.
                    buf.reserve_exact(capacity);
                }
                buf
            })
            .unwrap_or_else(|| Vec::with_capacity(capacity))
    }

    fn release(&mut self, mut buf: Vec<[f64; 4]>) {
        buf.clear();
        if self.buffers.len() < 8 {
            self.buffers.push(buf);
        }
    }
}

struct IndexPool {
    buffers: Vec<Vec<usize>>,
}

impl IndexPool {
    fn new() -> Self {
        Self {
            buffers: Vec::with_capacity(32),
        }
    }

    fn acquire(&mut self, capacity: usize) -> Vec<usize> {
        self.buffers
            .pop()
            .map(|mut buf| {
                buf.clear();
                if buf.capacity() < capacity {
                    // reserve_exact is relative to length, now zero.
                    buf.reserve_exact(capacity);
                }
                buf
            })
            .unwrap_or_else(|| Vec::with_capacity(capacity))
    }

    fn release(&mut self, mut buf: Vec<usize>) {
        buf.clear();
        if self.buffers.len() < 32 {
            self.buffers.push(buf);
        }
    }
}

// OPTIMIZATION 8: Truly branchless partitioning
#[inline(always)]
fn partition_into_optimized(
    indices: &[usize],
    feature_idx: usize,
    threshold: i16,
    transposed_data: &TransposedData,
    left_out: &mut Vec<usize>,
    right_out: &mut Vec<usize>,
) {
    left_out.clear();
    right_out.clear();

    let feature_values = transposed_data.get_feature_values(feature_idx);

    left_out.reserve(indices.len());
    right_out.reserve(indices.len());

    let left_ptr = left_out.as_mut_ptr();
    let right_ptr = right_out.as_mut_ptr();
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    let thresh_u8 = threshold.clamp(0, 255) as u8;

    unsafe {
        for &i in indices {
            let val = feature_values[i];
            let goes_left = (val <= thresh_u8) as usize;
            let goes_right = goes_left ^ 1;

            *left_ptr.add(n_left) = i;
            *right_ptr.add(n_right) = i;

            n_left += goes_left;
            n_right += goes_right;
        }

        left_out.set_len(n_left);
        right_out.set_len(n_right);
    }
}

enum NodeProcessResult {
    Leaf {
        node_index: usize,
        leaf_val: f64,
        sample_indices: Vec<usize>,
    },
    Split {
        node_index: usize,
        best_feature_global_idx: usize,
        best_bin_idx: i16,
        left_indices: Vec<usize>,
        right_indices: Vec<usize>,
        left_hists: Vec<CachedHistogram>,
        right_hists: Vec<CachedHistogram>,
        leaf_val_fallback: f64,
    },
}

fn process_split_task(
    task: SplitTask,
    feature_indices: &[usize],
    transposed_data: &TransposedData,
    rows: TrainingRows<&ArrayView1<f64>>,
    params: &TreeParams,
    max_depth: usize,
    parallel_features: bool,
) -> NodeProcessResult {
    let TrainingRows {
        y: y_view,
        grad: grad_view,
        hess: hess_view,
    } = rows;
    #[cfg(feature = "codex-node-order-instrumentation")]
    record_node_index_order(task.node_index, task.depth, &task.sample_indices);
    let n_samples = task.sample_indices.len();
    let precomputed = {
        let (g_total, h_total, y_total, n_total) = task.histogram[0]
            .bins
            .iter()
            .fold((0.0, 0.0, 0.0, 0.0), |(g, h, y, n), b| {
                (g + b[0], h + b[1], y + b[2], n + b[3])
            });
        let parent_entropy = if params.mi_weight == 0.0 {
            0.0
        } else {
            calculate_shannon_entropy(n_total - y_total, y_total)
        };
        PrecomputedSums {
            g_total,
            h_total,
            y_total,
            n_total,
            parent_entropy,
        }
    };

    let leaf_val = -precomputed.g_total / (precomputed.h_total + params.reg_lambda);

    if task.depth >= max_depth
        || n_samples < params.min_samples_split
        || precomputed.h_total < params.min_child_weight
    {
        return NodeProcessResult::Leaf {
            node_index: task.node_index,
            leaf_val,
            sample_indices: task.sample_indices,
        };
    }

    let t_split = profile_start();
    let best_split = find_best_split_across_features_optimized(
        &task.histogram,
        &precomputed,
        params,
        task.depth as i32,
        parallel_features,
    );
    add_time(&GLOBAL_PROFILER.split_find_ns, t_split);

    if best_split.is_none() || best_split.unwrap().1.best_gain <= 1e-6 {
        return NodeProcessResult::Leaf {
            node_index: task.node_index,
            leaf_val,
            sample_indices: task.sample_indices,
        };
    }

    let (best_feature_local_idx, split_info) = best_split.unwrap();
    let best_feature_global_idx = feature_indices[best_feature_local_idx];

    let (mut left_indices, mut right_indices) = INDEX_POOL.with(|p| {
        let mut pool = p.borrow_mut();
        (
            pool.acquire(task.sample_indices.len()),
            pool.acquire(task.sample_indices.len()),
        )
    });

    let t_part = profile_start();
    partition_into_optimized(
        &task.sample_indices,
        best_feature_global_idx,
        split_info.best_bin_idx,
        transposed_data,
        &mut left_indices,
        &mut right_indices,
    );
    add_time(&GLOBAL_PROFILER.partition_ns, t_part);

    if left_indices.is_empty() || right_indices.is_empty() {
        INDEX_POOL.with(|p| {
            let mut pool = p.borrow_mut();
            pool.release(left_indices);
            pool.release(right_indices);
        });
        return NodeProcessResult::Leaf {
            node_index: task.node_index,
            leaf_val,
            sample_indices: task.sample_indices,
        };
    }

    INDEX_POOL.with(|p| p.borrow_mut().release(task.sample_indices));

    let (left_hists, right_hists) = if left_indices.len() < right_indices.len() {
        let smaller_hists = build_hists_optimized(
            feature_indices,
            transposed_data,
            TrainingRows {
                y: y_view,
                grad: grad_view,
                hess: hess_view,
            },
            &left_indices,
            params,
            parallel_features,
        );
        let t_sub = profile_start();
        let larger_hists: Vec<CachedHistogram> = if parallel_features {
            task.histogram
                .par_iter()
                .zip(&smaller_hists)
                .map(|(parent, sibling)| parent.subtract(sibling))
                .collect()
        } else {
            task.histogram
                .iter()
                .zip(&smaller_hists)
                .map(|(parent, sibling)| parent.subtract(sibling))
                .collect()
        };
        add_time(&GLOBAL_PROFILER.hist_sub_ns, t_sub);
        (smaller_hists, larger_hists)
    } else {
        let smaller_hists = build_hists_optimized(
            feature_indices,
            transposed_data,
            TrainingRows {
                y: y_view,
                grad: grad_view,
                hess: hess_view,
            },
            &right_indices,
            params,
            parallel_features,
        );
        let t_sub = profile_start();
        let larger_hists: Vec<CachedHistogram> = if parallel_features {
            task.histogram
                .par_iter()
                .zip(&smaller_hists)
                .map(|(parent, sibling)| parent.subtract(sibling))
                .collect()
        } else {
            task.histogram
                .iter()
                .zip(&smaller_hists)
                .map(|(parent, sibling)| parent.subtract(sibling))
                .collect()
        };
        add_time(&GLOBAL_PROFILER.hist_sub_ns, t_sub);
        (larger_hists, smaller_hists)
    };

    NodeProcessResult::Split {
        node_index: task.node_index,
        best_feature_global_idx,
        best_bin_idx: split_info.best_bin_idx,
        left_indices,
        right_indices,
        left_hists,
        right_hists,
        leaf_val_fallback: leaf_val,
    }
}

// OPTIMIZATION 9: Adaptive parallelism based on workload
fn build_hists_optimized(
    feature_indices: &[usize],
    transposed_data: &TransposedData,
    rows: TrainingRows<&ArrayView1<f64>>,
    indices: &[usize],
    params: &TreeParams,
    parallel_features: bool,
) -> Vec<CachedHistogram> {
    let TrainingRows { y, grad, hess } = rows;
    // Parallel threshold: balance overhead vs speedup
    let use_parallel = parallel_features && feature_indices.len() >= 4 && indices.len() >= 10000;

    // Small/sparse nodes: gather (grad, hess, y) once in index order so each
    // feature reads them sequentially (2x faster than 30 separate random reads per sample).
    // Dense nodes (e.g. the root): indices are close to a linear scan already.
    let use_ordered = indices.len() * 2 < transposed_data.n_samples;

    if !use_ordered {
        let build = |(feat_idx_local, &actual_feat_idx): (usize, &usize)| {
            CachedHistogram::build_vectorized(
                transposed_data,
                y,
                grad,
                hess,
                indices,
                actual_feat_idx,
                params.n_bins_per_feature[feat_idx_local],
            )
        };
        let t_build = profile_start();
        let res = if use_parallel {
            feature_indices.par_iter().enumerate().map(build).collect()
        } else {
            feature_indices.iter().enumerate().map(build).collect()
        };
        add_time(&GLOBAL_PROFILER.hist_build_ns, t_build);
        return res;
    }

    let (g, h, yv) = (
        grad.as_slice().expect("grad must be contiguous"),
        hess.as_slice().expect("hess must be contiguous"),
        y.as_slice().expect("y must be contiguous"),
    );
    let mut stats = STATS_POOL.with(|p| p.borrow_mut().acquire(indices.len()));
    let t_gather = profile_start();
    if indices.len() >= 8192 {
        gather_node_stats_par_into(indices, g, h, yv, &mut stats);
    } else {
        gather_node_stats_into(indices, g, h, yv, &mut stats);
    }
    add_time(&GLOBAL_PROFILER.hist_gather_ns, t_gather);

    let n_feats = feature_indices.len();
    let num_pairs = n_feats / 2;
    let has_odd = n_feats % 2 == 1;

    let build_pair = |pair_idx: usize| {
        let idx_a_local = pair_idx * 2;
        let idx_b_local = pair_idx * 2 + 1;
        let actual_a = feature_indices[idx_a_local];
        let actual_b = feature_indices[idx_b_local];
        transposed_data.build_histogram_ordered_pair(
            actual_a,
            actual_b,
            indices,
            &stats,
            params.n_bins_per_feature[idx_a_local],
            params.n_bins_per_feature[idx_b_local],
        )
    };

    let t_build = profile_start();
    let mut res: Vec<CachedHistogram> = Vec::with_capacity(n_feats);
    if use_parallel {
        let pairs: Vec<(CachedHistogram, CachedHistogram)> =
            (0..num_pairs).into_par_iter().map(build_pair).collect();
        for (ha, hb) in pairs {
            res.push(ha);
            res.push(hb);
        }
        if has_odd {
            let odd_idx_local = n_feats - 1;
            let actual = feature_indices[odd_idx_local];
            res.push(transposed_data.build_histogram_ordered(
                actual,
                indices,
                &stats,
                params.n_bins_per_feature[odd_idx_local],
            ));
        }
    } else {
        for p in 0..num_pairs {
            let (ha, hb) = build_pair(p);
            res.push(ha);
            res.push(hb);
        }
        if has_odd {
            let odd_idx_local = n_feats - 1;
            let actual = feature_indices[odd_idx_local];
            res.push(transposed_data.build_histogram_ordered(
                actual,
                indices,
                &stats,
                params.n_bins_per_feature[odd_idx_local],
            ));
        }
    }
    add_time(&GLOBAL_PROFILER.hist_build_ns, t_build);

    STATS_POOL.with(|p| p.borrow_mut().release(stats));
    res
}

// OPTIMIZATION 10: Fast feature elimination with early exit
fn find_best_split_across_features_optimized(
    hists: &[CachedHistogram],
    precomputed: &PrecomputedSums,
    params: &TreeParams,
    depth: i32,
    parallel: bool,
) -> Option<(usize, HistSplitResult)> {
    if precomputed.h_total <= params.min_child_weight * params.feature_elimination_threshold {
        return None;
    }

    let filter_map = |(feat_idx_local, hist): (usize, &CachedHistogram)| {
        let non_zero_bins = hist.bins.iter().filter(|b| b[3] > 0.0).count();
        if non_zero_bins <= 1 {
            None
        } else {
            Some((
                feat_idx_local,
                find_best_split_cached_optimized(hist, precomputed, params, depth),
            ))
        }
    };

    if !parallel || hists.len() <= 4 {
        hists
            .iter()
            .enumerate()
            .filter_map(filter_map)
            .max_by(|a, b| a.1.best_gain.partial_cmp(&b.1.best_gain).unwrap())
    } else {
        hists
            .par_iter()
            .enumerate()
            .filter_map(filter_map)
            .reduce_with(|a, b| if a.1.best_gain > b.1.best_gain { a } else { b })
    }
}

#[derive(Debug, Clone, Copy)]
struct PrecomputedSums {
    g_total: f64,
    h_total: f64,
    y_total: f64,
    n_total: f64,
    parent_entropy: f64,
}

// OPTIMIZATION 11: Vectorized gain calculation with minimal branching
#[inline]
fn find_best_split_cached_optimized(
    hist: &CachedHistogram,
    precomputed: &PrecomputedSums,
    params: &TreeParams,
    depth: i32,
) -> HistSplitResult {
    let bins = &hist.bins;

    if precomputed.n_total < params.min_samples_split as f64 {
        return HistSplitResult::default();
    }

    let use_entropy = precomputed.parent_entropy > 0.01;
    let adaptive_weight = if use_entropy {
        params.mi_weight * (-0.15 * depth as f64).exp()
    } else {
        0.0
    };

    let mut best_split = HistSplitResult::default();
    let parent_score =
        precomputed.g_total * precomputed.g_total / (precomputed.h_total + params.reg_lambda);

    let min_child_weight = params.min_child_weight;
    let reg_lambda = params.reg_lambda;
    let gamma = params.gamma;

    let mut gl = 0.0;
    let mut hl = 0.0;
    let mut y_left = 0.0;
    let mut n_left = 0.0;

    let n_splits = bins.len().saturating_sub(1);

    for i in 0..n_splits {
        let b = unsafe { *bins.get_unchecked(i) };
        gl += b[0];
        hl += b[1];
        y_left += b[2];
        n_left += b[3];

        if n_left < 1.0 || hl < min_child_weight {
            continue;
        }

        let gr = precomputed.g_total - gl;
        let hr = precomputed.h_total - hl;
        let n_right = precomputed.n_total - n_left;

        if n_right < 1.0 || hr < min_child_weight {
            continue;
        }

        #[cfg(feature = "restricted")]
        if params.release && (hl + reg_lambda <= 0.0 || hr + reg_lambda <= 0.0 || hr < 0.0) {
            continue;
        }
        let left_score = gl * gl / (hl + reg_lambda);
        let right_score = gr * gr / (hr + reg_lambda);
        let newton_gain = 0.5 * (left_score + right_score - parent_score) - gamma;

        // Entropy ranks Newton-eligible candidates only. Keep the historical
        // per-feature scan, strict tie rule and final combined threshold.
        #[cfg(feature = "restricted")]
        if params.release && (!newton_gain.is_finite() || newton_gain <= 0.0) {
            continue;
        }
        let combined_gain = if use_entropy && newton_gain > best_split.best_gain * 0.9 {
            let left_entropy = calculate_shannon_entropy(n_left - y_left, y_left);
            let right_entropy = calculate_shannon_entropy(
                n_right - (precomputed.y_total - y_left),
                precomputed.y_total - y_left,
            );
            let weighted_entropy =
                (n_left * left_entropy + n_right * right_entropy) / precomputed.n_total;
            let info_gain = precomputed.parent_entropy - weighted_entropy;
            newton_gain + adaptive_weight * info_gain
        } else {
            newton_gain
        };

        if combined_gain > best_split.best_gain {
            best_split.best_gain = combined_gain;
            best_split.best_bin_idx = i as i16;
        }
    }

    best_split
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tree_creation() {
        let tree = OptimizedTreeShannon::new(3);
        assert_eq!(tree.node_types.len(), 16);
    }

    #[test]
    fn test_leaf_node() {
        let mut tree = OptimizedTreeShannon::new(2);
        tree.set_leaf(0, 0.5);
        assert_eq!(tree.node_types[0], 1);
        assert_eq!(tree.leaf_values[0], 0.5);
    }

    #[test]
    fn test_prediction_logic() {
        let mut tree = OptimizedTreeShannon::new(2);
        tree.set_split(0, 0, 3, 1, 2);
        tree.set_leaf(1, 0.1);
        tree.set_leaf(2, 0.9);

        let sample_left = vec![2i16];
        assert_eq!(tree.predict_single(&sample_left), 0.1);

        let sample_right = vec![5i16];
        assert_eq!(tree.predict_single(&sample_right), 0.9);
    }

    /// Exercises build_hists_optimized on both the ordered (sparse node) and
    /// per-feature (dense node) paths with parallelism enabled (>= 4 features,
    /// >= 10_000 indices, multi-threaded pool), against a sequential reference.
    #[test]
    fn build_hists_parallel_paths_match_sequential_reference() {
        use ndarray::{Array1, Array2};
        let n = 60_000;
        let nf = 6;
        let n_bins = 17;
        let binned =
            Array2::from_shape_fn((n, nf), |(i, j)| ((i * 31 + j * 7) % (n_bins + 3)) as i16);
        let t = TransposedData::from_binned(binned);
        let g = Array1::from_shape_fn(n, |i| i as f64 * 0.001 + 0.25);
        let h = Array1::from_shape_fn(n, |i| 1.0 + (i % 97) as f64 * 0.01);
        let y = Array1::from_shape_fn(n, |i| ((i * 13) % 2) as f64);
        let feats: Vec<usize> = (0..nf).collect();
        let params = TreeParams {
            n_bins_per_feature: vec![n_bins; nf],
            ..Default::default()
        };

        // sparse (ordered path, 25k > GATHER_CHUNK*3) and dense (per-feature path)
        let sparse: Vec<usize> = (0..n).filter(|i| i % 12 < 5).collect();
        let dense: Vec<usize> = (0..n).filter(|i| i % 10 != 3).collect();
        assert!(sparse.len() * 2 < n && sparse.len() >= 10_000);
        assert!(dense.len() * 2 >= n);

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for idx in [&sparse, &dense] {
            let got = pool.install(|| {
                build_hists_optimized(
                    &feats,
                    &t,
                    TrainingRows {
                        y: &y.view(),
                        grad: &g.view(),
                        hess: &h.view(),
                    },
                    idx,
                    &params,
                    true,
                )
            });
            assert_eq!(got.len(), nf);
            for (f, got_f) in got.iter().enumerate() {
                let want =
                    t.build_histogram_vectorized(f, idx, &g.view(), &h.view(), &y.view(), n_bins);
                assert_eq!(got_f, &want, "hist f={f} len={}", idx.len());
            }
        }
    }

    #[test]
    fn test_fit_optimized_with_predictions_matches_predict_batch() {
        use ndarray::Array2;
        let n = 200;
        let nf = 4;
        let n_bins = 8;
        let binned = Array2::from_shape_fn((n, nf), |(i, j)| ((i * 7 + j * 3) % n_bins) as i16);
        let t = TransposedData::from_binned(binned);
        let g: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01 - 1.0).collect();
        let h: Vec<f64> = (0..n).map(|_| 1.0).collect();
        let y: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
        let feats: Vec<usize> = (0..nf).collect();
        let params = TreeParams {
            min_samples_split: 5,
            min_child_weight: 1.0,
            reg_lambda: 1.0,
            n_bins_per_feature: vec![n_bins; nf],
            ..Default::default()
        };

        // Test with 80% subsample (both in-bag and out-of-bag)
        let sample_indices: Vec<usize> = (0..n).filter(|i| i % 5 != 0).collect();
        let mut tree = OptimizedTreeShannon::new(4);
        let mut tree_preds = vec![0.0f64; n];

        tree.fit_optimized_with_predictions(
            &t,
            &y,
            &g,
            &h,
            &sample_indices,
            &feats,
            &params,
            &mut tree_preds,
        );

        let all_indices: Vec<usize> = (0..n).collect();
        let batch_preds = tree.predict_batch(&t, &all_indices);

        for i in 0..n {
            assert!(
                (tree_preds[i] - batch_preds[i]).abs() < 1e-10,
                "Mismatch at index {}: tree_pred = {}, batch_pred = {}",
                i,
                tree_preds[i],
                batch_preds[i]
            );
        }
    }
}

#[cfg(feature = "restricted")]
impl OptimizedTreeShannon {
    pub(crate) fn release_slots(&self) -> Option<usize> {
        let depth = self.max_depth;
        if !(1..=16).contains(&depth) {
            return None;
        }
        let n = 1usize << (depth + 1);
        if self.feature_indices.is_empty()
            || [
                self.node_types.len(),
                self.leaf_values.len(),
                self.split_features.len(),
                self.split_thresholds.len(),
                self.left_children.len(),
                self.right_children.len(),
            ]
            .iter()
            .any(|&len| len != n)
        {
            return None;
        }
        Some(n)
    }
    pub(crate) fn validate_release(&self, depth: usize, bins: &[usize]) -> bool {
        let Some(n) = self.release_slots() else {
            return false;
        };
        if depth != self.max_depth || self.feature_indices.len() > bins.len() {
            return false;
        }
        // The level-wise producer allocates consecutive child pairs in
        // indexed parent order, even when node work runs in parallel.
        let mut next = 1;
        for (i, &kind) in self.node_types.iter().enumerate() {
            if kind == 2 {
                if self.left_children[i] != next || self.right_children[i] != next + 1 {
                    return false;
                }
                next += 2;
            }
        }
        let mut selected = vec![false; bins.len()];
        for &f in &self.feature_indices {
            if f >= bins.len() || selected[f] {
                return false;
            }
            selected[f] = true;
        }
        let mut seen = vec![false; n];
        let mut todo = vec![(0, 0, Vec::<(usize, usize, usize)>::new())];
        while let Some((i, level, mut path)) = todo.pop() {
            if i >= n || seen[i] || level > depth {
                return false;
            }
            seen[i] = true;
            match self.node_types[i] {
                1 if self.leaf_values[i].is_finite() => {}
                2 => {
                    let f = self.split_features[i];
                    let t = self.split_thresholds[i];
                    if f >= bins.len() || !selected[f] || t < 0 || t as usize + 1 >= bins[f] {
                        return false;
                    }
                    let (lo, hi) = path
                        .iter()
                        .rev()
                        .find(|r| r.0 == f)
                        .map_or((0, bins[f]), |r| (r.1, r.2));
                    let cut = t as usize + 1;
                    if cut <= lo || cut >= hi {
                        return false;
                    }
                    let mut left = path.clone();
                    left.push((f, lo, cut));
                    path.push((f, cut, hi));
                    todo.push((self.left_children[i], level + 1, left));
                    todo.push((self.right_children[i], level + 1, path));
                }
                _ => return false,
            }
        }
        (0..n).all(|i| {
            (seen[i] || self.node_types[i] == 0)
                && (self.node_types[i] == 1 || self.leaf_values[i] == 0.0)
                && (self.node_types[i] == 2
                    || (self.split_features[i] == 0
                        && self.split_thresholds[i] == 0
                        && self.left_children[i] == 0
                        && self.right_children[i] == 0))
        })
    }
}

#[cfg(all(test, feature = "restricted"))]
#[test]
fn newton_before_entropy() {
    let hist = CachedHistogram {
        bins: vec![[0.5, 0.25, 0., 1.], [-0.5, 0.25, 1., 1.]],
    };
    let sums = PrecomputedSums {
        g_total: 0.,
        h_total: 0.5,
        y_total: 1.,
        n_total: 2.,
        parent_entropy: 1.,
    };
    let mut p = TreeParams {
        min_samples_split: 2,
        min_child_weight: 0.,
        reg_lambda: 0.,
        gamma: 1.1,
        ..Default::default()
    };
    let gain = |p: &TreeParams| find_best_split_cached_optimized(&hist, &sums, p, 0).best_gain;
    assert!((gain(&p) - 0.2).abs() < 1e-12);
    p.release = true;
    assert_eq!(gain(&p), f64::NEG_INFINITY);
    p.gamma = 1.;
    assert_eq!(gain(&p), f64::NEG_INFINITY);
    p.gamma = 0.9;
    assert!((gain(&p) - 0.4).abs() < 1e-12);
    p.mi_weight = 0.;
    assert!((gain(&p) - 0.1).abs() < 1e-12);
}

#[cfg(feature = "restricted")]
impl OptimizedTreeShannon {
    pub(crate) fn coefficients(&self) -> Vec<f64> {
        self.node_types
            .iter()
            .zip(&self.leaf_values)
            .filter_map(|(&kind, &value)| (kind == 1).then_some(value))
            .collect()
    }
}

#[cfg(all(test, feature = "restricted"))]
#[test]
fn entropy_order_controls() {
    let select = |bins: [(usize, usize); 3], k: usize, gamma: f64, weight: f64| {
        let n = (bins.iter().map(|(a, b)| a + b).sum::<usize>() * k) as f64;
        let pos = (bins.iter().map(|(a, _)| a).sum::<usize>() * k) as f64;
        let p = pos / n;
        let hist = CachedHistogram {
            bins: bins
                .into_iter()
                .map(|(a, b)| {
                    let count = ((a + b) * k) as f64;
                    [
                        count * p - (a * k) as f64,
                        count * p * (1. - p),
                        (a * k) as f64,
                        count,
                    ]
                })
                .collect(),
        };
        let sums = PrecomputedSums {
            n_total: n,
            y_total: pos,
            g_total: 0.,
            h_total: n * p * (1. - p),
            parent_entropy: calculate_shannon_entropy(n - pos, pos),
        };
        let params = TreeParams {
            release: true,
            min_samples_split: 2,
            min_child_weight: 0.,
            gamma,
            reg_lambda: 0.,
            mi_weight: weight,
            ..Default::default()
        };
        find_best_split_cached_optimized(&hist, &sums, &params, 0).best_bin_idx
    };
    let a = [(0, 2), (1, 3), (3, 4)];
    let b = [a[2], a[1], a[0]];
    assert_eq!(select(a, 1, 0.5, 0.3), 0);
    assert_eq!(select(b, 1, 0.5, 0.3), 0);
    assert_eq!(select(b, 100, 0.5, 0.3), 1);
    assert_eq!(select(b, 1, 0.5, 0.), 1);
    assert_eq!(select([(0, 1), (1, 1), (1, 0)], 1, 0., 0.), 0);
}

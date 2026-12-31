use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

pub static PROFILING_ENABLED: AtomicBool = AtomicBool::new(false);

pub struct Profiler {
    #[cfg(any(test, not(feature = "restricted")))]
    pub fit_wall_ns: AtomicU64,
    #[cfg(any(test, not(feature = "restricted")))]
    pub tree_fit_ns: AtomicU64,
    #[cfg(any(test, not(feature = "restricted")))]
    pub predict_ns: AtomicU64,
    #[cfg(any(test, not(feature = "restricted")))]
    pub hb_fit_ns: AtomicU64,
    #[cfg(any(test, not(feature = "restricted")))]
    pub hb_transform_ns: AtomicU64,
    #[cfg(any(test, not(feature = "restricted")))]
    pub loss_ns: AtomicU64,
    #[cfg(any(test, not(feature = "restricted")))]
    pub subsample_ns: AtomicU64,
    pub root_hist_ns: AtomicU64,
    #[cfg(any(test, not(feature = "restricted")))]
    pub root_split_ns: AtomicU64,
    pub partition_ns: AtomicU64,
    pub hist_gather_ns: AtomicU64,
    pub hist_build_ns: AtomicU64,
    pub hist_sub_ns: AtomicU64,
    pub split_find_ns: AtomicU64,
    pub leaf_assign_ns: AtomicU64,
    pub oob_predict_ns: AtomicU64,
    #[cfg(any(test, not(feature = "restricted")))]
    pub pred_update_ns: AtomicU64,
}

pub static GLOBAL_PROFILER: Profiler = Profiler {
    #[cfg(any(test, not(feature = "restricted")))]
    fit_wall_ns: AtomicU64::new(0),
    #[cfg(any(test, not(feature = "restricted")))]
    tree_fit_ns: AtomicU64::new(0),
    #[cfg(any(test, not(feature = "restricted")))]
    predict_ns: AtomicU64::new(0),
    #[cfg(any(test, not(feature = "restricted")))]
    hb_fit_ns: AtomicU64::new(0),
    #[cfg(any(test, not(feature = "restricted")))]
    hb_transform_ns: AtomicU64::new(0),
    #[cfg(any(test, not(feature = "restricted")))]
    loss_ns: AtomicU64::new(0),
    #[cfg(any(test, not(feature = "restricted")))]
    subsample_ns: AtomicU64::new(0),
    root_hist_ns: AtomicU64::new(0),
    #[cfg(any(test, not(feature = "restricted")))]
    root_split_ns: AtomicU64::new(0),
    partition_ns: AtomicU64::new(0),
    hist_gather_ns: AtomicU64::new(0),
    hist_build_ns: AtomicU64::new(0),
    hist_sub_ns: AtomicU64::new(0),
    split_find_ns: AtomicU64::new(0),
    leaf_assign_ns: AtomicU64::new(0),
    oob_predict_ns: AtomicU64::new(0),
    #[cfg(any(test, not(feature = "restricted")))]
    pred_update_ns: AtomicU64::new(0),
};

#[cfg(any(test, not(feature = "restricted")))]
pub fn enable_profiling(enable: bool) {
    PROFILING_ENABLED.store(enable, Ordering::SeqCst);
}

#[cfg(any(test, not(feature = "restricted")))]
pub fn reset_profiler() {
    GLOBAL_PROFILER.fit_wall_ns.store(0, Ordering::Relaxed);
    GLOBAL_PROFILER.tree_fit_ns.store(0, Ordering::Relaxed);
    GLOBAL_PROFILER.predict_ns.store(0, Ordering::Relaxed);
    GLOBAL_PROFILER.hb_fit_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.hb_transform_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.loss_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.subsample_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.root_hist_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.root_split_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.partition_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.hist_gather_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.hist_build_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.hist_sub_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.split_find_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.leaf_assign_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.oob_predict_ns.store(0, Ordering::SeqCst);
    GLOBAL_PROFILER.pred_update_ns.store(0, Ordering::SeqCst);
}

#[inline(always)]
pub fn is_enabled() -> bool {
    PROFILING_ENABLED.load(Ordering::Relaxed)
}

#[inline(always)]
pub fn profile_start() -> Option<Instant> {
    if is_enabled() {
        Some(Instant::now())
    } else {
        None
    }
}

#[inline(always)]
pub fn add_time(counter: &AtomicU64, start: Option<Instant>) {
    if let Some(start) = start {
        let elapsed = start.elapsed().as_nanos() as u64;
        counter.fetch_add(elapsed, Ordering::Relaxed);
    }
}

#[cfg(any(test, not(feature = "restricted")))]
pub fn print_profiling_report(n_trees: usize) {
    let to_secs = |c: &AtomicU64| c.load(Ordering::SeqCst) as f64 / 1e9;
    let to_ms = |c: &AtomicU64| (c.load(Ordering::SeqCst) as f64 / 1e6) / (n_trees.max(1) as f64);
    let fit_wall = to_secs(&GLOBAL_PROFILER.fit_wall_ns);
    let tree_fit = to_secs(&GLOBAL_PROFILER.tree_fit_ns);
    let predict = to_secs(&GLOBAL_PROFILER.predict_ns);
    let hb_fit = to_secs(&GLOBAL_PROFILER.hb_fit_ns);
    let hb_transform = to_secs(&GLOBAL_PROFILER.hb_transform_ns);
    println!("DRB execution profile");
    println!(
        "Whole-fit wall time: {:.4}s | Tree-fit wall time: {:.4}s | Prediction updates: {:.4}s",
        fit_wall, tree_fit, predict
    );
    println!("Worker/call elapsed below can overlap; do not sum as wall time.");
    println!(
        "{:<35} | {:>10} | {:>12}",
        "Stage work (non-additive)", "Total (s)", "ms / tree"
    );
    println!(
        "{:<35} | {:>9.4}s | {:>12}",
        "[Setup] Quantile Edge Finding", hb_fit, "-"
    );
    println!(
        "{:<35} | {:>9.4}s | {:>12}",
        "[Setup] Columnar u8 Transform", hb_transform, "-"
    );

    for (name, counter) in [
        ("Gradients / Hessians", &GLOBAL_PROFILER.loss_ns),
        ("Histogram construction", &GLOBAL_PROFILER.hist_build_ns),
        (
            "Histogram node-stat gather",
            &GLOBAL_PROFILER.hist_gather_ns,
        ),
        (
            "Histogram root wrapper (inclusive)",
            &GLOBAL_PROFILER.root_hist_ns,
        ),
        (
            "Histogram sibling subtraction",
            &GLOBAL_PROFILER.hist_sub_ns,
        ),
        ("Split evaluation", &GLOBAL_PROFILER.split_find_ns),
        ("Row partitioning", &GLOBAL_PROFILER.partition_ns),
        ("Tree leaf assignment", &GLOBAL_PROFILER.leaf_assign_ns),
        ("Out-of-bag prediction", &GLOBAL_PROFILER.oob_predict_ns),
        ("Prediction update", &GLOBAL_PROFILER.pred_update_ns),
        ("Subsampling", &GLOBAL_PROFILER.subsample_ns),
    ] {
        println!(
            "{:<35} | {:>9.4}s | {:>9.2} ms",
            name,
            to_secs(counter),
            to_ms(counter)
        );
    }
}

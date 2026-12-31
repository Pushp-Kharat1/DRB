//! Controlled distance and partition-routing fixtures for the SIMD backend.
//! The report is also used by the opt-in cross-version validation workflow.
use super::*;
use numkong::Euclidean;
use rand::RngExt;
use serde_json::{json, Value};

fn finite_json(d: f64) -> Value {
    if d.is_nan() {
        json!("nan")
    } else if d == f64::INFINITY {
        json!("inf")
    } else if d == f64::NEG_INFINITY {
        json!("-inf")
    } else {
        json!(d)
    }
}

fn scalar_distance(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() {
        return None;
    }
    Some(
        a.iter()
            .zip(b)
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum(),
    )
}

fn backend_distance(a: &[f32], b: &[f32]) -> Option<f64> {
    f32::sqeuclidean(a, b)
}

fn distance_case(
    name: &str,
    a: &[f32],
    b: &[f32],
    diagnostic: bool,
    errors: &mut Vec<String>,
) -> Value {
    let reference = scalar_distance(a, b);
    let measured = backend_distance(a, b);
    let within_tolerance = match (reference, measured) {
        (None, None) => true,
        (Some(r), Some(m)) if r.is_finite() && m.is_finite() => {
            // NumKong must preserve nonzero tiny products and finite large products.
            // The ordinary absolute floor would mask tiny-value underflow.
            let absolute_floor = if diagnostic { 0.0 } else { 1e-35 };
            (m - r).abs() <= 5e-6 * r.abs() + absolute_floor
        }
        _ => false,
    };
    if !within_tolerance {
        errors.push(format!(
            "{name}: scalar={reference:?}, backend={measured:?}"
        ));
    }
    json!({
        "name": name, "diagnostic": diagnostic,
        "reference": reference.map(finite_json),
        "measured": measured.map(finite_json),
        "within_tolerance": within_tolerance
    })
}

fn scalar_assignment(row: &[f32], centroids: &[Vec<f32>]) -> usize {
    let mut min_idx = 0;
    let mut min_dist = f64::INFINITY;
    for (i, centroid) in centroids.iter().enumerate() {
        let dist = scalar_distance(row, centroid).unwrap_or(f64::INFINITY);
        if dist < min_dist {
            min_dist = dist;
            min_idx = i;
        }
    }
    min_idx
}

fn assignment_case(
    name: &str,
    rows: &[Vec<f32>],
    centroids: &[Vec<f32>],
    diagnostic: bool,
    errors: &mut Vec<String>,
) -> Value {
    let mut clf = PartitionedClassifier::new(PartitionConfig {
        n_partitions: centroids.len(),
        ..PartitionConfig::default()
    });
    clf.centroids = centroids
        .iter()
        .map(|c| c.iter().map(|&v| f64::from(v)).collect())
        .collect();
    let ncols = rows[0].len();
    let x = Array2::from_shape_fn((rows.len(), ncols), |(i, j)| f64::from(rows[i][j]));
    let got = clf.assign_to_partitions_view(x.view());
    let expected: Vec<usize> = rows
        .iter()
        .map(|row| scalar_assignment(row, centroids))
        .collect();
    if got != expected {
        errors.push(format!(
            "{name}: scalar assignments={expected:?}, backend={got:?}"
        ));
    }
    let pair_distances: Vec<Vec<Value>> = rows
        .iter()
        .map(|r| {
            centroids
                .iter()
                .map(|c| {
                    backend_distance(r, c)
                        .map(finite_json)
                        .unwrap_or(Value::Null)
                })
                .collect()
        })
        .collect();
    json!({
        "name": name, "diagnostic": diagnostic,
        "reference": expected, "measured": got, "distances": pair_distances
    })
}

// Kept separate so the comparison harness can substitute the equivalent
// SimSIMD capability API in its isolated 6.5.x builds.
// BACKEND_FEATURES_BEGIN
fn backend_features() -> Value {
    let caps = numkong::capabilities::available();
    json!({
        "dynamic": numkong::capabilities::uses_dynamic_dispatch(),
        "raw_mask": caps,
        "scalar_only": caps == numkong::cap::SERIAL,
        "haswell": (caps & numkong::cap::HASWELL) != 0,
        "skylake": (caps & numkong::cap::SKYLAKE) != 0,
        "icelake": (caps & numkong::cap::ICELAKE) != 0,
        "genoa": (caps & numkong::cap::GENOA) != 0,
        "sapphire": (caps & numkong::cap::SAPPHIRE) != 0,
    })
}
// BACKEND_FEATURES_END

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn cpu_features() -> Value {
    json!({
        "sse2": std::is_x86_feature_detected!("sse2"),
        "avx": std::is_x86_feature_detected!("avx"),
        "avx2": std::is_x86_feature_detected!("avx2"),
        "avx512f": std::is_x86_feature_detected!("avx512f"),
        "fma": std::is_x86_feature_detected!("fma"),
    })
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn cpu_features() -> Value {
    json!({"arch": std::env::consts::ARCH})
}

#[test]
fn controlled_distance_and_assignment_parity() {
    let mut errors = Vec::new();
    let mut distances = Vec::new();
    let mut assignments = Vec::new();
    let mut rng = StdRng::seed_from_u64(0x4452_4207_0807);
    distances.push(distance_case("empty", &[], &[], false, &mut errors));
    distances.push(distance_case(
        "mismatched",
        &[1.0],
        &[1.0, 2.0],
        false,
        &mut errors,
    ));

    // SIMD-width boundaries, tails, non-power-of-two lengths and scales.
    for len in [1usize, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129] {
        for scale in [1.0_f32, 1e-16, 1e15] {
            let a: Vec<f32> = (0..len)
                .map(|_| rng.random_range(-2.0_f32..2.0) * scale)
                .collect();
            let b: Vec<f32> = (0..len)
                .map(|_| rng.random_range(-2.0_f32..2.0) * scale)
                .collect();
            let zero = vec![0.0; len];
            distances.push(distance_case(
                &format!("random_{len}_{scale:e}"),
                &a,
                &b,
                false,
                &mut errors,
            ));
            distances.push(distance_case(
                &format!("zero_{len}_{scale:e}"),
                &zero,
                &a,
                false,
                &mut errors,
            ));
            distances.push(distance_case(
                &format!("identical_{len}_{scale:e}"),
                &a,
                &a,
                false,
                &mut errors,
            ));
        }

        // Intentionally require NumKong's f64-accurate behavior at f32-product
        // overflow/underflow boundaries. The older SimSIMD result differed;
        // the isolated three-version report preserves that evidence.
        let zero = vec![0.0; len];
        distances.push(distance_case(
            &format!("overflow_{len}"),
            &zero,
            &vec![1e20_f32; len],
            true,
            &mut errors,
        ));
        distances.push(distance_case(
            &format!("tiny_{len}"),
            &zero,
            &vec![1e-23_f32; len],
            true,
            &mut errors,
        ));

        let ordinary_centroids = vec![vec![-8.0; len], vec![0.0; len], vec![8.0; len]];
        let rows = vec![vec![-7.5; len], vec![0.25; len], vec![7.25; len]];
        assignments.push(assignment_case(
            &format!("ordinary_{len}"),
            &rows,
            &ordinary_centroids,
            false,
            &mut errors,
        ));

        let exact_tie = vec![vec![-1.0; len], vec![1.0; len]];
        assignments.push(assignment_case(
            &format!("exact_tie_{len}"),
            std::slice::from_ref(&zero),
            &exact_tie,
            false,
            &mut errors,
        ));
        let mut farther = vec![1.0; len];
        farther[0] = f32::from_bits(1.0_f32.to_bits() + 1);
        // Put the slightly farther centroid first. If low-precision sums
        // round to a tie, production's strict < comparison keeps index 0.
        let near = vec![farther, vec![1.0; len]];
        assignments.push(assignment_case(
            &format!("near_tie_{len}"),
            std::slice::from_ref(&zero),
            &near,
            true,
            &mut errors,
        ));

        // Extreme distances also influence production centroid selection:
        // older f32 accumulation produced inf/inf or zero/zero ties.
        // For NumKong the second centroid is the actual nearer one.
        let large = vec![vec![1e20_f32; len], vec![9e19_f32; len]];
        assignments.push(assignment_case(
            &format!("overflow_route_{len}"),
            std::slice::from_ref(&zero),
            &large,
            true,
            &mut errors,
        ));
        let tiny = vec![vec![2e-23_f32; len], vec![1e-23_f32; len]];
        assignments.push(assignment_case(
            &format!("underflow_route_{len}"),
            &[zero],
            &tiny,
            true,
            &mut errors,
        ));
    }

    // The production fallback treats a mismatched centroid as infinity.
    assignments.push(assignment_case(
        "mismatched_centroid",
        &[vec![1.0, 2.0]],
        &[vec![1.0], vec![1.0, 2.0]],
        false,
        &mut errors,
    ));
    assignments.push(assignment_case(
        "all_mismatched",
        &[vec![1.0, 2.0]],
        &[vec![1.0], vec![2.0]],
        false,
        &mut errors,
    ));

    let cpu = cpu_features();
    let backend = backend_features();
    if std::env::var_os("DRB_EXPECT_NO_AVX2").is_some() {
        if cpu["avx2"] != json!(false) || cpu["avx512f"] != json!(false) {
            errors.push("CPU-limited test did not actually hide AVX2/AVX-512".to_string());
        }
        if backend["dynamic"] != json!(true) || backend["scalar_only"] != json!(true) {
            errors.push(
                "CPU-limited test did not report dynamic scalar-only capabilities".to_string(),
            );
        }
    }
    println!(
        "DRB_PARITY_JSON {}",
        json!({
            "cpu": cpu, "backend": backend, "distances": distances,
            "assignments": assignments, "failures": errors,
            "relative_tolerance": 5e-6, "ordinary_absolute_tolerance": 1e-35,
            "extreme_absolute_tolerance": 0.0
        })
    );
    assert!(
        errors.is_empty(),
        "Distance/assignment fixtures failed: {errors:?}"
    );
}

fn split(seed: u64, rows_per_cluster: usize, flipped: bool) -> (Array2<f64>, Array1<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let n = rows_per_cluster * 2;
    let mut values = Vec::with_capacity(n * 3);
    let mut labels = Vec::with_capacity(n);
    for cluster in 0..2 {
        let center = if cluster == 0 { -20.0 } else { 20.0 };
        for i in 0..rows_per_cluster {
            let label = i % 2 != 0;
            values.push(center + rng.random_range(-0.4_f64..0.4));
            values.push(if label { 3.0 } else { -3.0 } + rng.random_range(-0.2_f64..0.2));
            values.push(rng.random_range(-0.5_f64..0.5));
            labels.push(if label ^ flipped { 1.0 } else { 0.0 });
        }
    }
    (
        Array2::from_shape_vec((n, 3), values).unwrap(),
        Array1::from(labels),
    )
}

fn assert_probabilities(p: &Array2<f64>) {
    assert_eq!(p.ncols(), 2);
    for row in p.rows() {
        assert!(row
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
        assert!((row[0] + row[1] - 1.0).abs() <= 1e-12);
    }
}

fn accuracy(p: &Array2<f64>, y: &Array1<f64>) -> f64 {
    p.rows()
        .into_iter()
        .zip(y.iter())
        .filter(|(r, t)| (r[1] >= 0.5) == (**t > 0.5))
        .count() as f64
        / y.len() as f64
}

fn config() -> PartitionConfig {
    PartitionConfig {
        n_partitions: 2,
        specialist_estimators: 5,
        specialist_max_depth: 3,
        specialist_learning_rate: 0.15,
        ..PartitionConfig::default()
    }
}

// The public training/adaptation path currently does not propagate the
// partitioner's random_seed to its auto-created specialist models. Separately
// train explicitly seeded specialists for strict cross-version probability
// parity, without changing production behavior in a dependency-only PR.
fn seeded_specialists(
    centroids: Vec<Vec<f64>>,
    x: &Array2<f64>,
    y: &Array1<f64>,
    seed: u64,
) -> PartitionedClassifier {
    let mut clf = PartitionedClassifier::new(config());
    clf.centroids = centroids;
    let assigned = clf.assign_to_partitions_view(x.view());
    for cluster in 0..2 {
        let idx: Vec<usize> = assigned
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p == cluster).then_some(i))
            .collect();
        assert!(idx.len() >= 10);
        let xp = Array2::from_shape_fn((idx.len(), x.ncols()), |(i, j)| x[[idx[i], j]]);
        let yp = Array1::from_iter(idx.iter().map(|&i| y[i]));
        let mut model = OptimizedPKBoostShannon::auto(xp.view(), yp.view());
        model.n_estimators = 5;
        model.max_depth = 3;
        model.learning_rate = 0.15;
        model.early_stopping_rounds = 50;
        model.mi_weight = 0.3;
        model.random_seed = Some(seed + cluster as u64);
        model.fit(xp.view(), yp.view(), None, false).unwrap();
        clf.specialists.push(model);
    }
    clf.fitted = true;
    clf
}

#[test]
fn partition_training_prediction_and_adaptation() {
    let (x_train, y_train) = split(1001, 64, false);
    let (x_val, y_val) = split(1002, 20, false);
    let (x_before, y_before) = split(1003, 20, false);
    let (x_observe, y_observe) = split(1004, 64, true);
    let (x_adapt, y_adapt) = split(1005, 64, true);
    let (x_after, y_after) = split(1006, 20, true);

    let mut clf = PartitionedClassifier::new(config());
    clf.set_random_seed(20261222);
    clf.partition_data(x_train.view(), y_train.view(), false);
    let train_routes = clf.assign_to_partitions_view(x_train.view());
    let count0 = train_routes.iter().filter(|&&p| p == 0).count();
    assert_eq!(count0, 64);
    let before_routes = clf.assign_to_partitions_view(x_before.view());
    let after_routes = clf.assign_to_partitions_view(x_after.view());
    clf.train_specialists_with_validation(
        x_train.view(),
        y_train.view(),
        Some((x_val.view(), y_val.view())),
        false,
    )
    .unwrap();
    let before = clf.predict_proba(x_before.view()).unwrap();
    assert_probabilities(&before);
    assert_eq!(
        clf.predict(x_before.view()).unwrap().len(),
        x_before.nrows()
    );

    // Observe a distinct labeled drift batch, then explicitly exercise
    // adaptation on another disjoint buffer. Evaluation is a third split.
    let mut drifted = clf.observe_batch(x_observe.view(), y_observe.view());
    drifted.sort_unstable();
    clf.metamorph_partitions(&[0, 1], x_adapt.view(), y_adapt.view(), false)
        .unwrap();
    let after = clf.predict_proba(x_after.view()).unwrap();
    assert_probabilities(&after);
    assert_eq!(clf.predict(x_after.view()).unwrap().len(), x_after.nrows());

    let seeded_before = seeded_specialists(clf.centroids.clone(), &x_train, &y_train, 54321);
    let seeded_after = seeded_specialists(clf.centroids.clone(), &x_adapt, &y_adapt, 54322);
    let sb = seeded_before.predict_proba(x_before.view()).unwrap();
    let sa = seeded_after.predict_proba(x_after.view()).unwrap();
    assert_probabilities(&sb);
    assert_probabilities(&sa);
    println!(
        "DRB_E2E_JSON {}",
        json!({
            "train_routes": train_routes, "before_routes": before_routes, "after_routes": after_routes,
            "observed_drift_partitions": drifted,
            "public_before_accuracy": accuracy(&before, &y_before),
            "public_after_accuracy": accuracy(&after, &y_after),
            "seeded_before_probabilities": sb.iter().copied().collect::<Vec<_>>(),
            "seeded_after_probabilities": sa.iter().copied().collect::<Vec<_>>(),
            "public_specialists_training_seeded": false,
            "split_seeds": [1001, 1002, 1003, 1004, 1005, 1006],
        })
    );
}

#[test]
fn partition_rng_seed_is_repeatable_and_entropy_path_runs() {
    let (x, y) = split(1001, 64, false);
    for method in [PartitionMethod::KMeans, PartitionMethod::Random] {
        let make = || {
            PartitionedClassifier::new(PartitionConfig {
                partition_method: method,
                ..config()
            })
        };
        let mut a = make();
        let mut b = make();
        a.set_random_seed(42);
        b.set_random_seed(42);
        a.partition_data(x.view(), y.view(), false);
        b.partition_data(x.view(), y.view(), false);
        assert_eq!(a.centroids, b.centroids);
        assert_eq!(
            a.assign_to_partitions_view(x.view()),
            b.assign_to_partitions_view(x.view())
        );
        let mut unseeded = make();
        unseeded.partition_data(x.view(), y.view(), false);
        assert_eq!(unseeded.centroids.len(), 2);
        assert!(unseeded.centroids.iter().flatten().all(|v| v.is_finite()));
    }
}

use super::*;
use crate::{metrics::AUCCalculator, tree::TreeParams};
use rand::{rngs::StdRng, seq::SliceRandom, RngExt, SeedableRng};

#[derive(Serialize, Deserialize, Debug, PartialEq)]
pub(super) enum Stop {
    Limit,
    Stationary,
    Unsplittable,
    RejectedStep,
    Validation,
    InsufficientCurvature,
    EmptySample,
}

struct Selection {
    auc: AUCCalculator,
    recent: Vec<f64>,
    best: Option<(f64, usize)>,
    stale: usize,
    last: usize,
}
pub(super) const AP_IMPROVEMENT: f64 = 1e-5;
impl Selection {
    fn evaluate<const B: bool>(&mut self, k: usize, raw: &[f64], y: &[f64]) -> Result<bool> {
        self.last = k;
        let score = if B {
            self.auc
                .prepare(&raw.iter().copied().map(guard::sigmoid).collect::<Vec<_>>());
            if self.recent.len() == 3 {
                self.recent.remove(0);
            }
            self.recent.push(self.auc.pr_auc(y));
            self.recent.iter().sum::<f64>() / self.recent.len() as f64
        } else {
            -(guard::sum(raw.iter().zip(y).map(|(f, y)| (f - y).powi(2))) / raw.len() as f64).sqrt()
        };
        require(score.is_finite(), "nonfinite validation score")?;
        if self
            .best
            .is_none_or(|(best, _)| score > best + if B { AP_IMPROVEMENT } else { 0. })
        {
            self.best = Some((score, k));
            self.stale = 0;
        } else {
            self.stale += 1;
        }
        Ok(if B {
            self.stale >= 75
        } else {
            k - self.best.ok_or("missing checkpoint")?.1 >= 50
        })
    }
}

pub(super) fn train<const B: bool>(
    c: &Config,
    x: ArrayView2<f64>,
    targets: ArrayView1<f64>,
    validation: Option<Pair>,
    verbose: bool,
    mut observe: impl FnMut(&[f64], &[f64], &[OptimizedTreeShannon]),
) -> Result<State> {
    let y = targets.as_slice().ok_or("target layout")?;
    let n = y.len();
    let base = if B {
        let positives = y.iter().filter(|&&z| z == 1.).count();
        (positives as f64).ln() - ((n - positives) as f64).ln()
    } else {
        guard::mean(y)?
    };
    let mut histogram = OptimizedHistogramBuilder::new(32);
    histogram.fit(x);
    let bins = histogram.transform_transposed_u8(x);
    let held = validation.map(|(a, b)| (histogram.transform_transposed_u8(a), b.to_vec()));
    let mut valid = vec![base; held.as_ref().map_or(0, |(_, y)| y.len())];
    let mut raw = vec![base; n];
    let mut rng = match c.random_seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None if B => rand::make_rng::<StdRng>(),
        None => StdRng::seed_from_u64(42),
    };
    let mut selection = Selection {
        auc: AUCCalculator::new(),
        recent: vec![],
        best: None,
        stale: 0,
        last: 0,
    };
    let mut trees = Vec::new();
    let mut steps = Vec::new();
    let mut stop = Stop::Limit;
    let zeros = if B { vec![] } else { vec![0.; n] };
    for k in 1..=c.n_estimators {
        let (g, h): (Vec<_>, Vec<_>) = raw
            .iter()
            .zip(y)
            .map(|(&f, &z)| {
                if B {
                    guard::derivatives(f, z)
                } else {
                    (f - z, 1.)
                }
            })
            .unzip();
        // Bound all in-bin gradient sums and their squares before using legacy histograms.
        let cap = f64::MAX.sqrt() / (2. * n as f64);
        require(
            g.iter().all(|z| z.abs() <= cap),
            "gradient magnitude exceeds representable split arithmetic",
        )?;
        if g.iter().all(|&z| z == 0.) {
            stop = Stop::Stationary;
            break;
        }
        // Structural impossibility is determined on the full training set.
        // A noisy sample mean must not displace an optimal constant intercept.
        if n < c.min_samples_split || histogram.n_bins_per_feature.iter().all(|&k| k == 1) {
            stop = Stop::Unsplittable;
            break;
        }
        let rows: Vec<_> = (0..n)
            .filter(|_| c.subsample == 1. || rng.random::<f64>() < c.subsample)
            .collect();
        if rows.is_empty() {
            require(!trees.is_empty(), "no progress: empty row sample")?;
            stop = Stop::EmptySample;
            break;
        }
        if !rows.iter().any(|&i| h[i] > 0.) && c.reg_lambda == 0. {
            require(!trees.is_empty(), "no progress: insufficient curvature")?;
            stop = Stop::InsufficientCurvature;
            break;
        }
        let mut features: Vec<_> = (0..x.ncols()).collect();
        let count = ((c.colsample_bytree * x.ncols() as f64) as usize).max(1);
        if count < features.len() {
            features.shuffle(&mut rng);
            features.truncate(count);
            features.sort_unstable();
        }
        let params = TreeParams {
            release: true,
            min_samples_split: c.min_samples_split,
            min_child_weight: c.min_child_weight,
            reg_lambda: c.reg_lambda,
            gamma: c.gamma,
            mi_weight: if B { 0.3 } else { 0. },
            n_bins_per_feature: features
                .iter()
                .map(|&j| histogram.n_bins_per_feature[j])
                .collect(),
            feature_elimination_threshold: 0.01,
        };
        let mut tree = OptimizedTreeShannon::new(c.max_depth);
        tree.fit_optimized_internal(
            &bins,
            crate::tree::TrainingRows {
                y: if B { y } else { &zeros },
                grad: &g,
                hess: &h,
            },
            &rows,
            &features,
            &params,
            None,
        );
        require(
            tree.validate_release(c.max_depth, &histogram.n_bins_per_feature),
            "invalid proposed tree or insufficient leaf curvature",
        )?;
        let leaves = tree.coefficients();
        let direction: Vec<_> = (0..n)
            .map(|i| tree.predict_from_transposed(&bins, i))
            .collect();
        let proposal = guard::Proposal {
            c,
            y,
            raw: &raw,
            direction: &direction,
            leaves: &leaves,
        };
        let accepted = if B {
            proposal.binary()?
        } else {
            proposal.mse()?
        };
        let Some(step) = accepted else {
            if leaves.len() == 1 && rows.len() == n {
                stop = Stop::Unsplittable;
            } else {
                require(
                    !trees.is_empty(),
                    "no progress: first proposed step rejected",
                )?;
                stop = Stop::RejectedStep;
            }
            break;
        };
        if verbose {
            println!(
                "tree {k}, applied alpha {}, objective change {}",
                step.alpha, step.change
            );
        }
        tree.scale_leaf_values(step.alpha);
        for (v, u) in raw.iter_mut().zip(direction) {
            *v += step.alpha * u;
        }
        require(
            raw.iter().all(|v| v.is_finite()),
            "nonfinite training margin",
        )?;
        if let Some((data, _)) = &held {
            for (i, v) in valid.iter_mut().enumerate() {
                *v += tree.predict_from_transposed(data, i);
            }
            require(
                valid.iter().all(|v| v.is_finite()),
                "nonfinite validation margin",
            )?;
        }
        trees.push(tree);
        steps.push(step);
        observe(&raw, &valid, &trees);
        if let Some((_, labels)) = &held {
            let cadence = if B { 20 } else { 10 };
            if (k == 1 || k % cadence == 0 || k == c.n_estimators)
                && selection.evaluate::<B>(k, &valid, labels)?
            {
                stop = Stop::Validation;
                break;
            }
        }
    }
    let completed = trees.len();
    if let Some((_, labels)) = &held {
        if completed > selection.last {
            selection.evaluate::<B>(completed, &valid, labels)?;
        }
        if let Some((_, k)) = selection.best {
            trees.truncate(k);
            steps.truncate(k);
        }
    }
    Ok(State {
        version: 3,
        best_iteration: trees.len().checked_sub(1),
        // Score is smoothed AP for binary and positive RMSE for MSE.
        best_score: selection
            .best
            .map(|(score, _)| if B { score } else { -score }),
        contract: contract::<B>().into(),
        fitted: true,
        objective: if B { "binary" } else { "mse" }.into(),
        config: c.clone(),
        width: x.ncols(),
        base,
        histogram,
        trees,
        steps,
        completed,
        validation_used: held.is_some(),
        stop,
    })
}

#[cfg(test)]
#[test]
fn isolated_positive_below_child_minimum() {
    use ndarray::{array, Array2};
    let x = Array2::from_shape_fn((10000, 1), |(i, _)| f64::from(i == 0));
    let y = x.column(0);
    let v = array![[0.], [1.], [0.5]];
    let vy = array![0., 1., 0.];
    for rate in [0.05, 0.25, 0.5, 1.] {
        let cfg = Config {
            learning_rate: rate,
            max_depth: 1,
            n_estimators: 6,
            min_child_weight: 0.001,
            ..scope_tests::config()
        };
        let s = train::<true>(
            &cfg,
            x.view(),
            y,
            Some((v.view(), vy.view())),
            false,
            |_, _, _| panic!("unexpected split"),
        )
        .unwrap();
        assert_eq!(s.stop, Stop::Unsplittable);
        assert_eq!(s.completed, 0);
        let m = Binary {
            config: cfg,
            state: Some(s),
        };
        let restored = Binary::from_bytes(m.to_json().unwrap().as_bytes()).unwrap();
        assert!(restored
            .raw(v.view())
            .unwrap()
            .iter()
            .all(|&p| p == -9999_f64.ln()));
    }
}
#[cfg(test)]
#[test]
fn full_row_rejection() {
    use ndarray::array;
    let c = Config {
        n_estimators: 1,
        max_depth: 1,
        learning_rate: 0.1,
        reg_lambda: 0.,
        gamma: 0.5,
        ..scope_tests::config()
    };
    let mut m = Mse::new(c).unwrap();
    let x = array![[-1.], [1.]];
    m.fit(x.view(), array![3., 3.].view(), None, false).unwrap();
    let old = m.to_json().unwrap();
    let err = m
        .fit(x.view(), array![-1., 1.].view(), None, false)
        .unwrap_err();
    assert!(err.contains("no progress"));
    assert_eq!(m.to_json().unwrap(), old);
}

#[cfg(test)]
#[test]
fn historical_prefix_replay() {
    use ndarray::{array, Array1, Array2};
    let x = Array2::from_shape_fn((10_000, 1), |(i, _)| i as f64);
    let y = Array1::from_shape_fn(10_000, |i| f64::from(i == 0));
    let held = array![[0.], [0.5], [1.], [125.5], [9987.5], [9999.]];
    let labels = array![1., 0., 0., 0., 0., 0.];
    let mut hist = OptimizedHistogramBuilder::new(32);
    hist.fit(x.view());
    let edges = &hist.bin_edges[0];
    let bin = |value: f64| {
        edges
            .iter()
            .position(|&e| e >= value)
            .unwrap_or(edges.len() - 1) as i16
    };
    for rate in [0.05, 0.25, 0.5, 1.] {
        let cfg = Config {
            learning_rate: rate,
            max_depth: 1,
            n_estimators: 6,
            min_samples_split: 4,
            min_child_weight: 0.001,
            random_seed: Some(42),
            ..scope_tests::config()
        };
        let mut traces = Vec::new();
        let s = train::<true>(
            &cfg,
            x.view(),
            y.view(),
            Some((held.view(), labels.view())),
            false,
            |raw, valid, trees| {
                let replay = |v: f64| {
                    trees
                        .iter()
                        .fold(-9999_f64.ln(), |f, t| f + t.predict_single(&[bin(v)]))
                };
                assert!(raw
                    .iter()
                    .zip(&x)
                    .all(|(&p, &value)| p.to_bits() == replay(value).to_bits()));
                assert!(valid
                    .iter()
                    .zip(&held)
                    .all(|(&p, &value)| p.to_bits() == replay(value).to_bits()));
                traces.push((raw.to_vec(), valid.to_vec()));
            },
        )
        .unwrap();
        assert_eq!(s.completed, traces.len());
        assert_eq!(traces.len(), 6);
        let keep = s.trees.len();
        let m = Binary {
            config: cfg,
            state: Some(s),
        };
        let restored = Binary::from_bytes(m.to_json().unwrap().as_bytes()).unwrap();
        for model in [m, restored] {
            assert_eq!(model.raw(x.view()).unwrap().to_vec(), traces[keep - 1].0);
            assert_eq!(model.raw(held.view()).unwrap().to_vec(), traces[keep - 1].1);
        }
    }
}

#[cfg(test)]
#[test]
fn histogram_and_dispatch() {
    use crate::{histogram_avx, histogram_scalar, optimized_data::CachedHistogram};
    use ndarray::{Array1, Array2};
    let x = Array2::from_shape_fn((256, 1), |(i, _)| (i / 2) as f64);
    let g = Array1::from_shape_fn(256, |i| ((i * 37) % 101) as f64 / 128. - 0.5);
    let h = Array1::<f64>::ones(256);
    let y = Array1::<f64>::zeros(256);
    let mut histogram = OptimizedHistogramBuilder::new(32);
    histogram.fit(x.view());
    let edges = &histogram.bin_edges[0];
    let bins = histogram.transform_transposed_u8(x.view());
    let build = |ids: &[usize]| {
        CachedHistogram::build_vectorized(
            &bins,
            &y.view(),
            &g.view(),
            &h.view(),
            ids,
            0,
            edges.len(),
        )
    };
    let all: Vec<_> = (0..256).collect();
    let parent = build(&all);
    assert_eq!(
        parent.subtract(&build(&all[..91])).bins,
        build(&all[91..]).bins
    );
    let mut scalar = vec![[0.; 4]; edges.len()];
    let mut dispatched = scalar.clone();
    for i in all {
        let j = edges.iter().position(|&v| v >= x[[i, 0]]).unwrap();
        assert_eq!(bins.features[[0, i]] as usize, j);
        // SAFETY: these are separate uniquely borrowed live four-double bins.
        unsafe {
            histogram_scalar::add_sample(&mut scalar[j], g[i], h[i], 0.);
            histogram_avx::add_sample(&mut dispatched[j], g[i], h[i], 0.);
        }
    }
    assert_eq!(parent.bins, scalar);
    assert_eq!(scalar, dispatched);
    for (left, right) in scalar.iter_mut().zip(&mut dispatched) {
        let delta = [-0.25, 1.5, 0.125, 2.0];
        // SAFETY: both buffers own distinct live bins and delta is separate.
        unsafe {
            histogram_scalar::add_stat(left, &delta);
            histogram_avx::add_stat(right, &delta);
        }
        assert_eq!(left.map(f64::to_bits), right.map(f64::to_bits));
    }
    let c = Config {
        n_estimators: 1,
        max_depth: 1,
        learning_rate: 1.,
        reg_lambda: 0.,
        ..scope_tests::config()
    };
    let mut model = Mse::new(c).unwrap();
    model.fit(x.view(), g.view(), None, false).unwrap();
    let m = model.fitted().unwrap();
    let mut best = (0., 0);
    for (j, &edge) in edges.iter().enumerate().take(edges.len() - 1) {
        let count = x.iter().filter(|&&v| v <= edge).count();
        let left = g.iter().take(count).map(|v| m.base - v).sum::<f64>();
        let right = g.iter().skip(count).map(|v| m.base - v).sum::<f64>();
        let score = 0.5 * (left.powi(2) / count as f64 + right.powi(2) / (256 - count) as f64);
        if score > best.0 {
            best = (score, j);
        }
    }
    let value: serde_json::Value = serde_json::from_str(&model.to_json().unwrap()).unwrap();
    assert_eq!(value["trees"][0]["split_thresholds"][0], best.1);
    assert!((m.steps[0].change + best.0).abs() < 1e-12);
}

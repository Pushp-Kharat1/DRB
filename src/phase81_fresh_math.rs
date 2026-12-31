// Fresh ordinary-domain mathematical invariants, independent reference calculations.
// Place as tests/phase81_math.rs in an isolated crate copy. No automatic adaptation, malformed,
// extreme or review-blocked inputs. Predicate tolerance chosen before running.
use crate::huber_loss::HuberLoss;
use crate::loss::{OptimizedShannonLoss, PoissonLoss};
use crate::regression::{MSELoss as RegressionMSELoss, PKBoostRegressor, RegressionLossType};
use ndarray::{Array1, Array2};
const TOL: f64 = 2e-12;

fn close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0),
        "actual={a:.17e}, expected={b:.17e}, tol={tol}"
    );
}
fn close_vec(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (&p, &q) in a.iter().zip(b) {
        close(p, q, TOL);
    }
}

#[test]
fn fresh_huber_auto_mad_translation() {
    // Sorted targets [-3,-1,0,2,6], median 0, distances [0,1,2,3,6], MAD 2.
    // A +17 translation cannot change dispersion; a x3 scale triples it.
    for (shift, scale) in [(0.0, 1.0), (17.0, 1.0), (-21.0, 1.0), (13.0, 3.0)] {
        let ys: Vec<f64> = [-3., -1., 0., 2., 6.]
            .iter()
            .map(|&v| shift + scale * v)
            .collect();
        close(HuberLoss::auto(&ys).delta, 1.35 * 2.0 * scale, TOL);
    }
    // Preserve existing low-dispersion floor, not a new delta policy.
    close(HuberLoss::auto(&[17.; 5]).delta, 0.1, TOL);
}

#[test]
fn fresh_loss_interior_gradients_from_independent_reference() {
    let eps = 1e-5;
    let fd = |f: &dyn Fn(f64) -> f64, x: f64| (f(x + eps) - f(x - eps)) / (2.0 * eps);
    let fdd = |f: &dyn Fn(f64) -> f64, x: f64| (f(x + eps) - 2.0 * f(x) + f(x - eps)) / (eps * eps);
    for y in [0., 1.] {
        for raw in [-1.7, -0.4, 0.7, 2.1] {
            for w in [1., 3.5] {
                let w_eff = if y == 1.0 { w } else { 1. };
                let f = |z: f64| w_eff * (z.exp().ln_1p() - y * z);
                let (g, h) = OptimizedShannonLoss::new().gradient_hessian(&[y], &[raw], w);
                close(g[0], fd(&f, raw), 2e-9);
                close(h[0], fdd(&f, raw), 3e-5);
            }
        }
    }
    for y in [0., 2., 8.] {
        for raw in [-1.1, 0.4, 1.6] {
            let f = |z: f64| z.exp() - y * z;
            let (g, h) = PoissonLoss::gradient_hessian(&[y], &[raw]);
            close(g[0], fd(&f, raw), 2e-9);
            close(h[0], fdd(&f, raw), 6e-5);
        }
    }
    for (y, raw) in [(-1.5, 0.4), (2.0, 2.2), (1.0, -2.0), (3.0, 4.25)] {
        let f = |z: f64| 0.5 * (z - y).powi(2);
        let m = RegressionMSELoss::new();
        close(m.gradient(&[y], &[raw])[0], fd(&f, raw), 2e-9);
        close(m.hessian(&[y])[0], fdd(&f, raw), 3e-5);
        let d = 0.9;
        let f = |z: f64| {
            let r = (z - y).abs();
            if r < d {
                0.5 * r * r
            } else {
                d * (r - 0.5 * d)
            }
        };
        let m = HuberLoss::new(d);
        close(m.gradient(&[y], &[raw])[0], fd(&f, raw), 2e-9);
        close(m.hessian(&[y], &[raw])[0], fdd(&f, raw), 3e-5);
    }
}

fn cfg(loss: RegressionLossType, n: usize) -> PKBoostRegressor {
    let mut m = PKBoostRegressor::new().with_loss(loss);
    m.n_estimators = n;
    m.learning_rate = 0.25;
    m.max_depth = 2;
    m.min_samples_split = 2;
    m.min_child_weight = 0.0;
    m.reg_lambda = 2.0;
    m.subsample = 1.0;
    m.colsample_bytree = 1.0;
    m.random_seed = 81021;
    m.early_stopping_rounds = 100;
    m.histogram_bins = 11;
    m
}
fn response(loss: RegressionLossType, raw: f64) -> f64 {
    match loss {
        RegressionLossType::Poisson => raw.exp(),
        _ => raw,
    }
}
fn ref_per_row(loss: RegressionLossType, y: f64, raw: f64) -> (f64, f64) {
    match loss {
        RegressionLossType::MSE => (raw - y, 1.0),
        RegressionLossType::Huber { delta } => {
            let e = raw - y;
            (
                e.clamp(-delta, delta),
                if e.abs() <= delta { 1.0 } else { 0.0 },
            )
        }
        RegressionLossType::Poisson => (raw.exp() - y, raw.exp()),
    }
}

#[test]
fn fresh_constant_feature_newton_trajectory_and_uncertainty_all_objectives() {
    let x = Array2::from_elem((7, 1), 2.0);
    let probe = Array2::from_elem((3, 1), 2.0);
    let fixture = [0., 0., 1., 1., 2., 3., 10.];
    let y = Array1::from_vec(fixture.to_vec());
    for loss in [
        RegressionLossType::MSE,
        RegressionLossType::Huber { delta: 0.8 },
        RegressionLossType::Poisson,
    ] {
        let mut m = cfg(loss, 4);
        m.min_samples_split = 8; // Root only regardless of candidate gain.
        m.fit(x.view(), y.view(), None, false).unwrap();
        assert_eq!(m.trees.len(), 4);
        let mean = fixture.iter().sum::<f64>() / fixture.len() as f64;
        let mut raw = match loss {
            RegressionLossType::Poisson => mean.ln(),
            _ => mean,
        };
        let mut stages = vec![response(loss, raw)];
        for _ in 0..4 {
            let (g, h) = fixture.iter().fold((0., 0.), |(gs, hs), &t| {
                let (g, h) = ref_per_row(loss, t, raw);
                (gs + g, hs + h)
            });
            raw += 0.25 * (-g / (h + 2.0));
            stages.push(response(loss, raw));
        }
        let preds = m.predict(probe.view()).unwrap();
        let (points, disp) = m.predict_with_uncertainty(probe.view()).unwrap();
        let expected_mean = stages.iter().sum::<f64>() / stages.len() as f64;
        let expected_disp = (stages
            .iter()
            .map(|q| (q - expected_mean).powi(2))
            .sum::<f64>()
            / stages.len() as f64)
            .sqrt();
        for (j, &p) in preds.iter().enumerate() {
            close(p, *stages.last().unwrap(), TOL);
            close(points[j], p, TOL);
            close(disp[j], expected_disp, TOL);
        }
    }
}

#[test]
fn fresh_regression_checkpoint_response_and_ensemble_prefix_all_objectives() {
    // Fixed distinct cohort, no observed-label reuse. The independent reference
    // scores every actual trained tree prefix at exactly the declared checkpoints.
    let x = Array2::from_shape_fn((48, 2), |(i, j)| {
        if j == 0 {
            i as f64 / 4.0
        } else {
            ((i * 7) % 13) as f64
        }
    });
    let xv = Array2::from_shape_fn((19, 2), |(i, j)| {
        if j == 0 {
            (i as f64 + 0.5) / 2.0
        } else {
            ((i * 11) % 13) as f64 + 0.125
        }
    });
    let y = Array1::from_iter(
        (0..48).map(|i| 1.0 + ((i * 17) % 19) as f64 / 2.0 + if i >= 24 { 4.0 } else { 0.0 }),
    );
    let yv = Array1::from_iter(
        (0..19).map(|i| 1.0 + ((i * 11) % 19) as f64 / 2.0 + if i >= 9 { 4.0 } else { 0.0 }),
    );
    for loss in [
        RegressionLossType::MSE,
        RegressionLossType::Huber { delta: 1.7 },
        RegressionLossType::Poisson,
    ] {
        let mut full = cfg(loss, 11);
        full.fit(x.view(), y.view(), None, false).unwrap();
        let hb = full.histogram_builder.as_ref().unwrap();
        let bin = hb.transform_transposed_u8(xv.view());
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        let base = if matches!(loss, RegressionLossType::Poisson) {
            mean.ln()
        } else {
            mean
        };
        let mut raw = vec![base; yv.len()];
        let mut best_rmse = f64::INFINITY;
        let mut best_count = 0;
        let mut best_preds = vec![];
        for (i, tree) in full.trees.iter().enumerate() {
            for (r, s) in raw.iter_mut().enumerate() {
                *s += full.learning_rate * tree.predict_from_transposed(&bin, r);
            }
            if [1, 10, 11].contains(&(i + 1)) {
                let current: Vec<f64> = raw.iter().map(|&s| response(loss, s)).collect();
                let rmse = (current
                    .iter()
                    .zip(yv.iter())
                    .map(|(p, t)| (p - t).powi(2))
                    .sum::<f64>()
                    / yv.len() as f64)
                    .sqrt();
                if rmse < best_rmse {
                    best_rmse = rmse;
                    best_count = i + 1;
                    best_preds = current;
                }
            }
        }
        close_vec(
            full.predict(xv.view()).unwrap().as_slice().unwrap(),
            &raw.iter().map(|&q| response(loss, q)).collect::<Vec<_>>(),
        );
        let mut selected = cfg(loss, 11);
        selected
            .fit(x.view(), y.view(), Some((xv.view(), yv.view())), false)
            .unwrap();
        assert_eq!(selected.trees.len(), best_count);
        close_vec(
            selected.predict(xv.view()).unwrap().as_slice().unwrap(),
            &best_preds,
        );
        let (p, spread) = selected.predict_with_uncertainty(xv.view()).unwrap();
        close_vec(p.as_slice().unwrap(), &best_preds);
        assert!(spread.iter().all(|v| v.is_finite() && *v >= 0.0));
        // Successful refit should replace retained prefix and bins; compare a fresh fit.
        let y2 = y.mapv(|v| v + 2.0);
        selected.fit(x.view(), y2.view(), None, false).unwrap();
        let mut fresh = cfg(loss, 11);
        fresh.fit(x.view(), y2.view(), None, false).unwrap();
        assert_eq!(selected.trees.len(), fresh.trees.len());
        close_vec(
            selected.predict(xv.view()).unwrap().as_slice().unwrap(),
            fresh.predict(xv.view()).unwrap().as_slice().unwrap(),
        );
    }
}

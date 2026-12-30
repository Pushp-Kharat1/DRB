//! Opt-in restricted diagnostic surface. Never derive Deserialize on a live model.
pub(crate) mod decode;
mod guard;
mod train;
use crate::{
    histogram_builder::{BinConvention, OptimizedHistogramBuilder},
    tree::OptimizedTreeShannon,
};
use ndarray::{Array1, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};
type Result<T> = std::result::Result<T, String>;
type Pair<'a> = (ArrayView2<'a, f64>, ArrayView1<'a, f64>);
pub type Binary = Model<true>;
pub type Mse = Model<false>;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub n_estimators: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_child_weight: f64,
    pub reg_lambda: f64,
    pub gamma: f64,
    pub subsample: f64,
    pub colsample_bytree: f64,
    pub scale_pos_weight: f64,
    #[serde(deserialize_with = "Option::deserialize")]
    pub random_seed: Option<u64>,
}
fn require(ok: bool, msg: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(msg.into())
    }
}
impl Config {
    pub fn validate(&self) -> Result<()> {
        require(
            self.scale_pos_weight == 1.0,
            "scale_pos_weight must be exactly one",
        )?;
        require(
            (1..=16).contains(&self.max_depth)
                && (1..=10000).contains(&self.n_estimators)
                && self.n_estimators <= 1_000_000usize >> (self.max_depth + 1)
                && (2..=16_000_000).contains(&self.min_samples_split),
            "unsupported dimensions or tree capacity",
        )?;
        require(
            [self.learning_rate, self.subsample, self.colsample_bytree]
                .iter()
                .all(|&v| v > 0. && v <= 1.)
                && [self.min_child_weight, self.reg_lambda, self.gamma]
                    .iter()
                    .all(|&v| v >= 0. && v.is_finite()),
            "invalid learning, sampling or penalty parameter",
        )
    }
}
fn matrix(x: ArrayView2<f64>, width: usize) -> Result<()> {
    require(
        x.ncols() == width
            && (1..=4096).contains(&width)
            && x.nrows() > 0
            && x.len() <= 16_000_000
            && x.is_standard_layout()
            && x.iter().all(|v| v.is_finite()),
        "expected bounded, nonempty C-order finite matrix with fitted width",
    )
}
fn pair<const B: bool>((x, y): Pair, width: usize) -> Result<()> {
    matrix(x, width)?;
    require(
        x.nrows() == y.len()
            && y.is_standard_layout()
            && y.iter()
                .all(|&v| v.is_finite() && (!B || v == 0. || v == 1.)),
        "invalid target shape, layout or values",
    )?;
    require(
        !B || (y.iter().any(|&v| v == 0.) && y.iter().any(|&v| v == 1.)),
        "binary targets require both classes",
    )
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    version: u32,
    #[serde(deserialize_with = "decode::bounded::<_,_,10000>")]
    steps: Vec<guard::Applied>,
    completed: usize,
    validation_used: bool,
    #[serde(deserialize_with = "Option::deserialize")]
    best_iteration: Option<usize>,
    #[serde(deserialize_with = "Option::deserialize")]
    best_score: Option<f64>,
    stop: train::Stop,
    contract: String,
    fitted: bool,
    objective: String,
    config: Config,
    width: usize,
    base: f64,
    histogram: OptimizedHistogramBuilder,
    #[serde(deserialize_with = "decode::bounded::<_,_,10000>")]
    trees: Vec<OptimizedTreeShannon>,
}
impl State {
    // Necessary checkpoint chronology only. A final off-cadence evaluation
    // after a pre-step stop can select a prefix but cannot change its reason.
    fn feasible_stop<const B: bool>(&self) -> bool {
        use train::Stop;
        let k = self.completed;
        let best = self.trees.len();
        if !self.validation_used || k == 0 || best == k {
            return self.stop != Stop::Validation;
        }
        let cadence = if B { 20 } else { 10 };
        if best == 0 || best > k || (best != 1 && best % cadence != 0) {
            return false;
        }
        let previous = (((k - 1) / cadence) * cadence).max(1);
        let expired = |at: usize| {
            if B {
                at / cadence - best / cadence + usize::from(at % cadence != 0 && at != best) >= 75
            } else {
                at - best >= 50
            }
        };
        if expired(previous) {
            return false;
        }
        let scheduled = k % cadence == 0 || k == self.config.n_estimators;
        (self.stop == Stop::Validation) == (scheduled && expired(k))
    }

    // Only draw conclusions that follow from the retained prefix. A validation
    // rollback can discard every tree after best, including the terminal update.
    fn feasible_history<const B: bool>(&self) -> bool {
        use train::Stop;
        let rows = 16_000_000 / self.width;
        if self.completed > 0
            && (rows < self.config.min_samples_split
                || self.histogram.n_bins_per_feature.iter().all(|&n| n == 1))
        {
            return false;
        }
        if self.stop == Stop::InsufficientCurvature && (!B || self.config.reg_lambda != 0.) {
            return false;
        }
        if !B {
            return true;
        }
        // Unit weighting and both labels imply a finite log-count ratio.
        if self.base.abs() > ((rows - 1) as f64).ln() {
            return false;
        }
        if self.completed != self.trees.len()
            || !matches!(self.stop, Stop::Stationary | Stop::InsufficientCurvature)
        {
            return true;
        }
        // Bound every possible raw path, without assuming the identities of
        // sampled rows. Underflow is necessary for either binary zero condition.
        let (mut low, mut high) = (self.base, self.base);
        for tree in &self.trees {
            let values = tree.coefficients();
            low += values.iter().copied().fold(f64::INFINITY, f64::min);
            high += values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        }
        if self.stop == Stop::Stationary {
            guard::derivatives(low, 0.).0 == 0. && guard::derivatives(high, 1.).0 == 0.
        } else {
            guard::derivatives(low, 0.).1 == 0. || guard::derivatives(high, 1.).1 == 0.
        }
    }

    fn check<const B: bool>(&self) -> Result<()> {
        self.config.validate()?;
        let h = &self.histogram;
        require(
            self.version == 3
                && self.fitted
                && self.contract == contract::<B>()
                && self.config.n_estimators.saturating_mul(self.width) <= 2_000_000
                && self.objective == if B { "binary" } else { "mse" }
                && self.base.is_finite()
                && (1..=4096).contains(&self.width)
                && h.max_bins == 32
                && h.bin_convention == BinConvention::ConsistentLowerBound
                && h.bin_edges.len() == self.width
                && h.n_bins_per_feature.len() == self.width
                && h.medians.len() == self.width
                && h.medians.iter().all(|v| v.is_finite()),
            "invalid schema or histogram",
        )?;
        for (edges, &n) in h.bin_edges.iter().zip(&h.n_bins_per_feature) {
            // Historical 32-bin quantiles include both endpoints.
            require(
                (1..=33).contains(&n)
                    && n == edges.len()
                    && edges.iter().all(|v| v.is_finite())
                    && edges.windows(2).all(|p| p[0] < p[1]),
                "invalid edges",
            )?;
        }
        require(
            (!self.trees.is_empty()
                || (self.completed == 0
                    && matches!(
                        self.stop,
                        train::Stop::Stationary | train::Stop::Unsplittable
                    )))
                && self.trees.len() == self.steps.len()
                && self.best_iteration == self.trees.len().checked_sub(1)
                && match self.best_score {
                    Some(score) => {
                        self.validation_used
                            && !self.trees.is_empty()
                            && score.is_finite()
                            && (if B {
                                // Each positive recall increment has precision >= 1/N.
                                // Allow a factor of two for summation roundoff.
                                let floor = 0.5 / ((16_000_000 / self.width) as f64);
                                let improvement = if self.trees.len() > 1 {
                                    train::AP_IMPROVEMENT
                                } else {
                                    0.
                                };
                                score >= floor + improvement && score <= 1.0 + 1e-12
                            } else {
                                score >= 0.0
                            })
                    }
                    None => !self.validation_used || self.trees.is_empty(),
                }
                && self.completed >= self.trees.len()
                && (self.validation_used || self.completed == self.trees.len())
                && self.feasible_stop::<B>()
                && (self.stop != train::Stop::EmptySample || self.config.subsample < 1.)
                && (self.completed < self.config.n_estimators
                    || matches!(self.stop, train::Stop::Limit | train::Stop::Validation))
                && self.completed <= self.config.n_estimators
                && (self.stop != train::Stop::Limit || self.completed == self.config.n_estimators)
                && self.trees.iter().zip(&self.steps).all(|(t, s)| {
                    let allowed = if B { 20 } else { 0 };
                    s.alpha > 0.
                        && (0..=allowed)
                            .any(|j| s.alpha == self.config.learning_rate * 0.5_f64.powi(j))
                        && s.change.is_finite()
                        && s.tolerance >= 64. * f64::EPSILON
                        && s.l2.is_finite()
                        && s.complexity.is_finite()
                        && s.change < -s.tolerance
                        && s.complexity == self.config.gamma * t.count_total_splits() as f64
                        && s.l2
                            == guard::sum(
                                t.coefficients()
                                    .into_iter()
                                    .map(|u| ((0.5 * self.config.reg_lambda) * u) * u),
                            )
                })
                && self.trees.len() <= self.config.n_estimators
                && self.trees.iter().all(|t| {
                    t.feature_indices.len()
                        == ((self.config.colsample_bytree * self.width as f64) as usize).max(1)
                        && t.feature_indices.windows(2).all(|pair| pair[0] < pair[1])
                        && t.validate_release(self.config.max_depth, &h.n_bins_per_feature)
                        && t.coefficients().iter().any(|&v| v != 0.)
                }),
            "invalid fitted tree",
        )?;
        require(
            self.feasible_history::<B>(),
            "inconsistent fitted training history",
        )
    }
}

pub struct Model<const B: bool> {
    config: Config,
    state: Option<State>,
}
impl<const B: bool> Model<B> {
    pub(crate) fn accepts(objective: Option<&str>) -> bool {
        if B {
            matches!(objective, None | Some("binary"))
        } else {
            objective == Some("mse")
        }
    }
    pub(crate) fn count(&self) -> Result<usize> {
        Ok(self.fitted()?.trees.len())
    }
    pub(crate) fn importance(&self) -> Result<Vec<f64>> {
        let s = self.fitted()?;
        let mut out = vec![0.; s.width];
        for tree in &s.trees {
            for f in tree.get_used_features() {
                out[f] += 1.;
            }
        }
        let total: f64 = out.iter().sum();
        if total > 0. {
            for x in &mut out {
                *x /= total;
            }
        }
        Ok(out)
    }
    pub fn new(config: Config) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            state: None,
        })
    }
    pub fn fit<'a>(
        &mut self,
        x: ArrayView2<'a, f64>,
        y: ArrayView1<'a, f64>,
        validation: Option<Pair<'a>>,
        verbose: bool,
    ) -> Result<()> {
        let c = &self.config;
        c.validate()?;
        pair::<B>((x, y), x.ncols())?;
        if let Some(v) = validation {
            pair::<B>(v, x.ncols())?;
        }
        require(
            c.n_estimators * x.ncols() <= 2_000_000,
            "feature index capacity exceeded",
        )?;
        let level_nodes = x.nrows().min(1usize << c.max_depth);
        let active_features = ((c.colsample_bytree * x.ncols() as f64) as usize).max(1);
        require(
            level_nodes <= 8_000_000 / 33 / active_features,
            "worst-case histogram level exceeds diagnostic allocation budget",
        )?;
        let state = train::train::<B>(c, x, y, validation, verbose, |_, _, _| {})?;
        state.check::<B>()?;
        // Verify serializability before publishing, without retaining a second model.
        serde_json::to_writer(decode::Size(0), &state).map_err(|e| e.to_string())?;
        self.state = Some(state);
        Ok(())
    }
    fn fitted(&self) -> Result<&State> {
        self.state.as_ref().ok_or_else(|| "not fitted".into())
    }
    pub fn raw(&self, x: ArrayView2<f64>) -> Result<Array1<f64>> {
        let s = self.fitted()?;
        matrix(x, s.width)?;
        let bins = s.histogram.transform_transposed_u8(x);
        let mut values = vec![s.base; x.nrows()];
        for t in &s.trees {
            for (i, v) in values.iter_mut().enumerate() {
                *v += t.predict_from_transposed(&bins, i);
            }
        }
        require(values.iter().all(|v| v.is_finite()), "nonfinite prediction")?;
        Ok(Array1::from(values))
    }
}
impl Binary {
    pub fn predict_proba(&self, x: ArrayView2<f64>) -> Result<Array1<f64>> {
        Ok(self.raw(x)?.mapv(guard::sigmoid))
    }
    pub fn predict(&self, x: ArrayView2<f64>) -> Result<Array1<i32>> {
        Ok(self.predict_proba(x)?.mapv(|p| i32::from(p >= 0.5)))
    }
}
impl Mse {
    pub fn predict(&self, x: ArrayView2<f64>) -> Result<Array1<f64>> {
        self.raw(x)
    }
}

#[cfg(test)]
mod scope_tests {
    use super::*;
    use ndarray::array;
    pub(super) fn config() -> Config {
        Config {
            n_estimators: 3,
            learning_rate: 0.05,
            max_depth: 2,
            min_samples_split: 2,
            min_child_weight: 0.1,
            reg_lambda: 1.,
            gamma: 0.,
            subsample: 1.,
            colsample_bytree: 1.,
            scale_pos_weight: 1.,
            random_seed: Some(42),
        }
    }
    #[test]
    fn unit_and_capacity() {
        for w in [0., 3., f64::NAN, f64::INFINITY] {
            assert!(Binary::new(Config {
                scale_pos_weight: w,
                ..config()
            })
            .is_err());
        }
        assert!(Mse::new(Config {
            max_depth: usize::MAX,
            ..config()
        })
        .is_err());
    }
    #[test]
    fn transaction() {
        let x = array![[0.], [1.], [2.], [3.], [4.], [5.]];
        let y = array![0., 0., 0., 1., 1., 1.];
        let bad = array![0., 0., 0., 1., 1., 2.];
        let mut m = Binary::new(config()).unwrap();
        assert!(m.fit(x.view(), bad.view(), None, false).is_err());
        assert!(m.predict(x.view()).is_err());
        m.fit(x.view(), y.view(), None, false).unwrap();
        let before = m.predict_proba(x.view()).unwrap();
        assert!(m
            .fit(x.view(), y.view(), Some((x.view(), bad.view())), false)
            .is_err());
        assert_eq!(before, m.predict_proba(x.view()).unwrap());
        let mut r = Mse::new(config()).unwrap();
        r.fit(x.view(), bad.view(), None, false).unwrap();
        let before = r.predict(x.view()).unwrap();
        r.fit(x.view(), bad.view(), None, false).unwrap();
        assert_eq!(before, r.predict(x.view()).unwrap());
    }
}

// Private diagnostic schema. A future change to training semantics requires a new version.
fn contract<const B: bool>() -> &'static str {
    if B {
        "v2-unit-positional-armijo-raw-sigmoid"
    } else {
        "v2-unit-positional-mse-quadratic-identity"
    }
}
const MAX_BYTES: usize = 32 * 1024 * 1024;
impl<const B: bool> Model<B> {
    pub fn to_json(&self) -> Result<String> {
        let s = self.fitted()?;
        s.check::<B>()?;
        let mut output = decode::Output(Vec::new());
        serde_json::to_writer(&mut output, s).map_err(|e| e.to_string())?;
        String::from_utf8(output.0).map_err(|e| e.to_string())
    }
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        require(data.len() <= MAX_BYTES, "model exceeds diagnostic limit")?;
        let state: State = serde_json::from_slice(data).map_err(|e| e.to_string())?;
        state.check::<B>()?;
        Ok(Self {
            config: state.config.clone(),
            state: Some(state),
        })
    }
    pub fn restore(&mut self, data: &[u8]) -> Result<()> {
        let staged = Self::from_bytes(data)?;
        require(
            staged.config == self.config,
            "requested configuration differs from fitted configuration",
        )?;
        *self = staged;
        Ok(())
    }
    pub fn load(path: &std::path::Path) -> Result<Self> {
        use std::io::Read;
        let f = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let mut buf = Vec::new();
        f.take(MAX_BYTES as u64 + 1)
            .read_to_end(&mut buf)
            .map_err(|e| e.to_string())?;
        Self::from_bytes(&buf)
    }
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        use std::io::Write;
        let payload = self.to_json()?;
        let tmp = path.with_file_name(format!(
            ".brp-{}-{}.tmp",
            std::process::id(),
            rand::random::<u64>()
        ));
        let mut f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp)
            .map_err(|e| e.to_string())?;
        let result = f.write_all(payload.as_bytes()).and_then(|_| f.sync_all());
        drop(f);
        let result = result.and_then(|_| std::fs::rename(&tmp, path));
        if result.is_err() {
            let _ = std::fs::remove_file(tmp);
        }
        result.map_err(|e| e.to_string())
    }
}

#[cfg(test)]
#[test]
fn restore_transaction() {
    use ndarray::array;
    let mut m = Binary::new(scope_tests::config()).unwrap();
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.]];
    let y = array![0., 0., 0., 1., 1., 1.];
    m.fit(x.view(), y.view(), None, false).unwrap();
    let text = m.to_json().unwrap();
    assert!(Mse::from_bytes(text.as_bytes()).is_err());
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
    for (key, val) in [
        ("/version", 0),
        ("/width", 0),
        ("/config/scale_pos_weight", 3),
        ("/trees/0/left_children/0", 0),
        ("/trees/0/split_features/0", 1),
        ("/histogram/n_bins_per_feature/0", 0),
    ] {
        let mut bad = doc.clone();
        *bad.pointer_mut(key).unwrap() = val.into();
        assert!(m.restore(bad.to_string().as_bytes()).is_err(), "{key}");
        assert_eq!(m.to_json().unwrap(), text);
    }
    m.restore(text.as_bytes()).unwrap();
    assert_eq!(m.to_json().unwrap(), text);
}

#[test]
fn validation_chronology() {
    fn exercise<const B: bool>(early: usize, limit: usize, late: usize) {
        let mut c = scope_tests::config();
        c.n_estimators = 1;
        let mut m = Model::<B>::new(c).unwrap();
        let x = ndarray::Array2::from_shape_fn((40, 1), |(i, _)| i as f64);
        let y = x.column(0).mapv(|v| f64::from(v >= 20.));
        m.fit(x.view(), y.view(), Some((x.view(), y.view())), false)
            .unwrap();
        let original = m.to_json().unwrap();
        let mut doc: serde_json::Value = serde_json::from_str(&original).unwrap();
        for (count, max, reason, ok) in [
            (1, 1, "Validation", false),
            (early, early, "Validation", false),
            (limit, limit, "Validation", true),
            (limit, limit, "Limit", false),
            (limit, late + 1, "Validation", false),
            (limit, late + 1, "EmptySample", false),
            (limit, late + 1, "Unsplittable", true),
            (late, late + 1, "Validation", true),
            (late + 1, late + 1, "Validation", false),
            (late + 1, late + 1, "Limit", false),
        ] {
            doc["completed"] = count.into();
            doc["config"]["n_estimators"] = max.into();
            doc["stop"] = reason.into();
            let bytes = serde_json::to_vec(&doc).unwrap();
            assert_eq!(
                Model::<B>::from_bytes(&bytes).is_ok(),
                ok,
                "{B} {count} {max} {reason}"
            );
            if !ok {
                assert!(m.restore(&bytes).is_err());
                assert_eq!(original, m.to_json().unwrap());
            }
        }
    }
    exercise::<true>(1480, 1481, 1500);
    exercise::<false>(50, 51, 60);
}

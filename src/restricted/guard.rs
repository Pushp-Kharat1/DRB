//! Reference arithmetic only. The line search is over applied coefficients.
use super::*;

pub(super) fn sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut correction) = (0_f64, 0_f64);
    for v in values {
        let next = s + v;
        correction += if s.abs() >= v.abs() {
            (s - next) + v
        } else {
            (v - next) + s
        };
        s = next;
    }
    s + correction
}
pub(super) fn sigmoid(f: f64) -> f64 {
    let t = (-f.abs()).exp();
    if f >= 0. {
        1. / (1. + t)
    } else {
        t / (1. + t)
    }
}
pub(super) fn derivatives(f: f64, y: f64) -> (f64, f64) {
    let t = (-f.abs()).exp();
    (
        if y == 1. { -sigmoid(-f) } else { sigmoid(f) },
        t / ((1. + t) * (1. + t)),
    )
}
fn softplus(z: f64) -> f64 {
    z.max(0.) + (-z.abs()).exp().ln_1p()
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Applied {
    pub alpha: f64,
    pub change: f64,
    pub l2: f64,
    pub complexity: f64,
    pub tolerance: f64,
}
pub(super) struct Proposal<'a> {
    pub c: &'a Config,
    pub y: &'a [f64],
    pub raw: &'a [f64],
    pub direction: &'a [f64],
    pub leaves: &'a [f64],
}
impl Proposal<'_> {
    fn cost(&self, alpha: f64, delta: f64, mass: f64) -> Applied {
        let l2 = sum(self.leaves.iter().map(|v| {
            let u = v * alpha;
            ((0.5 * self.c.reg_lambda) * u) * u
        }));
        let complexity = self.c.gamma * (self.leaves.len() - 1) as f64;
        let change = sum([delta, l2, complexity].into_iter());
        let tolerance = 64. * f64::EPSILON * (mass + delta.abs() + l2 + complexity).max(1.);
        Applied {
            alpha,
            change,
            l2,
            complexity,
            tolerance,
        }
    }

    pub(super) fn binary(&self) -> Result<Option<Applied>> {
        let rows = || self.raw.iter().zip(self.y).zip(self.direction);
        let slope = sum(rows().map(|((&f, &y), &v)| derivatives(f, y).0 * v));
        require(slope.is_finite(), "nonfinite full-row derivative")?;
        if slope >= 0. {
            return Ok(None);
        }
        let mass = sum(rows().map(|((&f, &y), _)| softplus((1. - 2. * y) * f)));
        require(mass.is_finite(), "nonfinite training loss")?;
        for j in 0..=20 {
            let alpha = self.c.learning_rate * 0.5_f64.powi(j);
            let delta = sum(rows().map(|((&f, &y), &v)| {
                let sign = 1. - 2. * y;
                let old = sign * f;
                let new = sign * (f + alpha * v);
                let d = new - old;
                if d.abs() <= 0.5 {
                    // log((1+exp(new))/(1+exp(old))), without subtractive loss cancellation.
                    (sigmoid(old) * d.exp_m1()).ln_1p()
                } else {
                    softplus(new) - softplus(old)
                }
            }));
            let step = self.cost(alpha, delta, mass);
            if step.change.is_finite()
                && step.tolerance.is_finite()
                && step.change + step.tolerance <= 1e-4 * alpha * slope
            {
                return Ok(Some(step));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
#[test]
fn armijo() {
    let c = Config {
        learning_rate: 1.,
        reg_lambda: 0.,
        ..scope_tests::config()
    };
    let mut y = [0.; 20];
    y[0] = 1.;
    let mut v = [-1. / 0.95; 20];
    v[..2].fill(0.9 / 0.095);
    let p = Proposal {
        c: &c,
        y: &y,
        raw: &[-19_f64.ln(); 20],
        direction: &v,
        leaves: &[v[0], v[2]],
    };
    let step = p.binary().unwrap().unwrap();
    assert_eq!(step.alpha, 0.5);
    assert!((step.change + 1.318625288490722).abs() < 1e-12);
    for f in [-40., 40.] {
        let h = derivatives(f, 1.).1;
        assert!((h - 4.248354255291589e-18).abs() < 1e-32);
    }
    assert!(derivatives(40., 1.).0 < 0.);
    assert_eq!(derivatives(750., 1.), (-0., 0.));
}

pub(super) fn mean(y: &[f64]) -> Result<f64> {
    // Center first to preserve dyadic translations, scale when differences overflow.
    let offset = y[0];
    let n = y.len() as f64;
    let v = offset + sum(y.iter().map(|&z| (z - offset) / n));
    if v.is_finite() {
        return Ok(v);
    }
    let scale = y.iter().map(|v| v.abs()).fold(0., f64::max);
    let scaled = scale * (sum(y.iter().map(|v| v / scale)) / n);
    require(scaled.is_finite(), "unrepresentable MSE intercept")?;
    Ok(scaled)
}

impl Proposal<'_> {
    pub(super) fn mse(&self) -> Result<Option<Applied>> {
        let a = self.c.learning_rate;
        let rows = || self.raw.iter().zip(self.y).zip(self.direction);
        let mass = sum(rows().map(|((&f, &y), _)| (0.5 * (f - y)) * (f - y)));
        let delta = sum(rows().map(|((&f, &y), &v)| {
            let u = (f + a * v) - f;
            u * ((f - y) + 0.5 * u)
        }));
        let step = self.cost(a, delta, mass);
        require(
            step.change.is_finite() && step.tolerance.is_finite(),
            "nonfinite quadratic cost",
        )?;
        Ok((step.change < -step.tolerance).then_some(step))
    }
}

#[cfg(test)]
#[test]
fn quadratic() {
    let mut c = Config {
        learning_rate: 0.1,
        gamma: 0.5,
        reg_lambda: 0.,
        ..scope_tests::config()
    };
    let y = [-1., 1.];
    let test = |c: &Config, v: &[f64], leaves: &[f64]| {
        Proposal {
            c,
            y: &y,
            raw: &[0., 0.],
            direction: v,
            leaves,
        }
        .mse()
        .unwrap()
    };
    assert!(test(&c, &y, &y).is_none());
    c.gamma = 0.;
    assert!((test(&c, &y, &y).unwrap().change + 0.19).abs() < 1e-15);
    c.learning_rate = 1.;
    assert!(test(&c, &[1., 1.], &[1.]).is_none());
    assert_eq!(mean(&[f64::MAX, -f64::MAX]).unwrap(), 0.);
}

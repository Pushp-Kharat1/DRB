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
    // Exact signed sum in units of 2^-1074. Each bucket receives fewer
    // than 2^24 terms of less than 2^84. 68 limbs cover 2098+24 bits.
    require(
        !y.is_empty() && y.len() <= 16_000_000,
        "invalid mean length",
    )?;
    const R: i128 = 1 << 32;
    let mut limbs = [0i128; 68];
    for &v in y {
        require(v.is_finite(), "nonfinite target")?;
        let bits = v.to_bits();
        let e = ((bits >> 52) & 2047) as usize;
        let mantissa = (bits & ((1 << 52) - 1)) | (u64::from(e != 0) << 52);
        let shift = e.saturating_sub(1);
        let term = i128::from(mantissa) << (shift % 32);
        limbs[shift / 32] += if v < 0. { -term } else { term };
    }
    for i in 0..67 {
        limbs[i + 1] += limbs[i] >> 32;
        limbs[i] &= R - 1;
    }
    let negative = limbs[67] < 0;
    if negative {
        let mut carry = 0;
        for x in &mut limbs {
            let t = carry - *x;
            *x = t & (R - 1);
            carry = t >> 32;
        }
    }
    let n = y.len() as i128;
    let mut rem = 0;
    for x in limbs.iter_mut().rev() {
        let t = rem * R + *x;
        *x = t / n;
        rem = t % n;
    }
    // Long division retained the remainder. Round once, ties to even,
    // including subnormal results and carries into the next exponent.
    let bit = |i: usize| ((limbs[i / 32] >> (i % 32)) & 1) as u64;
    let top = (0..2176).rev().find(|&i| bit(i) != 0).unwrap_or(0usize);
    let shift = top.saturating_sub(52);
    let sig = (shift..=top).rev().fold(0u64, |a, i| (a << 1) | bit(i));
    let up = if shift == 0 {
        2 * rem > n || (2 * rem == n && sig & 1 != 0)
    } else {
        bit(shift - 1) != 0 && (sig & 1 != 0 || rem != 0 || (0..shift - 1).any(|i| bit(i) != 0))
    };
    Ok(f64::from_bits(
        (u64::from(negative) << 63) + ((shift as u64) << 52) + sig + u64::from(up),
    ))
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

#[test]
fn exact_mean_extremes() {
    let m = f64::MAX;
    let u = f64::from_bits(1);
    for (v, want) in [
        (vec![m, m], m),
        (vec![m, m, -m, -m, 1.], 0.2),
        (vec![m, u, -m, u], 0.),
        (vec![u, 2. * u], 2. * u),
        (vec![-m, -m], -m),
        (vec![m, 1., -m], 1. / 3.),
    ] {
        assert_eq!(mean(&v).unwrap(), want);
    }
}

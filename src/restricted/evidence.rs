//! Necessary consistency checks on the retained prefix. No training data,
//! discarded validation suffix or proof of origin is available here.
use super::*;

// 16 million binary64 additions have n*epsilon below 3.6e-9. Leave
// additional room for loss evaluation, compensated sums and reconstruction.
const SLACK: f64 = 1e-7;
const LOG_SLACK: f64 = 1e-12;

fn possible_prior(base: f64, cap: usize) -> bool {
    // For unequal counts the larger count exceeds the smaller by at least
    // one. ln(1+x) >= x/(1+x) gives a conservative gap of 1/cap.
    let b = base.abs();
    b <= ((cap - 1) as f64).ln() + LOG_SLACK && (b == 0. || b + LOG_SLACK >= 1. / cap as f64)
}

fn initial_counts(base: f64, rows: std::ops::RangeInclusive<usize>, low: f64, high: f64) -> bool {
    // M0 = n H(q) for q the minority frequency. Stable in the imbalanced
    // tail. Only the narrow interval implied by the first cost is searched.
    let q = guard::sigmoid(-base.abs());
    let entropy = (-base.abs()).exp().ln_1p() + q * base.abs();
    let first = (*rows.start()).max((low / entropy).floor() as usize);
    let last = (*rows.end()).min((high / entropy).ceil() as usize);
    (first..=last).any(|n| {
        let small = (q * n as f64).round();
        let large = n as f64 - small;
        small >= 1.
            && large >= 1.
            && ((large.ln() - small.ln()) - base.abs()).abs() <= LOG_SLACK
            && (low..=high).contains(&(n as f64 * entropy))
    })
}

impl State {
    pub(super) fn consistent_costs<const B: bool>(&self, cap: usize) -> bool {
        if B && !possible_prior(self.base, cap) {
            return false;
        }
        let mut lower = 0_f64;
        let mut upper = if B {
            cap as f64 * std::f64::consts::LN_2 * (1. + SLACK)
        } else {
            f64::MAX
        };
        for (i, s) in self.steps.iter().enumerate() {
            // Change is negative. The unpenalized data loss drop is
            // D = -change + P. Producer scale = max(1, M + D + P).
            let scale = s.tolerance / (64. * f64::EPSILON);
            let penalty = s.l2 + s.complexity;
            let drop = penalty - s.change;
            if !scale.is_finite() || !drop.is_finite() || drop > scale {
                return false;
            }
            let error = scale * SLACK;
            let mass = (scale - drop) - penalty;
            if scale > 1. {
                lower = lower.max(mass - error);
            }
            upper = upper.min(mass + error);
            if lower > upper || upper < drop - error {
                return false;
            }
            if B && i == 0
                && !initial_counts(self.base, self.config.min_samples_split..=cap, lower, upper)
            {
                return false;
            }
            // Intersect each next observation with the surviving interval.
            // For a floor-clamped tolerance there is only an upper bound.
            lower = (lower - drop - error).max(0.);
            upper = (upper - drop + error).max(0.);
        }
        true
    }
}

#[test]
fn integer_bounds() {
    let n = 16_000_000;
    assert!(possible_prior(0., n));
    for sign in [-1., 1.] {
        assert!(!possible_prior(sign * 1e-9, n));
        for (a, b) in [
            (8_000_000_f64, 7_999_999_f64),
            (15_999_999., 1.),
            (2., 1.),
            (1., 1.),
        ] {
            let base = sign * (a.ln() - b.ln());
            assert!(possible_prior(base, n));
            let mass = a * (b / a).ln_1p() + b * (a / b).ln_1p();
            assert!(initial_counts(
                base,
                2..=n,
                mass * (1. - SLACK),
                mass * (1. + SLACK)
            ));
        }
    }
}

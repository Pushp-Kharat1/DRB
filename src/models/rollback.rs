//! Chronology here means arrival order of labelled observations. Callers must
//! submit each observation once and withhold labels until they are available.
use ndarray::Array2;
use std::collections::VecDeque;

const GATE_ROWS: usize = 2_000;
const MIN_FIT_ROWS: usize = 1_000;

pub(crate) struct Window {
    pub x: Array2<f64>,
    pub y: Vec<f64>,
}

// A trigger is itself selected using labels. Wait for a fresh suffix before
// evaluating. If a batch crosses the boundary, use the newest GATE_ROWS;
// any excess observations are eligible for fitting, never for both roles.
pub(crate) fn split(
    x: &VecDeque<Vec<f64>>,
    y: &VecDeque<f64>,
    since_trigger: usize,
) -> Option<(Window, Window)> {
    if since_trigger < GATE_ROWS || x.len() < MIN_FIT_ROWS + GATE_ROWS || x.len() != y.len() {
        return None;
    }
    let cut = x.len() - GATE_ROWS;
    let window = |start: usize, end: usize| Window {
        x: Array2::from_shape_fn((end - start, x[0].len()), |(i, j)| x[start + i][j]),
        y: y.range(start..end).copied().collect(),
    };
    Some((window(0, cut), window(cut, x.len())))
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct Trace {
    pub fit: Vec<usize>,
    pub before: Vec<usize>,
    pub after: Vec<usize>,
    pub added: usize,
    pub candidate_predictions: Vec<f64>,
}

#[cfg(test)]
impl Window {
    pub fn ids(&self) -> Vec<usize> {
        self.x.column(0).iter().map(|&v| v as usize).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_for_fresh_labels_and_enough_fit_rows_after_eviction() {
        let mut x = VecDeque::new();
        let mut y = VecDeque::new();
        for i in 0..12_345 {
            if x.len() == 10_000 {
                x.pop_front();
                y.pop_front();
            }
            x.push_back(vec![i as f64]);
            y.push_back(-(i as f64));
            if matches!(i + 1, 1000 | 1001 | 1998 | 1999 | 2000 | 2999) {
                assert!(split(&x, &y, GATE_ROWS).is_none());
            }
            if matches!(i + 1, 3000 | 3999 | 4000 | 12_345) {
                assert!(split(&x, &y, GATE_ROWS - 1).is_none());
                let (fit, gate) = split(&x, &y, GATE_ROWS).unwrap();
                let cut = i + 1 - GATE_ROWS;
                assert_eq!(fit.ids(), (i + 1 - x.len()..cut).collect::<Vec<_>>());
                assert_eq!(gate.ids(), (cut..i + 1).collect::<Vec<_>>());
                for w in [fit, gate] {
                    assert!(w.x.column(0).iter().zip(&w.y).all(|(id, y)| *id == -*y));
                }
            }
        }
    }
}

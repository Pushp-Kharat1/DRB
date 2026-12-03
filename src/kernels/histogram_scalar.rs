//! Scalar histogram accumulation primitives.
//!
//! These are the portable fallback for architectures without AVX support.

#[inline(always)]
pub(crate) unsafe fn add_stat(dest: *mut [f64; 4], stat: &[f64; 4]) {
    let values = &mut *dest;
    values[0] += stat[0];
    values[1] += stat[1];
    values[2] += stat[2];
    values[3] += stat[3];
}

#[inline(always)]
pub(crate) unsafe fn add_sample(dest: *mut [f64; 4], grad: f64, hess: f64, label: f64) {
    let values = &mut *dest;
    values[0] += grad;
    values[1] += hess;
    values[2] += label;
    values[3] += 1.0;
}

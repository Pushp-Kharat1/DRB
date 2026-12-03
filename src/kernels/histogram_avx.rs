//! Runtime-dispatched histogram accumulation primitives.
//!
//! AVX handles the four contiguous `f64` statistics in a bin. Unsupported
//! targets use the equivalent scalar operations in `histogram_scalar`.

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx")]
unsafe fn add_stat_avx(dest: *mut [f64; 4], stat: &[f64; 4]) {
    use std::arch::x86_64::*;
    let incoming = _mm256_loadu_pd(stat.as_ptr());
    let current = _mm256_loadu_pd(dest as *const f64);
    _mm256_storeu_pd(dest as *mut f64, _mm256_add_pd(current, incoming));
}

#[inline(always)]
pub(crate) unsafe fn add_stat(dest: *mut [f64; 4], stat: &[f64; 4]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") {
        add_stat_avx(dest, stat);
        return;
    }
    crate::histogram_scalar::add_stat(dest, stat);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx")]
unsafe fn add_sample_avx_impl(dest: *mut [f64; 4], grad: f64, hess: f64, label: f64) {
    use std::arch::x86_64::*;
    let incoming = _mm256_set_pd(1.0, label, hess, grad);
    let current = _mm256_loadu_pd(dest as *const f64);
    _mm256_storeu_pd(dest as *mut f64, _mm256_add_pd(current, incoming));
}

#[inline(always)]
pub(crate) unsafe fn add_sample(dest: *mut [f64; 4], grad: f64, hess: f64, label: f64) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") {
        add_sample_avx_impl(dest, grad, hess, label);
        return;
    }
    crate::histogram_scalar::add_sample(dest, grad, hess, label);
}

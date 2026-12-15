//! Raw-slice BLAS-like kernels matching `ucminf_core_impl.hpp` without FMA contraction.

#[inline]
pub fn c_sqrt(x: f64) -> f64 {
    #[cfg(not(feature = "no_std_static"))]
    {
        x.sqrt()
    }
    #[cfg(feature = "no_std_static")]
    {
        extern "C" {
            fn sqrt(x: f64) -> f64;
        }
        unsafe { sqrt(x) }
    }
}

#[inline]
pub fn c_fabs(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

#[inline]
pub fn c_exp(x: f64) -> f64 {
    #[cfg(not(feature = "no_std_static"))]
    {
        x.exp()
    }
    #[cfg(feature = "no_std_static")]
    {
        extern "C" {
            fn exp(x: f64) -> f64;
        }
        unsafe { exp(x) }
    }
}

#[inline]
pub fn c_log1p(x: f64) -> f64 {
    #[cfg(not(feature = "no_std_static"))]
    {
        x.ln_1p()
    }
    #[cfg(feature = "no_std_static")]
    {
        extern "C" {
            fn log1p(x: f64) -> f64;
        }
        unsafe { log1p(x) }
    }
}

#[inline]
pub fn ddot(n: usize, x: &[f64], y: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for i in 0..n {
        s += x[i] * y[i];
    }
    s
}

#[inline]
pub fn dnrm2(n: usize, x: &[f64]) -> f64 {
    c_sqrt(ddot(n, x, x))
}

#[inline]
pub fn dscal(n: usize, alpha: f64, x: &mut [f64]) {
    for val in &mut x[..n] {
        *val *= alpha;
    }
}

#[inline]
pub fn daxpy(n: usize, alpha: f64, x: &[f64], y: &mut [f64]) {
    for i in 0..n {
        y[i] += alpha * x[i];
    }
}

/// First index of maximum absolute value (`>` tie-breaker matches `idamax` in C++).
#[inline]
pub fn idamax(n: usize, x: &[f64]) -> usize {
    let mut idx = 0usize;
    let mut maxv = c_fabs(x[0]);
    for (i, &xi) in x.iter().enumerate().take(n).skip(1) {
        let v = c_fabs(xi);
        if v > maxv {
            maxv = v;
            idx = i;
        }
    }
    idx
}

/// `y = alpha * A * x + beta * y` for packed lower-triangular symmetric `A`.
#[inline]
pub fn dspmv_lower(n: usize, alpha: f64, ap: &[f64], x: &[f64], beta: f64, y: &mut [f64]) {
    for val in &mut y[..n] {
        *val *= beta;
    }
    let mut k = 0usize;
    for j in 0..n {
        y[j] += alpha * ap[k] * x[j];
        for i in (j + 1)..n {
            let aij = ap[k + (i - j)];
            y[i] += alpha * aij * x[j];
            y[j] += alpha * aij * x[i];
        }
        k += n - j;
    }
}

/// `ap += alpha * (x*y^T + y*x^T)` for packed lower-triangular symmetric `ap`.
#[inline]
pub fn dspr2_lower(n: usize, alpha: f64, x: &[f64], y: &[f64], ap: &mut [f64]) {
    let mut k = 0usize;
    for j in 0..n {
        for i in j..n {
            ap[k + (i - j)] += alpha * (x[i] * y[j] + y[i] * x[j]);
        }
        k += n - j;
    }
}

/// In-place packed lower-triangular Cholesky (`0` on success, `k + 1` if not PD).
pub fn spchol(n: usize, a: &mut [f64]) -> i32 {
    let mut kk = 0usize;
    for k in 0..n {
        if a[kk] <= 0.0 {
            return (k + 1) as i32;
        }
        a[kk] = c_sqrt(a[kk]);
        if k + 1 < n {
            let nk = n - k - 1;
            let inv_akk = 1.0 / a[kk];
            for i in 0..nk {
                a[kk + 1 + i] *= inv_akk;
            }
            let kn = kk + nk + 1;
            let mut k2 = 0usize;
            for j in 0..nk {
                let xj = a[kk + 1 + j];
                for i in j..nk {
                    a[kn + k2 + (i - j)] -= xj * a[kk + 1 + i];
                }
                k2 += nk - j;
            }
            kk = kn;
        }
    }
    0
}

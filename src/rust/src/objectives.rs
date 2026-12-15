//! Compiled native benchmark objectives (`Rosenbrock-ND` & `EcoDemo SDM NLL`).
//!
//! Operates strictly on caller-owned buffers (`alloc` is never used inside `eval`),
//! matching the C++17 counterparts in `ucminfcpp.xr` to IEEE-754 precision.

use crate::blas::{c_exp, c_log1p};

/// Evaluate generalized D-dimensional Rosenbrock value and exact gradient.
pub fn rosenbrock_nd_fg(x: &[f64], g: &mut [f64]) -> f64 {
    let d = x.len();
    for val in &mut g[..d] {
        *val = 0.0;
    }
    let mut f = 0.0_f64;
    if d < 2 {
        return 0.0;
    }
    for i in 0..(d - 1) {
        let xi = x[i];
        let xnext = x[i + 1];
        let t1 = xnext - xi * xi;
        let t2 = 1.0 - xi;
        f += 100.0 * t1 * t1 + t2 * t2;
        g[i] += -400.0 * xi * t1 - 2.0 * t2;
        g[i + 1] += 200.0 * t1;
    }
    f
}

/// Evaluate ecological-demographic niche SDM negative log-likelihood + L2 penalty
/// and exact analytic gradient.
///
/// Parameter layout (`D = 1 + 2*P + P*(P-1)/2`, e.g. `P=6 => D=28`):
/// - `x[0]`: intercept `b0`
/// - `x[1..1+P]`: linear coefficients `b`
/// - `x[1+P..1+2P]`: quadratic coefficients `q`
/// - `x[1+2P..D]`: upper-triangular pairwise interaction coefficients `u` (`j < k`)
///
/// `env_col_major` has `n_sites * p` entries in R column-major order.
pub fn ecodemo_sdm_nll_fg(
    x: &[f64],
    g: &mut [f64],
    env_col_major: &[f64],
    n_sites: usize,
    p: usize,
    y_pres: &[f64],
    l2_reg: f64,
) -> f64 {
    let d = x.len();
    for val in &mut g[..d] {
        *val = l2_reg * 0.0;
    }

    let b0 = x[0];
    let lin_off = 1usize;
    let quad_off = 1usize + p;
    let inter_off = 1usize + 2 * p;

    let mut nll = 0.0_f64;
    for i in 0..n_sites {
        let mut eta = b0;
        for j in 0..p {
            let e_ij = env_col_major[j * n_sites + i];
            let e2 = e_ij * e_ij;
            eta += x[lin_off + j] * e_ij + x[quad_off + j] * e2;
        }
        let mut idx = inter_off;
        for j in 0..p {
            let e_ij = env_col_major[j * n_sites + i];
            for k in (j + 1)..p {
                let e_ik = env_col_major[k * n_sites + i];
                eta += x[idx] * e_ij * e_ik;
                idx += 1;
            }
        }

        // Numerically stable softplus(eta) = log(1 + exp(eta)) and sigmoid(eta)
        let (softplus, prob) = if eta >= 0.0 {
            let em = c_exp(-eta);
            (eta + c_log1p(em), 1.0 / (1.0 + em))
        } else {
            let ep = c_exp(eta);
            (c_log1p(ep), ep / (1.0 + ep))
        };

        let yi = y_pres[i];
        nll += softplus - yi * eta;
        let d_eta = prob - yi;

        g[0] += d_eta;
        for j in 0..p {
            let e_ij = env_col_major[j * n_sites + i];
            g[lin_off + j] += d_eta * e_ij;
            g[quad_off + j] += d_eta * e_ij * e_ij;
        }
        let mut idx_g = inter_off;
        for j in 0..p {
            let e_ij = env_col_major[j * n_sites + i];
            for k in (j + 1)..p {
                let e_ik = env_col_major[k * n_sites + i];
                g[idx_g] += d_eta * e_ij * e_ik;
                idx_g += 1;
            }
        }
    }

    let inv_n = 1.0 / (n_sites as f64);
    nll *= inv_n;
    for j in 0..d {
        nll += 0.5 * l2_reg * x[j] * x[j];
        g[j] = g[j] * inv_n + l2_reg * x[j];
    }
    nll
}

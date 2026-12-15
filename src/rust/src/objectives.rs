//! Compiled native benchmark objectives (`Rosenbrock-ND` & `EcoDemo SDM NLL`).
//!
//! Operates strictly on caller-owned buffers (`alloc` is never used inside `eval`),
//! matching the C++17 counterparts in `ucminfcpp.xr` to IEEE-754 precision.

use crate::blas::{c_exp, c_log1p};
use crate::math_no_std::softplus_sigmoid_branchless;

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

#[inline(never)]
fn ecodemo_p6_row_major(
    x: &[f64],
    g: &mut [f64],
    env_row_major: &[f64],
    n_sites: usize,
    y_pres: &[f64],
    l2_reg: f64,
) -> f64 {
    let x0 = x[0];
    let (x1, x2, x3, x4, x5, x6) = (x[1], x[2], x[3], x[4], x[5], x[6]);
    let (x7, x8, x9, x10, x11, x12) = (x[7], x[8], x[9], x[10], x[11], x[12]);
    let (x13, x14, x15, x16, x17) = (x[13], x[14], x[15], x[16], x[17]);
    let (x18, x19, x20, x21, x22) = (x[18], x[19], x[20], x[21], x[22]);
    let (x23, x24, x25, x26, x27) = (x[23], x[24], x[25], x[26], x[27]);

    let mut ga = [0.0_f64; 28];
    let mut nll = 0.0_f64;

    for (i, &yi) in y_pres.iter().enumerate().take(n_sites) {
        let base = i * 6;
        let row = &env_row_major[base..base + 6];
        let (e0, e1, e2, e3, e4, e5) = (row[0], row[1], row[2], row[3], row[4], row[5]);
        let (s0, s1, s2, s3, s4, s5) = (e0 * e0, e1 * e1, e2 * e2, e3 * e3, e4 * e4, e5 * e5);
        let (p01, p02, p03, p04, p05) = (e0 * e1, e0 * e2, e0 * e3, e0 * e4, e0 * e5);
        let (p12, p13, p14, p15) = (e1 * e2, e1 * e3, e1 * e4, e1 * e5);
        let (p23, p24, p25) = (e2 * e3, e2 * e4, e2 * e5);
        let (p34, p35, p45) = (e3 * e4, e3 * e5, e4 * e5);

        let eta = x0
            + (x1 * e0 + x2 * e1 + x3 * e2 + x4 * e3 + x5 * e4 + x6 * e5)
            + (x7 * s0 + x8 * s1 + x9 * s2 + x10 * s3 + x11 * s4 + x12 * s5)
            + (x13 * p01 + x14 * p02 + x15 * p03 + x16 * p04 + x17 * p05)
            + (x18 * p12 + x19 * p13 + x20 * p14 + x21 * p15)
            + (x22 * p23 + x23 * p24 + x24 * p25)
            + (x25 * p34 + x26 * p35 + x27 * p45);

        let (softplus, prob) = softplus_sigmoid_branchless(eta);
        nll += softplus - yi * eta;
        let d = prob - yi;

        ga[0] += d;
        ga[1] += d * e0;
        ga[2] += d * e1;
        ga[3] += d * e2;
        ga[4] += d * e3;
        ga[5] += d * e4;
        ga[6] += d * e5;
        ga[7] += d * s0;
        ga[8] += d * s1;
        ga[9] += d * s2;
        ga[10] += d * s3;
        ga[11] += d * s4;
        ga[12] += d * s5;
        ga[13] += d * p01;
        ga[14] += d * p02;
        ga[15] += d * p03;
        ga[16] += d * p04;
        ga[17] += d * p05;
        ga[18] += d * p12;
        ga[19] += d * p13;
        ga[20] += d * p14;
        ga[21] += d * p15;
        ga[22] += d * p23;
        ga[23] += d * p24;
        ga[24] += d * p25;
        ga[25] += d * p34;
        ga[26] += d * p35;
        ga[27] += d * p45;
    }

    let inv_n = 1.0 / (n_sites as f64);
    nll *= inv_n;
    for j in 0..28 {
        nll += 0.5 * l2_reg * x[j] * x[j];
        g[j] = ga[j] * inv_n + l2_reg * x[j];
    }
    nll
}

/// Contiguous row-major `[n_sites, p]` EcoDemo SDM NLL + L2 objective & gradient.
pub fn ecodemo_sdm_nll_fg_row_major(
    x: &[f64],
    g: &mut [f64],
    env_row_major: &[f64],
    n_sites: usize,
    p: usize,
    y_pres: &[f64],
    l2_reg: f64,
) -> f64 {
    if p == 6 && x.len() == 28 && g.len() >= 28 && env_row_major.len() >= n_sites * 6 {
        return ecodemo_p6_row_major(x, g, env_row_major, n_sites, y_pres, l2_reg);
    }

    let d = x.len();
    for val in &mut g[..d] {
        *val = 0.0;
    }
    let b0 = x[0];
    let lin_off = 1usize;
    let quad_off = 1usize + p;
    let inter_off = 1usize + 2 * p;
    let mut nll = 0.0_f64;

    for i in 0..n_sites {
        let row = &env_row_major[i * p..(i + 1) * p];
        let mut eta = b0;
        for j in 0..p {
            let e_ij = row[j];
            eta += x[lin_off + j] * e_ij + x[quad_off + j] * (e_ij * e_ij);
        }
        let mut idx = inter_off;
        for j in 0..p {
            let e_ij = row[j];
            for &e_ik in row.iter().take(p).skip(j + 1) {
                eta += x[idx] * e_ij * e_ik;
                idx += 1;
            }
        }
        let (softplus, prob) = softplus_sigmoid_branchless(eta);
        let yi = y_pres[i];
        nll += softplus - yi * eta;
        let d_eta = prob - yi;
        g[0] += d_eta;
        for j in 0..p {
            let e_ij = row[j];
            g[lin_off + j] += d_eta * e_ij;
            g[quad_off + j] += d_eta * (e_ij * e_ij);
        }
        let mut idx_g = inter_off;
        for j in 0..p {
            let e_ij = row[j];
            for &e_ik in row.iter().take(p).skip(j + 1) {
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

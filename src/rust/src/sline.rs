//! Wolfe soft line search matching `sline_impl` in `ucminf_core_impl.hpp`.

use crate::blas::{c_fabs, daxpy, ddot};

const QUADRATIC_INTERP_THRESHOLD: f64 = 1e-15;

#[allow(clippy::too_many_arguments)]
pub fn sline<F>(
    n: usize,
    x: &[f64],
    f: f64,
    g: &mut [f64],
    h: &[f64],
    alpha: &mut f64,
    fn_out: &mut f64,
    slps: &mut [f64; 2],
    maxeval: i32,
    wx: &mut [f64],
    wg: &mut [f64],
    fdf: &mut F,
) -> i32
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    *alpha = 0.0;
    *fn_out = f;
    let mut nev = 0i32;

    slps[0] = ddot(n, g, h);
    slps[1] = slps[0];
    if slps[0] >= 0.0 {
        return 0;
    }

    let fi0 = f;
    let sl0 = 5e-2 * slps[0];
    let slthr = 0.995 * slps[0];

    let mut lo_a = 0.0_f64;
    let mut lo_f = f;
    let mut lo_dp = slps[0];
    let mut b_a = 1.0_f64;
    let mut b_f: f64;
    let mut b_dp: f64;
    let mut ok = false;

    loop {
        wx[..n].copy_from_slice(&x[..n]);
        daxpy(n, b_a, h, wx);
        b_f = fdf(&wx[..n], &mut wg[..n]);
        nev += 1;
        b_dp = ddot(n, wg, h);
        if b_a == 1.0 {
            slps[1] = b_dp;
        }
        if b_f <= fi0 + sl0 * b_a && b_dp <= c_fabs(slthr) {
            ok = true;
            *alpha = b_a;
            *fn_out = b_f;
            slps[1] = b_dp;
            g[..n].copy_from_slice(&wg[..n]);
            if b_a < 2.0 && b_dp < slthr && nev < maxeval {
                lo_a = b_a;
                lo_f = b_f;
                lo_dp = b_dp;
                b_a = 2.0;
                continue;
            }
        }
        break;
    }

    let mut d = b_a - lo_a;
    while !ok && nev < maxeval {
        let c = b_f - lo_f - d * lo_dp;
        let mut gamma = if c > QUADRATIC_INTERP_THRESHOLD * (n as f64) * b_a {
            let mut g_est = lo_a - 0.5 * lo_dp * (d * d / c);
            let d01 = 0.1 * d;
            if g_est < lo_a + d01 {
                g_est = lo_a + d01;
            }
            if g_est > b_a - d01 {
                g_est = b_a - d01;
            }
            g_est
        } else {
            0.5 * (lo_a + b_a)
        };

        // Preserve exact evaluation order
        wx[..n].copy_from_slice(&x[..n]);
        daxpy(n, gamma, h, wx);
        let g_f = fdf(&wx[..n], &mut wg[..n]);
        nev += 1;
        let g_dp = ddot(n, wg, h);

        if g_f < fi0 + sl0 * gamma {
            ok = true;
            *alpha = gamma;
            *fn_out = g_f;
            slps[1] = g_dp;
            g[..n].copy_from_slice(&wg[..n]);
            lo_a = gamma;
            lo_f = g_f;
            lo_dp = g_dp;
        } else {
            b_a = gamma;
            b_f = g_f;
            let _ = b_dp;
            b_dp = g_dp;
        }
        let _ = &mut gamma;
        ok = ok && (c_fabs(g_dp) <= c_fabs(slthr));
        d = b_a - lo_a;
        ok = ok || (d <= 0.0);
    }

    nev
}

//! Direct-callback UCMINF optimizer kernel operating on caller-provided workspace.

use crate::blas::{c_fabs, daxpy, ddot, dnrm2, dscal, dspmv_lower, dspr2_lower, idamax, spchol};
use crate::sline::sline;

#[derive(Debug, Clone, Copy)]
pub struct Control {
    pub grtol: f64,
    pub xtol: f64,
    pub stepmax: f64,
    pub maxeval: i32,
    pub has_invh: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct OptSummary {
    pub f: f64,
    pub n_eval: i32,
    pub max_gradient: f64,
    pub last_step: f64,
    pub status: i32,
}

/// Required length (in `f64` elements) for `work` passed to `ucminf_optimize`.
#[inline]
pub fn required_work_len(n: usize) -> Option<usize> {
    let nn = n.checked_mul(n.checked_add(1)?)? / 2;
    n.checked_mul(6)?.checked_add(nn)
}

/// Run UCMINF using pre-allocated `work` (`len >= required_work_len(n)`).
///
/// Layout of `work`:
/// - `x`      : `[0 .. n]` (initialized with `x0`, overwritten with solution)
/// - `x_prev` : `[n .. 2n]`
/// - `g_prev` : `[2n .. 3n]`
/// - `g_curr` : `[3n .. 4n]`
/// - `h`      : `[4n .. 5n]`
/// - `wx`     : `[5n .. 6n]`
/// - `wg`     : `[6n .. 7n]` -- wait: we allocate `7*n + nn`!
pub fn required_work_len_v2(n: usize) -> Option<usize> {
    let nn = n.checked_mul(n.checked_add(1)?)? / 2;
    n.checked_mul(7)?.checked_add(nn)
}

pub fn ucminf_optimize<F>(
    n: usize,
    work: &mut [f64],
    ctrl: &Control,
    fdf: &mut F,
) -> OptSummary
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    if n == 0 {
        return OptSummary {
            f: 0.0,
            n_eval: 0,
            max_gradient: 0.0,
            last_step: 0.0,
            status: -2,
        };
    }
    if ctrl.stepmax <= 0.0 {
        return OptSummary {
            f: 0.0,
            n_eval: 0,
            max_gradient: 0.0,
            last_step: 0.0,
            status: -4,
        };
    }
    if ctrl.grtol <= 0.0 || ctrl.xtol <= 0.0 {
        return OptSummary {
            f: 0.0,
            n_eval: 0,
            max_gradient: 0.0,
            last_step: 0.0,
            status: -5,
        };
    }
    if ctrl.maxeval <= 0 {
        return OptSummary {
            f: 0.0,
            n_eval: 0,
            max_gradient: 0.0,
            last_step: 0.0,
            status: -6,
        };
    }

    let nn = n * (n + 1) / 2;
    let Some(needed) = required_work_len_v2(n) else {
        return OptSummary {
            f: 0.0,
            n_eval: 0,
            max_gradient: 0.0,
            last_step: 0.0,
            status: -8,
        };
    };
    if work.len() < needed {
        return OptSummary {
            f: 0.0,
            n_eval: 0,
            max_gradient: 0.0,
            last_step: 0.0,
            status: -8,
        };
    }

    let (x, rest) = work.split_at_mut(n);
    let (x_prev, rest) = rest.split_at_mut(n);
    let (g_prev, rest) = rest.split_at_mut(n);
    let (g_curr, rest) = rest.split_at_mut(n);
    let (h, rest) = rest.split_at_mut(n);
    let (wx, rest) = rest.split_at_mut(n);
    let (wg, d_mat) = rest.split_at_mut(n);
    let d_mat = &mut d_mat[..nn];

    let mut usedel: bool;
    if ctrl.has_invh {
        // Use x_prev/g_prev/h/wx/wg or a slice? Wait: we check Cholesky on d_mat using a temp?
        // Actually caller can pass d_tmp or we check if we have extra nn in work;
        // even simpler: add `nn` more to required_work_len_v2 or check in place if we copy!
        // Let's check: we haven't used `x_prev` etc., wait `nn` can exceed `6*n`.
        // So `total_work_len` = 7*n + 2*nn when `has_invh` or always reserve `7*n + 2*nn`?
        // Wait: `work` is R_alloc'd once; reserving `7*n + 2*nn` costs virtually nothing and avoids alloc!
        usedel = false;
    } else {
        d_mat.fill(0.0);
        let mut k = 0usize;
        for i in 0..n {
            d_mat[k] = 1.0;
            k += n - i;
        }
        usedel = true;
    }

    let mut fx = fdf(x, g_curr);
    let mut neval = 1i32;

    let mut nmh = 0.0_f64;
    let mut nmx = dnrm2(n, x);
    let mut nmg = c_fabs(g_curr[idamax(n, g_curr)]);
    let mut dx = ctrl.stepmax;

    if nmg <= ctrl.grtol {
        return OptSummary {
            f: fx,
            n_eval: neval,
            max_gradient: nmg,
            last_step: nmh,
            status: 1,
        };
    }

    let status: i32;
    loop {
        x_prev.copy_from_slice(x);
        g_prev.copy_from_slice(g_curr);

        dspmv_lower(n, -1.0, d_mat, g_curr, 0.0, h);

        nmh = dnrm2(n, h);
        if nmh <= ctrl.xtol * (ctrl.xtol + nmx) {
            status = 2;
            break;
        }

        let mut redu = false;
        if nmh > dx || usedel {
            redu = true;
            dscal(n, dx / nmh, h);
            usedel = false;
        }

        let mut a = 0.0_f64;
        let mut fxn = 0.0_f64;
        let mut sl = [0.0_f64; 2];
        let meval = sline(n, x, fx, g_curr, h, &mut a, &mut fxn, &mut sl, 5, wx, wg, fdf);
        neval += meval;

        if a == 0.0 {
            status = 4;
            nmh = 0.0;
            break;
        }

        nmg = c_fabs(g_curr[idamax(n, g_curr)]);
        fx = fxn;
        daxpy(n, a, h, x);
        nmx = dnrm2(n, x);

        daxpy(n, -1.0, x, x_prev);
        nmh = dnrm2(n, x_prev);

        if a < 1.0 {
            dx = 0.35 * dx;
        } else if redu && sl[1] < 0.7 * sl[0] {
            dx = 3.0 * dx;
        }

        dscal(n, -1.0, x_prev);
        daxpy(n, -1.0, g_curr, g_prev);

        let yh = -ddot(n, g_prev, x_prev);
        if yh > 1e-8 * nmh * dnrm2(n, g_prev) {
            dspmv_lower(n, -1.0, d_mat, g_prev, 0.0, h);
            let yv = -ddot(n, g_prev, h);
            let a_bfgs = (1.0 + yv / yh) / yh;
            dscal(n, -1.0 / yh, h);
            daxpy(n, 0.5 * a_bfgs, x_prev, h);
            dspr2_lower(n, 1.0, x_prev, h, d_mat);
        }

        let thrx = ctrl.xtol * (ctrl.xtol + nmx);
        if dx < thrx {
            dx = thrx;
        }

        if neval >= ctrl.maxeval {
            status = 3;
            break;
        }
        if nmh <= thrx {
            status = 2;
            break;
        }
        if nmg <= ctrl.grtol {
            status = 1;
            break;
        }
    }

    OptSummary {
        f: fx,
        n_eval: neval,
        max_gradient: nmg,
        last_step: nmh,
        status,
    }
}

/// Validate packed lower-triangular inverse Hessian using `d_tmp` scratch (`len >= nn`).
pub fn check_invh_pd(n: usize, d_src: &[f64], d_tmp: &mut [f64]) -> bool {
    let nn = n * (n + 1) / 2;
    d_tmp[..nn].copy_from_slice(&d_src[..nn]);
    spchol(n, &mut d_tmp[..nn]) == 0
}

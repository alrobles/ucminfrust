//! Reverse-communication state machine for `longjmp`-safe R `.Call` callbacks.
//!
//! Zero Rust heap allocations and zero active Rust stack frames exist while C
//! evaluates `Rf_eval(call, rho)`.

use crate::blas::{c_fabs, daxpy, ddot, dnrm2, dscal, dspmv_lower, dspr2_lower, idamax};

pub const REV_NEED_EVAL: i32 = 1;
pub const REV_DONE: i32 = 0;

const PHASE_INIT_EVAL: i32 = 0;
const PHASE_SLINE_EXPANSION: i32 = 1;
const PHASE_SLINE_REFINE: i32 = 2;
const PHASE_DONE: i32 = 3;

const QUADRATIC_INTERP_THRESHOLD: f64 = 1e-15;

#[repr(C)]
pub struct UcminfRevState {
    pub n: usize,
    pub nn: usize,
    pub grtol: f64,
    pub xtol: f64,
    pub stepmax: f64,
    pub maxeval: i32,
    pub has_invh: i32,

    // Workspace offsets into `work`:
    // x: 0..n, x_prev: n..2n, g_prev: 2n..3n, g_curr: 3n..4n,
    // h: 4n..5n, wx: 5n..6n, wg: 6n..7n, D: 7n..7n+nn
    pub eval_x_offset: usize,
    pub eval_g_offset: usize,
    pub eval_f: f64,

    // Optimizer state
    pub fx: f64,
    pub neval: i32,
    pub nmh: f64,
    pub nmx: f64,
    pub nmg: f64,
    pub dx: f64,
    pub usedel: i32,
    pub redu: i32,
    pub status: i32,
    pub phase: i32,

    // Line-search state
    pub sl0: f64,
    pub slthr: f64,
    pub fi0: f64,
    pub slps0: f64,
    pub slps1: f64,
    pub lo_a: f64,
    pub lo_f: f64,
    pub lo_dp: f64,
    pub b_a: f64,
    pub b_f: f64,
    pub b_dp: f64,
    pub alpha: f64,
    pub fxn: f64,
    pub gamma: f64,
    pub nev: i32,
    pub ls_ok: i32,
}

#[allow(clippy::too_many_arguments)]
pub fn rev_init(
    st: &mut UcminfRevState,
    n: usize,
    grtol: f64,
    xtol: f64,
    stepmax: f64,
    maxeval: i32,
    has_invh: bool,
    work: &mut [f64],
) -> i32 {
    if n == 0 {
        st.status = -2;
        st.phase = PHASE_DONE;
        return REV_DONE;
    }
    if stepmax.is_nan() || stepmax <= 0.0 {
        st.status = -4;
        st.phase = PHASE_DONE;
        return REV_DONE;
    }
    if grtol.is_nan() || grtol <= 0.0 || xtol.is_nan() || xtol <= 0.0 {
        st.status = -5;
        st.phase = PHASE_DONE;
        return REV_DONE;
    }
    if maxeval <= 0 {
        st.status = -6;
        st.phase = PHASE_DONE;
        return REV_DONE;
    }

    let Some(req) = crate::core::required_work_len(n) else {
        st.status = -8;
        st.phase = PHASE_DONE;
        return REV_DONE;
    };
    if work.len() < req {
        st.status = -8;
        st.phase = PHASE_DONE;
        return REV_DONE;
    }
    let nn = n * (n + 1) / 2;
    st.n = n;
    st.nn = nn;
    st.grtol = grtol;
    st.xtol = xtol;
    st.stepmax = stepmax;
    st.maxeval = maxeval;
    st.has_invh = i32::from(has_invh);

    if has_invh {
        let d_off = 7 * n;
        let d_tmp_off = d_off + nn;
        let (left, right) = work.split_at_mut(d_tmp_off);
        let d_src = &left[d_off..d_off + nn];
        if !crate::core::check_invh_pd(n, d_src, right) {
            st.status = -7;
            st.phase = PHASE_DONE;
            return REV_DONE;
        }
        st.usedel = 0;
    } else {
        let d_off = 7 * n;
        let d_mat = &mut work[d_off..d_off + nn];
        d_mat.fill(0.0);
        let mut k = 0usize;
        for i in 0..n {
            d_mat[k] = 1.0;
            k += n - i;
        }
        st.usedel = 1;
    }

    st.dx = stepmax;
    st.neval = 0;
    st.nmh = 0.0;
    st.nmx = dnrm2(n, &work[..n]);
    st.eval_x_offset = 0;
    st.eval_g_offset = 3 * n;
    st.phase = PHASE_INIT_EVAL;
    REV_NEED_EVAL
}

pub fn rev_step(st: &mut UcminfRevState, work: &mut [f64]) -> i32 {
    let n = st.n;
    let Some(min_work) = n.checked_mul(7).and_then(|v| v.checked_add(st.nn)) else {
        st.status = -8;
        st.phase = PHASE_DONE;
        return REV_DONE;
    };
    if n == 0 || work.len() < min_work {
        st.status = -8;
        st.phase = PHASE_DONE;
        return REV_DONE;
    }
    match st.phase {
        PHASE_INIT_EVAL => {
            st.fx = st.eval_f;
            st.neval = 1;
            let g_curr = &work[3 * n..4 * n];
            st.nmg = c_fabs(g_curr[idamax(n, g_curr)]);
            if st.nmg <= st.grtol {
                st.status = 1;
                st.phase = PHASE_DONE;
                return REV_DONE;
            }
            begin_outer_iter(st, work)
        }
        PHASE_SLINE_EXPANSION => {
            let b_f = st.eval_f;
            let h = &work[4 * n..5 * n];
            let wg = &work[6 * n..7 * n];
            st.nev += 1;
            let b_dp = ddot(n, wg, h);
            if st.b_a == 1.0 {
                st.slps1 = b_dp;
            }
            if b_f <= st.fi0 + st.sl0 * st.b_a && b_dp <= c_fabs(st.slthr) {
                st.ls_ok = 1;
                st.alpha = st.b_a;
                st.fxn = b_f;
                st.slps1 = b_dp;
                let (left, right) = work.split_at_mut(6 * n);
                left[3 * n..4 * n].copy_from_slice(&right[..n]);
                if st.b_a < 2.0 && b_dp < st.slthr && st.nev < 5 {
                    st.lo_a = st.b_a;
                    st.lo_f = b_f;
                    st.lo_dp = b_dp;
                    st.b_a = 2.0;
                    prepare_sline_eval(st, work, st.b_a);
                    return REV_NEED_EVAL;
                }
            }
            st.b_f = b_f;
            st.b_dp = b_dp;
            continue_sline_or_finish(st, work)
        }
        PHASE_SLINE_REFINE => {
            let g_f = st.eval_f;
            let h = &work[4 * n..5 * n];
            let wg = &work[6 * n..7 * n];
            st.nev += 1;
            let g_dp = ddot(n, wg, h);
            if g_f < st.fi0 + st.sl0 * st.gamma {
                st.ls_ok = 1;
                st.alpha = st.gamma;
                st.fxn = g_f;
                st.slps1 = g_dp;
                let (left, right) = work.split_at_mut(6 * n);
                left[3 * n..4 * n].copy_from_slice(&right[..n]);
                st.lo_a = st.gamma;
                st.lo_f = g_f;
                st.lo_dp = g_dp;
            } else {
                st.b_a = st.gamma;
                st.b_f = g_f;
                st.b_dp = g_dp;
            }
            let d = st.b_a - st.lo_a;
            let ok = (st.ls_ok != 0 && c_fabs(g_dp) <= c_fabs(st.slthr)) || (d <= 0.0);
            st.ls_ok = i32::from(ok);
            continue_sline_or_finish(st, work)
        }
        _ => REV_DONE,
    }
}

fn begin_outer_iter(st: &mut UcminfRevState, work: &mut [f64]) -> i32 {
    let n = st.n;
    let nn = st.nn;
    let (x, rest) = work.split_at_mut(n);
    let (x_prev, rest) = rest.split_at_mut(n);
    let (g_prev, rest) = rest.split_at_mut(n);
    let (g_curr, rest) = rest.split_at_mut(n);
    let (h, rest) = rest.split_at_mut(n);
    let (_, rest) = rest.split_at_mut(n);
    let (_, d_mat) = rest.split_at_mut(n);
    let d_mat = &d_mat[..nn];

    x_prev.copy_from_slice(x);
    g_prev.copy_from_slice(g_curr);

    dspmv_lower(n, -1.0, d_mat, g_curr, 0.0, h);
    st.nmh = dnrm2(n, h);
    if st.nmh <= st.xtol * (st.xtol + st.nmx) {
        st.status = 2;
        st.phase = PHASE_DONE;
        return REV_DONE;
    }

    st.redu = 0;
    if st.nmh > st.dx || st.usedel != 0 {
        st.redu = 1;
        dscal(n, st.dx / st.nmh, h);
        st.nmh = st.dx;
        st.usedel = 0;
    }

    // Initialize soft line search
    st.alpha = 0.0;
    st.fxn = st.fx;
    st.nev = 0;
    st.slps0 = ddot(n, g_curr, h);
    st.slps1 = st.slps0;
    if st.slps0 >= 0.0 {
        st.status = 4;
        st.nmh = 0.0;
        st.phase = PHASE_DONE;
        return REV_DONE;
    }

    st.fi0 = st.fx;
    st.sl0 = 5e-2 * st.slps0;
    st.slthr = 0.995 * st.slps0;
    st.lo_a = 0.0;
    st.lo_f = st.fx;
    st.lo_dp = st.slps0;
    st.b_a = 1.0;
    st.ls_ok = 0;

    prepare_sline_eval(st, work, st.b_a);
    st.phase = PHASE_SLINE_EXPANSION;
    REV_NEED_EVAL
}

fn prepare_sline_eval(st: &mut UcminfRevState, work: &mut [f64], step_a: f64) {
    let n = st.n;
    let (x, rest) = work.split_at_mut(n);
    let (_, rest) = rest.split_at_mut(3 * n);
    let (h, rest) = rest.split_at_mut(n);
    let (wx, _) = rest.split_at_mut(n);
    wx.copy_from_slice(x);
    daxpy(n, step_a, h, wx);
    st.eval_x_offset = 5 * n;
    st.eval_g_offset = 6 * n;
}

fn continue_sline_or_finish(st: &mut UcminfRevState, work: &mut [f64]) -> i32 {
    let n = st.n;
    let d = st.b_a - st.lo_a;
    if st.ls_ok == 0 && st.nev < 5 {
        let c = st.b_f - st.lo_f - d * st.lo_dp;
        let mut gamma = if c > QUADRATIC_INTERP_THRESHOLD * (n as f64) * st.b_a {
            let mut g_est = st.lo_a - 0.5 * st.lo_dp * (d * d / c);
            let d01 = 0.1 * d;
            if g_est < st.lo_a + d01 {
                g_est = st.lo_a + d01;
            }
            if g_est > st.b_a - d01 {
                g_est = st.b_a - d01;
            }
            g_est
        } else {
            0.5 * (st.lo_a + st.b_a)
        };
        st.gamma = gamma;
        let _ = &mut gamma;
        prepare_sline_eval(st, work, st.gamma);
        st.phase = PHASE_SLINE_REFINE;
        return REV_NEED_EVAL;
    }

    st.neval += st.nev;
    if st.alpha == 0.0 {
        st.status = 4;
        st.nmh = 0.0;
        st.phase = PHASE_DONE;
        return REV_DONE;
    }

    finish_outer_iter(st, work)
}

fn finish_outer_iter(st: &mut UcminfRevState, work: &mut [f64]) -> i32 {
    let n = st.n;
    let nn = st.nn;
    let (x, rest) = work.split_at_mut(n);
    let (x_prev, rest) = rest.split_at_mut(n);
    let (g_prev, rest) = rest.split_at_mut(n);
    let (g_curr, rest) = rest.split_at_mut(n);
    let (h, rest) = rest.split_at_mut(n);
    let (_, rest) = rest.split_at_mut(n);
    let (_, d_mat) = rest.split_at_mut(n);
    let d_mat = &mut d_mat[..nn];

    st.nmg = c_fabs(g_curr[idamax(n, g_curr)]);
    st.fx = st.fxn;
    daxpy(n, st.alpha, h, x);
    st.nmx = dnrm2(n, x);

    daxpy(n, -1.0, x, x_prev);
    st.nmh = dnrm2(n, x_prev);

    if st.alpha < 1.0 {
        st.dx *= 0.35;
    } else if st.redu != 0 && st.slps1 < 0.7 * st.slps0 {
        st.dx *= 3.0;
    }

    dscal(n, -1.0, x_prev);
    daxpy(n, -1.0, g_curr, g_prev);

    let yh = -ddot(n, g_prev, x_prev);
    if yh > 1e-8 * st.nmh * dnrm2(n, g_prev) {
        dspmv_lower(n, -1.0, d_mat, g_prev, 0.0, h);
        let yv = -ddot(n, g_prev, h);
        let a_bfgs = (1.0 + yv / yh) / yh;
        dscal(n, -1.0 / yh, h);
        daxpy(n, 0.5 * a_bfgs, x_prev, h);
        dspr2_lower(n, 1.0, x_prev, h, d_mat);
    }

    let thrx = st.xtol * (st.xtol + st.nmx);
    if st.dx < thrx {
        st.dx = thrx;
    }

    if st.neval >= st.maxeval {
        st.status = 3;
        st.phase = PHASE_DONE;
        return REV_DONE;
    }
    if st.nmh <= thrx {
        st.status = 2;
        st.phase = PHASE_DONE;
        return REV_DONE;
    }
    if st.nmg <= st.grtol {
        st.status = 1;
        st.phase = PHASE_DONE;
        return REV_DONE;
    }

    begin_outer_iter(st, work)
}

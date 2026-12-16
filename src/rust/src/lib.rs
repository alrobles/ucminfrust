//! Pure `#![no_std]` zero-dependency UCMINF optimizer staticlib & C FFI exports.

#![cfg_attr(feature = "no_std_static", no_std)]

pub mod blas;
pub mod core;
pub mod math_no_std;
pub mod objectives;
pub mod rev_comm;
pub mod sline;

use ::core::ffi::c_void;
use ::core::slice;

use crate::core::{ucminf_optimize, Control};
use crate::objectives::{ecodemo_sdm_nll_fg, ecodemo_sdm_nll_fg_row_major, rosenbrock_nd_fg};
use crate::rev_comm::{rev_init, rev_step, UcminfRevState};

pub type XptrObjectiveFn =
    unsafe extern "C" fn(n: i32, x: *const f64, f: *mut f64, g: *mut f64, ctx: *mut c_void);

#[cfg(feature = "no_std_static")]
#[panic_handler]
fn panic(_info: &::core::panic::PanicInfo<'_>) -> ! {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    unsafe {
        ::core::arch::asm!("ud2", options(noreturn, nostack));
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        ::core::arch::asm!("brk #0x1", options(noreturn, nostack));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64")))]
    loop {
        ::core::hint::spin_loop();
    }
}

const MAX_F64_SLICE_LEN: usize = (isize::MAX as usize) / ::core::mem::size_of::<f64>();

#[inline]
unsafe fn zero_direct_outputs(
    out_f: *mut f64,
    out_neval: *mut i32,
    out_maxgrad: *mut f64,
    out_laststep: *mut f64,
    out_status: *mut i32,
    status: i32,
) {
    if !out_f.is_null() {
        unsafe {
            *out_f = 0.0;
        }
    }
    if !out_neval.is_null() {
        unsafe {
            *out_neval = 0;
        }
    }
    if !out_maxgrad.is_null() {
        unsafe {
            *out_maxgrad = 0.0;
        }
    }
    if !out_laststep.is_null() {
        unsafe {
            *out_laststep = 0.0;
        }
    }
    if !out_status.is_null() {
        unsafe {
            *out_status = status;
        }
    }
}

#[inline]
fn ecodemo_expected_n(p: usize) -> Option<usize> {
    if p == 0 {
        return None;
    }
    let p2 = p.checked_mul(2)?;
    let pairs = p.checked_mul(p - 1)? / 2;
    1usize.checked_add(p2)?.checked_add(pairs)
}

/// # Safety
/// Pure arithmetic helper exported over the C ABI; safe for any `n`.
#[no_mangle]
pub unsafe extern "C" fn ucminfrust_work_len(n: usize) -> usize {
    core::required_work_len(n).unwrap_or(0)
}

/// # Safety
/// `st` must point to valid writable `UcminfRevState` and `work` to `work_len` `f64` elements.
#[no_mangle]
pub unsafe extern "C" fn ucminfrust_rev_init_c(
    st: *mut UcminfRevState,
    n: usize,
    grtol: f64,
    xtol: f64,
    stepmax: f64,
    maxeval: i32,
    has_invh: i32,
    work: *mut f64,
    work_len: usize,
) -> i32 {
    if st.is_null() {
        return 0;
    }
    if work.is_null() || work_len > MAX_F64_SLICE_LEN {
        unsafe {
            (*st).status = -8;
        }
        return 0;
    }
    let slice_w = unsafe { slice::from_raw_parts_mut(work, work_len) };
    let state = unsafe { &mut *st };
    rev_init(
        state,
        n,
        grtol,
        xtol,
        stepmax,
        maxeval,
        has_invh != 0,
        slice_w,
    )
}

/// # Safety
/// `st` must point to valid initialized `UcminfRevState` and `work` to `work_len` `f64` elements.
#[no_mangle]
pub unsafe extern "C" fn ucminfrust_rev_step_c(
    st: *mut UcminfRevState,
    work: *mut f64,
    work_len: usize,
) -> i32 {
    if st.is_null() {
        return 0;
    }
    if work.is_null() || work_len > MAX_F64_SLICE_LEN {
        unsafe {
            (*st).status = -8;
        }
        return 0;
    }
    let slice_w = unsafe { slice::from_raw_parts_mut(work, work_len) };
    let state = unsafe { &mut *st };
    rev_step(state, slice_w)
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_direct_with_obj<F: FnMut(&[f64], &mut [f64]) -> f64>(
    n: usize,
    work: *mut f64,
    work_len: usize,
    grtol: f64,
    xtol: f64,
    stepmax: f64,
    maxeval: i32,
    has_invh: i32,
    mut obj: F,
    out_f: *mut f64,
    out_neval: *mut i32,
    out_maxgrad: *mut f64,
    out_laststep: *mut f64,
    out_status: *mut i32,
) {
    unsafe {
        zero_direct_outputs(out_f, out_neval, out_maxgrad, out_laststep, out_status, 0);
    }
    if work.is_null() || work_len > MAX_F64_SLICE_LEN {
        if !out_status.is_null() {
            unsafe {
                *out_status = -8;
            }
        }
        return;
    }
    let slice_w = unsafe { slice::from_raw_parts_mut(work, work_len) };
    let ctrl = Control {
        grtol,
        xtol,
        stepmax,
        maxeval,
        has_invh: has_invh != 0,
    };
    let summary = ucminf_optimize(n, slice_w, &ctrl, &mut obj);
    if !out_f.is_null() {
        unsafe {
            *out_f = summary.f;
        }
    }
    if !out_neval.is_null() {
        unsafe {
            *out_neval = summary.n_eval;
        }
    }
    if !out_maxgrad.is_null() {
        unsafe {
            *out_maxgrad = summary.max_gradient;
        }
    }
    if !out_laststep.is_null() {
        unsafe {
            *out_laststep = summary.last_step;
        }
    }
    if !out_status.is_null() {
        unsafe {
            *out_status = summary.status;
        }
    }
}

/// # Safety
/// `work` must have `work_len` elements and `out_*` pointers must be non-null writable scalars.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn ucminfrust_xptr_run_c(
    n: usize,
    work: *mut f64,
    work_len: usize,
    grtol: f64,
    xtol: f64,
    stepmax: f64,
    maxeval: i32,
    has_invh: i32,
    cb: XptrObjectiveFn,
    ctx: *mut c_void,
    out_f: *mut f64,
    out_neval: *mut i32,
    out_maxgrad: *mut f64,
    out_laststep: *mut f64,
    out_status: *mut i32,
) {
    unsafe {
        run_direct_with_obj(
            n,
            work,
            work_len,
            grtol,
            xtol,
            stepmax,
            maxeval,
            has_invh,
            |xv, gv| {
                let mut fval = 0.0_f64;
                cb(
                    n as i32,
                    xv.as_ptr(),
                    &mut fval as *mut f64,
                    gv.as_mut_ptr(),
                    ctx,
                );
                fval
            },
            out_f,
            out_neval,
            out_maxgrad,
            out_laststep,
            out_status,
        );
    }
}

/// # Safety
/// `work` must have `work_len` elements and `out_*` pointers must be non-null writable scalars.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn ucminfrust_run_rosenbrock_c(
    n: usize,
    work: *mut f64,
    work_len: usize,
    grtol: f64,
    xtol: f64,
    stepmax: f64,
    maxeval: i32,
    has_invh: i32,
    out_f: *mut f64,
    out_neval: *mut i32,
    out_maxgrad: *mut f64,
    out_laststep: *mut f64,
    out_status: *mut i32,
) {
    unsafe {
        run_direct_with_obj(
            n,
            work,
            work_len,
            grtol,
            xtol,
            stepmax,
            maxeval,
            has_invh,
            rosenbrock_nd_fg,
            out_f,
            out_neval,
            out_maxgrad,
            out_laststep,
            out_status,
        );
    }
}

/// # Safety
/// `work` must have `work_len` elements, `ctx` must point to a valid row-major `EcoDemoCtx`,
/// and `out_*` pointers must be non-null writable scalars.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn ucminfrust_run_ecodemo_rowmajor_c(
    n: usize,
    work: *mut f64,
    work_len: usize,
    grtol: f64,
    xtol: f64,
    stepmax: f64,
    maxeval: i32,
    has_invh: i32,
    ctx: *const EcoDemoCtx,
    out_f: *mut f64,
    out_neval: *mut i32,
    out_maxgrad: *mut f64,
    out_laststep: *mut f64,
    out_status: *mut i32,
) {
    if ctx.is_null() {
        unsafe {
            zero_direct_outputs(out_f, out_neval, out_maxgrad, out_laststep, out_status, -8);
        }
        return;
    }
    let c = unsafe { &*ctx };
    let Some(env_len) = c.n_sites.checked_mul(c.p) else {
        unsafe {
            zero_direct_outputs(out_f, out_neval, out_maxgrad, out_laststep, out_status, -8);
        }
        return;
    };
    let Some(expected_n) = ecodemo_expected_n(c.p) else {
        unsafe {
            zero_direct_outputs(out_f, out_neval, out_maxgrad, out_laststep, out_status, -8);
        }
        return;
    };
    if c.env_ptr.is_null()
        || c.y_ptr.is_null()
        || c.n_sites == 0
        || c.p == 0
        || env_len > MAX_F64_SLICE_LEN
        || c.n_sites > MAX_F64_SLICE_LEN
        || n != expected_n
    {
        unsafe {
            zero_direct_outputs(out_f, out_neval, out_maxgrad, out_laststep, out_status, -8);
        }
        return;
    }
    let env_s = unsafe { slice::from_raw_parts(c.env_ptr, env_len) };
    let y_s = unsafe { slice::from_raw_parts(c.y_ptr, c.n_sites) };
    unsafe {
        run_direct_with_obj(
            n,
            work,
            work_len,
            grtol,
            xtol,
            stepmax,
            maxeval,
            has_invh,
            |xv, gv| ecodemo_sdm_nll_fg_row_major(xv, gv, env_s, c.n_sites, c.p, y_s, c.l2_reg),
            out_f,
            out_neval,
            out_maxgrad,
            out_laststep,
            out_status,
        );
    }
}

/// # Safety
/// `x` must point to `n` readable `f64` values; `f` and `g` must point to writable storage.
#[no_mangle]
pub unsafe extern "C" fn ucminfrust_eval_rosenbrock_nd(
    n: i32,
    x: *const f64,
    f: *mut f64,
    g: *mut f64,
    _ctx: *mut c_void,
) {
    if n < 2 || x.is_null() || f.is_null() || g.is_null() {
        if !f.is_null() {
            unsafe {
                *f = f64::NAN;
            }
        }
        return;
    }
    let nu = n as usize;
    let xs = unsafe { slice::from_raw_parts(x, nu) };
    let gs = unsafe { slice::from_raw_parts_mut(g, nu) };
    unsafe {
        *f = rosenbrock_nd_fg(xs, gs);
    }
}

#[repr(C)]
pub struct EcoDemoCtx {
    pub env_ptr: *const f64,
    pub y_ptr: *const f64,
    pub n_sites: usize,
    pub p: usize,
    pub l2_reg: f64,
}

/// # Safety
/// `x`, `f`, `g`, and `ctx` (`*const EcoDemoCtx`) must be valid non-null aligned pointers.
#[no_mangle]
pub unsafe extern "C" fn ucminfrust_eval_ecodemo_sdm(
    n: i32,
    x: *const f64,
    f: *mut f64,
    g: *mut f64,
    ctx: *mut c_void,
) {
    if n <= 0 || x.is_null() || f.is_null() || g.is_null() || ctx.is_null() {
        if !f.is_null() {
            unsafe {
                *f = f64::NAN;
            }
        }
        return;
    }
    let c = unsafe { &*(ctx as *const EcoDemoCtx) };
    let d = n as usize;
    let Some(env_len) = c.n_sites.checked_mul(c.p) else {
        unsafe {
            *f = f64::NAN;
        }
        return;
    };
    let Some(expected_n) = ecodemo_expected_n(c.p) else {
        unsafe {
            *f = f64::NAN;
        }
        return;
    };
    if c.env_ptr.is_null()
        || c.y_ptr.is_null()
        || c.n_sites == 0
        || c.p == 0
        || env_len > MAX_F64_SLICE_LEN
        || c.n_sites > MAX_F64_SLICE_LEN
        || d != expected_n
    {
        unsafe {
            *f = f64::NAN;
        }
        return;
    }
    let xs = unsafe { slice::from_raw_parts(x, d) };
    let gs = unsafe { slice::from_raw_parts_mut(g, d) };
    let env_s = unsafe { slice::from_raw_parts(c.env_ptr, env_len) };
    let y_s = unsafe { slice::from_raw_parts(c.y_ptr, c.n_sites) };
    unsafe {
        *f = ecodemo_sdm_nll_fg(xs, gs, env_s, c.n_sites, c.p, y_s, c.l2_reg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ucminf_optimize;

    #[test]
    fn rosenbrock_2d_and_20d_converge_exact() {
        for n in [2usize, 20usize] {
            let wlen = unsafe { ucminfrust_work_len(n) };
            let mut work = vec![0.0_f64; wlen];
            for (i, slot) in work.iter_mut().enumerate().take(n) {
                *slot = if i % 2 == 0 { -1.2 } else { 1.0 };
            }
            let ctrl = Control {
                grtol: 1e-8,
                xtol: 1e-12,
                stepmax: 1.0,
                maxeval: 1000,
                has_invh: false,
            };
            let sum = ucminf_optimize(n, &mut work, &ctrl, &mut |xv, gv| rosenbrock_nd_fg(xv, gv));
            assert!(sum.status == 1 || sum.status == 2);
            assert!(sum.f < 1e-12, "f={}", sum.f);
            for v in &work[..n] {
                assert!((v - 1.0).abs() < 1e-5, "v={v}");
            }
        }
    }

    #[test]
    fn ecodemo_sdm_analytic_gradient_matches_finite_diff() {
        let n_sites = 120usize;
        let p = 6usize;
        let d = 1 + 2 * p + p * (p - 1) / 2;
        let env: Vec<f64> = (0..(n_sites * p))
            .map(|i| ((i as f64) * 0.37).sin())
            .collect();
        let y: Vec<f64> = (0..n_sites)
            .map(|i| if i % 3 == 0 { 1.0 } else { 0.0 })
            .collect();
        let x: Vec<f64> = (0..d).map(|i| 0.05 * ((i as f64) - 10.0)).collect();
        let mut g = vec![0.0_f64; d];
        let mut g_dummy = vec![0.0_f64; d];
        let _ = ecodemo_sdm_nll_fg(&x, &mut g, &env, n_sites, p, &y, 1e-3);
        let eps = 1e-6;
        for j in 0..d {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[j] += eps;
            xm[j] -= eps;
            let fp = ecodemo_sdm_nll_fg(&xp, &mut g_dummy, &env, n_sites, p, &y, 1e-3);
            let fm = ecodemo_sdm_nll_fg(&xm, &mut g_dummy, &env, n_sites, p, &y, 1e-3);
            let fd = (fp - fm) / (2.0 * eps);
            assert!(
                (g[j] - fd).abs() < 1e-7,
                "grad mismatch at {j}: analytic={} fd={fd}",
                g[j]
            );
        }
    }

    #[test]
    fn ecodemo_row_major_matches_col_major_to_1e13() {
        let n_sites = 120usize;
        let p = 6usize;
        let d = 1 + 2 * p + p * (p - 1) / 2;
        let env_col: Vec<f64> = (0..(n_sites * p))
            .map(|i| ((i as f64) * 0.37).sin())
            .collect();
        let mut env_row = vec![0.0_f64; n_sites * p];
        for i in 0..n_sites {
            for j in 0..p {
                env_row[i * p + j] = env_col[j * n_sites + i];
            }
        }
        let y: Vec<f64> = (0..n_sites)
            .map(|i| if i % 3 == 0 { 1.0 } else { 0.0 })
            .collect();
        let x: Vec<f64> = (0..d).map(|i| 0.05 * ((i as f64) - 10.0)).collect();
        let mut g_col = vec![0.0_f64; d];
        let mut g_row = vec![0.0_f64; d];
        let f_col = ecodemo_sdm_nll_fg(&x, &mut g_col, &env_col, n_sites, p, &y, 1e-3);
        let f_row = ecodemo_sdm_nll_fg_row_major(&x, &mut g_row, &env_row, n_sites, p, &y, 1e-3);
        assert!((f_col - f_row).abs() < 1e-13, "f_col={f_col} f_row={f_row}");
        for j in 0..d {
            assert!(
                (g_col[j] - g_row[j]).abs() < 1e-13,
                "g[{j}]: col={} row={}",
                g_col[j],
                g_row[j]
            );
        }
    }

    #[test]
    fn required_work_len_matches_7n_plus_2nn() {
        assert_eq!(core::required_work_len(0), None);
        assert_eq!(core::required_work_len(usize::MAX), None);
        for n in [1usize, 2, 5, 10, 50] {
            let nn = n * (n + 1) / 2;
            let expected = 7 * n + 2 * nn;
            assert_eq!(core::required_work_len(n), Some(expected));
            assert_eq!(core::required_work_len_v2(n), Some(expected));
            assert_eq!(unsafe { ucminfrust_work_len(n) }, expected);
        }
    }

    #[test]
    fn invhessian_lt_pd_nonpd_and_nan_checks() {
        let n = 2usize;
        let nn = n * (n + 1) / 2;
        let wlen = core::required_work_len(n).unwrap();
        let ctrl_pd = Control {
            grtol: 1e-8,
            xtol: 1e-12,
            stepmax: 1.0,
            maxeval: 500,
            has_invh: true,
        };

        // Positive-definite packed lower-triangular: diag(0.5, 0.25) -> [0.5, 0.0, 0.25]
        let pd_lt = [0.5_f64, 0.0, 0.25];
        let mut work_dir = vec![0.0_f64; wlen];
        work_dir[0] = -1.2;
        work_dir[1] = 1.0;
        work_dir[7 * n..7 * n + nn].copy_from_slice(&pd_lt);
        let sum_dir = ucminf_optimize(n, &mut work_dir, &ctrl_pd, &mut rosenbrock_nd_fg);
        assert!(sum_dir.status == 1 || sum_dir.status == 2);
        assert!(sum_dir.f < 1e-12);

        // Identical convergence via reverse-communication state machine
        let mut work_rev = vec![0.0_f64; wlen];
        work_rev[0] = -1.2;
        work_rev[1] = 1.0;
        work_rev[7 * n..7 * n + nn].copy_from_slice(&pd_lt);
        let mut st: UcminfRevState = unsafe { ::core::mem::zeroed() };
        let mut need = rev_init(&mut st, n, 1e-8, 1e-12, 1.0, 500, true, &mut work_rev);
        while need != 0 {
            let (left, right) = work_rev.split_at_mut(st.eval_g_offset);
            let xv = &left[st.eval_x_offset..st.eval_x_offset + n];
            let gv = &mut right[..n];
            st.eval_f = rosenbrock_nd_fg(xv, gv);
            need = rev_step(&mut st, &mut work_rev);
        }
        assert_eq!(st.status, sum_dir.status);
        assert_eq!(st.neval, sum_dir.n_eval);
        assert!((st.fx - sum_dir.f).abs() < 1e-14);

        // Non-PD matrix -> status = -7
        let mut work_nonpd = vec![0.0_f64; wlen];
        work_nonpd[0] = -1.2;
        work_nonpd[1] = 1.0;
        work_nonpd[7 * n..7 * n + nn].copy_from_slice(&[1.0, 2.0, 1.0]);
        let sum_nonpd = ucminf_optimize(n, &mut work_nonpd, &ctrl_pd, &mut rosenbrock_nd_fg);
        assert_eq!(sum_nonpd.status, -7);

        // NaN matrix -> status = -7
        let mut work_nan = vec![0.0_f64; wlen];
        work_nan[0] = -1.2;
        work_nan[1] = 1.0;
        work_nan[7 * n..7 * n + nn].copy_from_slice(&[f64::NAN, 0.0, 1.0]);
        let sum_nan = ucminf_optimize(n, &mut work_nan, &ctrl_pd, &mut rosenbrock_nd_fg);
        assert_eq!(sum_nan.status, -7);
    }
}

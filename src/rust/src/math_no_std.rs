//! Pure `#![no_std]` IEEE-754 `exp`, `log1p`, and branchless `softplus_sigmoid`
//! with zero `extern "C"` FFI barriers so LLVM can inline and auto-vectorize.

const INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
const SHIFT: f64 = 6_755_399_441_055_744.0_f64;

#[inline(always)]
fn exp_poly(r: f64, c: f64) -> f64 {
    let r2 = r * r;
    let tail = 0.5
        + r * (1.0 / 6.0
            + r * (1.0 / 24.0
                + r * (1.0 / 120.0
                    + r * (1.0 / 720.0
                        + r * (1.0 / 5_040.0
                            + r * (1.0 / 40_320.0
                                + r * (1.0 / 362_880.0
                                    + r * (1.0 / 3_628_800.0
                                        + r * (1.0 / 39_916_800.0
                                            + r * (1.0 / 479_001_600.0
                                                + r * (1.0 / 6_227_020_800.0)))))))))));
    1.0 + r + (c + r2 * tail)
}

#[inline(always)]
fn log_atanh_poly(z: f64) -> f64 {
    1.0 + z
        * (1.0 / 3.0
            + z * (1.0 / 5.0
                + z * (1.0 / 7.0
                    + z * (1.0 / 9.0
                        + z * (1.0 / 11.0
                            + z * (1.0 / 13.0
                                + z * (1.0 / 15.0
                                    + z * (1.0 / 17.0
                                        + z * (1.0 / 19.0 + z * (1.0 / 21.0))))))))))
}

/// Pure `#![no_std]` IEEE-754 `exp(x)` accurate to `<= 2 ULP` across all finite `f64`.
#[inline(always)]
pub fn ieee_exp(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if x <= -745.133_219_101_941_2 {
        return 0.0;
    }
    let kf = (x * INV_LN2 + SHIFT) - SHIFT;
    let k = kf as i32;
    let hi = x - kf * LN2_HI;
    let lo = kf * LN2_LO;
    let r = hi - lo;
    let c = (hi - r) - lo;
    let poly = exp_poly(r, c);
    if (-1021..=1023).contains(&k) {
        poly * f64::from_bits(((1023 + k) as u64) << 52)
    } else {
        let k1 = k / 2;
        let k2 = k - k1;
        poly * f64::from_bits(((1023 + k1) as u64) << 52)
            * f64::from_bits(((1023 + k2) as u64) << 52)
    }
}

/// Pure `#![no_std]` IEEE-754 `ln(1 + u)` accurate to `<= 2 ULP`.
#[inline(always)]
pub fn ieee_log1p(u: f64) -> f64 {
    if u.is_nan() || u < -1.0 {
        return f64::NAN;
    }
    if u == -1.0 {
        return f64::NEG_INFINITY;
    }
    if u.is_infinite() {
        return f64::INFINITY;
    }
    if u == 0.0 {
        return u;
    }
    let abs_u = f64::from_bits(u.to_bits() & 0x7fff_ffff_ffff_ffff);
    if abs_u <= 0.292_893_218_813_452_4 {
        let s = u / (2.0 + u);
        return 2.0 * s * log_atanh_poly(s * s);
    }
    let w = 1.0 + u;
    let corr = if abs_u >= 1.0 {
        (u - w) + 1.0
    } else {
        (1.0 - w) + u
    };
    let bits = w.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let mant = bits & 0x000f_ffff_ffff_ffff;
    let (m_i, f_bits) = if mant > 0x0006_a09e_667f_3bcd {
        (exp_bits - 1022, (0x3fe_u64 << 52) | mant)
    } else {
        (exp_bits - 1023, (0x3ff_u64 << 52) | mant)
    };
    let f = f64::from_bits(f_bits);
    let scale = if m_i <= 1022 {
        f64::from_bits(((1023 - m_i) as u64) << 52)
    } else {
        0.0
    };
    let cf = corr * scale;
    let s = ((f - 1.0) + cf) / ((f + 1.0) + cf);
    let mf = m_i as f64;
    mf * LN2_LO + (2.0 * s * log_atanh_poly(s * s) + mf * LN2_HI)
}

/// Branchless SIMD-friendly `(softplus(eta), sigmoid(eta))` for logistic SDM kernels.
#[inline(always)]
pub fn softplus_sigmoid_branchless(eta: f64) -> (f64, f64) {
    let a = f64::from_bits(eta.to_bits() & 0x7fff_ffff_ffff_ffff);
    let ac = if a > 708.0 { 708.0 } else { a };
    let x = -ac;
    let kf = (x * INV_LN2 + SHIFT) - SHIFT;
    let k = kf as i64;
    let hi = x - kf * LN2_HI;
    let lo = kf * LN2_LO;
    let r = hi - lo;
    let c = (hi - r) - lo;
    let em = exp_poly(r, c) * f64::from_bits(((1023 + k) as u64) << 52);

    let use_half = em > 0.414_213_562_373_095_03;
    let s = if use_half {
        (em - 1.0) / (em + 3.0)
    } else {
        em / (2.0 + em)
    };
    let m_ln2 = if use_half { LN2_HI + LN2_LO } else { 0.0 };
    let l1p = m_ln2 + 2.0 * s * log_atanh_poly(s * s);

    let pos = if eta > 0.0 { eta } else { 0.0 };
    let softplus = pos + l1p;
    let inv = 1.0 / (1.0 + em);
    let prob = if eta >= 0.0 { inv } else { em * inv };
    (softplus, prob)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp_diff(a: f64, b: f64) -> u64 {
        if a == b {
            return 0;
        }
        let ia = a.to_bits() as i64;
        let ib = b.to_bits() as i64;
        (ia - ib).unsigned_abs()
    }

    #[test]
    fn ieee_exp_within_2_ulp_across_10000_points() {
        let mut max_ulp = 0u64;
        for i in 0..10_000 {
            let x = -700.0 + (i as f64) * (1400.0 / 9999.0);
            let got = ieee_exp(x);
            let refv = x.exp();
            let u = ulp_diff(got, refv);
            if u > max_ulp {
                max_ulp = u;
            }
        }
        assert!(max_ulp <= 2, "ieee_exp max ULP = {max_ulp}");
    }

    #[test]
    fn ieee_log1p_within_2_ulp_across_10000_points() {
        let mut max_ulp = 0u64;
        for i in 0..10_000 {
            let u = if i < 5_000 {
                -0.999_999 + (i as f64) * (1.999_999 / 4999.0)
            } else {
                1.0 + ((i - 5_000) as f64) * 200.0
            };
            let got = ieee_log1p(u);
            let refv = u.ln_1p();
            let ulp = ulp_diff(got, refv);
            if ulp > max_ulp {
                max_ulp = ulp;
            }
        }
        assert!(max_ulp <= 2, "ieee_log1p max ULP = {max_ulp}");
    }

    #[test]
    fn softplus_sigmoid_matches_std_reference() {
        for i in 0..10_000 {
            let eta = -800.0 + (i as f64) * (1600.0 / 9999.0);
            let (sp, pr) = softplus_sigmoid_branchless(eta);
            let (ref_sp, ref_pr) = if eta >= 0.0 {
                let em = (-eta).exp();
                (eta + em.ln_1p(), 1.0 / (1.0 + em))
            } else {
                let ep = eta.exp();
                (ep.ln_1p(), ep / (1.0 + ep))
            };
            let sp_err = (sp - ref_sp).abs() / ref_sp.abs().max(1.0);
            let pr_err = (pr - ref_pr).abs();
            assert!(sp_err <= 2e-15, "eta={eta} sp_err={sp_err}");
            assert!(pr_err <= 2e-15, "eta={eta} pr_err={pr_err}");
        }
    }
}

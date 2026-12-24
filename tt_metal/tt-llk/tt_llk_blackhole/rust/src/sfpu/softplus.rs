// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Softplus of a float tile, `ln(1 + exp(beta * x)) / beta`, with `x` kept where `beta * x` is above a threshold
//! (ckernel_sfpu_softplus.h). Of the C++ header's two kernels this is the one of a build without INP_FLOAT32, the
//! one the LLK test compiles: two vectors an iteration, no lane predicated but in the final stores.
//!
//! With `t = beta * x` and `u = exp(-|t|)`, softplus is `(max(t, 0) + ln(1 + u)) / beta`:
//! - `u = 2^(y - 127)` for `y = max(127 - |t| / ln2, 0)`. With `k = trunc(y)` and `f = y - k`, a cubic `p(f)` near
//!   `2^f` is in `[1, 2)`, and `u` is `p` with `k` as its exponent field.
//! - `ln(1 + u) = u * q` for `q = 1 + u * h(u)`, `h` a cubic.
//! - The result is `u * (q / beta) + max(x, 0)`, the maximum being a minimum for a negative beta.
//!
//! The C++ kernel gets beta, its reciprocal and the threshold as constants of the build, and its body is a template
//! on what they allow: a beta of one drops the multiplies by it, a threshold of 16 or more with it drops the
//! predicate. The compiler assigns the LRegs of each instantiation afresh, and issues a multiply by a constant by
//! the constant's value. `Instance` and `scale_bf16!` below are those two things; with them the one body here issues
//! what each instantiation of the C++ one does.
use super::*;
use crate::llk::kernels::math_common;

/// FP32 bit patterns a parameter is compared with: 1.0, -1.0, 16.0 and +infinity.
const ONE: u32 = 0x3f80_0000;
const NEG_ONE: u32 = 0xbf80_0000;
const SIXTEEN: u32 = 0x4180_0000;
const INFINITY: u32 = 0x7f80_0000;

/// -1/ln2, for `y = 127 - |t| / ln2` (SOFTPLUS_BF16_NEG_ONE_LN2): programmable constant 0.
const NEG_ONE_LN2: u32 = 0xbfb8_aa3b; // -1.4426950216293334961
/// The FP32 exponent bias, 127.0 (SOFTPLUS_BF16_EXP_BIAS), as BF16.
const EXP_BIAS_BF16: u32 = 0x42fe;

/// `p(f) = 1 + f * (P1 + f * (P2 + f * P3))`, near `2^f` on `[0, 1)` (SOFTPLUS_BF16_P1 to P3). P1 is programmable
/// constant 1; P2 is exact as FP16 and P3 as BF16, an SFPLOADI each.
const P1: u32 = 0x3f32_0700; // 0.6954193115234375
const P2_FP16: u32 = 0x333e; // 0.226318359375
const P3_BF16: u32 = 0x3da0; // 0.078125

/// `h(u) = H0 + u * (H1 + u * (H2 + u * H3))`, near `(ln(1 + u) / u - 1) / u` on `[0, 1]` (SOFTPLUS_BF16_H0 to H3),
/// each exact as FP16. H1 is programmable constant 2.
const H0_FP16: u32 = 0xb7f7; // -0.497802734375
const H1_FP16: u32 = 0x34f3; // 0.309326171875
const H2_FP16: u32 = 0xb12b; // -0.1614990234375
const H3_FP16: u32 = 0x2986; // 0.04315185546875

/// The row counter past the two vectors of an iteration.
const NEXT_PAIR: IncRwc = IncRwc { cr: 0, d: 4, b: 0, a: 0 };

/// The row counters to zero, and the three constants that are not exact as BF16 or FP16, or are read most, in the
/// programmable constants: -1/ln2, P1 and H1 (softplus_init without INP_FLOAT32). Follows the frame's `init_once`.
pub fn init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, NEG_ONE_LN2);
    set_prgm_float(LREG_PRGM1, P1);
    // H1 is exact as FP16: the compiler loads it with one SFPLOADI, a form `set_prgm_float` does not have.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Fp16, imm: H1_FP16 });
    tti!(SfpConfig { imm: 0, dest: LREG_PRGM2, mode: CONFIG_FROM_LREG0 });
}

/// The LRegs one instantiation of the pair body keeps its values in, by the C++ variable; an array is the two vectors
/// of the pair.
struct LRegs {
    /// cBias.
    bias: u32,
    /// x from Dst, then `t = beta * x`, `|t|` and y.
    y: [u32; 2],
    /// k, then u (the SFPSETEXP builds it on k), then r, the result.
    k: [u32; 2],
    /// k as a float.
    kf: [u32; 2],
    /// f, then the finished p.
    f: [u32; 2],
    /// vP3 and vP2 (cP3 and cP2 with a unit beta, loaded before the loop).
    p3: u32,
    p2: u32,
    /// p under way.
    p: [u32; 2],
    /// cH3, cH2 and cH0. cRecip, where it is loaded, follows cH0 in its LReg.
    h3: u32,
    h2: u32,
    h0: u32,
    /// h, then q.
    h: [u32; 2],
    /// m, the linear term.
    m: [u32; 2],
    /// thr, and x read again for each predicate. An instantiation with no predicate reads neither.
    thr: u32,
    t: [u32; 2],
}

/// beta_v, the LReg that holds beta across the loop where the multiply by it is not folded (`scale_bf16!`): the one
/// LReg the instantiations for a beta other than one leave free.
const BETA_V: u32 = 7;

/// An instantiation of softplus_body_bf16_x2: its template arguments, and the LRegs the compiler gave it. The Dst
/// format, a template argument too, is a run-time one here.
trait Instance {
    const UNIT_BETA: bool;
    const POSITIVE_BETA: bool;
    const THRESHOLD_PRED: bool;
    const R: LRegs;
}

/// A beta of one, no threshold predicate, a 32-bit Dst.
struct UnitFp32;
impl Instance for UnitFp32 {
    const UNIT_BETA: bool = true;
    const POSITIVE_BETA: bool = true;
    const THRESHOLD_PRED: bool = false;
    const R: LRegs = LRegs {
        bias: 0,
        y: [5, 2],
        k: [1, 0],
        kf: [6, 6],
        f: [5, 2],
        p3: 4,
        p2: 3,
        p: [7, 6],
        h3: 2,
        h2: 6,
        h0: 6,
        h: [5, 2],
        m: [7, 6],
        thr: 0,
        t: [0, 0],
    };
}

/// A beta of one, no threshold predicate, a 16-bit Dst: the results are rounded before the stores, and the second
/// vector, P3 and P2 are in other LRegs for it.
struct UnitBf16;
impl Instance for UnitBf16 {
    const UNIT_BETA: bool = true;
    const POSITIVE_BETA: bool = true;
    const THRESHOLD_PRED: bool = false;
    const R: LRegs = LRegs { y: [5, 4], f: [5, 4], p3: 3, p2: 2, h3: 4, h: [5, 4], ..UnitFp32::R };
}

/// A beta of one with a threshold below 16: the stores are predicated.
struct UnitPred;
impl Instance for UnitPred {
    const UNIT_BETA: bool = true;
    const POSITIVE_BETA: bool = true;
    const THRESHOLD_PRED: bool = true;
    const R: LRegs = LRegs { y: [5, 1], k: [2, 0], f: [5, 1], h3: 1, h: [5, 1], thr: 1, t: [5, 2], ..UnitFp32::R };
}

/// A positive beta other than one.
struct Positive;
impl Instance for Positive {
    const UNIT_BETA: bool = false;
    const POSITIVE_BETA: bool = true;
    const THRESHOLD_PRED: bool = true;
    const R: LRegs = LRegs {
        bias: 1,
        y: [3, 0],
        k: [2, 1],
        kf: [4, 3],
        f: [4, 0],
        p3: 3,
        p2: 6,
        p: [5, 3],
        h3: 0,
        h2: 4,
        h0: 4,
        h: [3, 0],
        m: [5, 4],
        thr: 3,
        t: [0, 0],
    };
}

/// A negative beta (or a zero, or a NaN): the linear term is a minimum.
struct Negative;
impl Instance for Negative {
    const UNIT_BETA: bool = false;
    const POSITIVE_BETA: bool = false;
    const THRESHOLD_PRED: bool = true;
    const R: LRegs = LRegs { bias: 0, y: [3, 2], k: [1, 0], f: [4, 2], h3: 2, h: [3, 2], t: [2, 1], ..Positive::R };
}

/// Whether the FP32 value of bit pattern `bits` is exact as BF16. The compiler multiplies by such a constant with
/// no LReg for it: an SFPMULI, or for -1.0 a negation.
const fn exact_as_bf16(bits: u32) -> bool {
    bits & 0xffff == 0
}

/// LReg `$x` times beta (softplus_scale_bf16 for a beta other than one), the way the compiler issues a multiply by
/// the constant beta is in the C++ build: a negation for -1.0, an SFPMULI for another value exact as BF16. Any other
/// beta is multiplied by from `BETA_V`, which the loop loads; no build of the test has one, so that form is the C++
/// source's and not a recorded one.
macro_rules! scale_bf16 {
    ($x:expr, $beta:expr) => {
        if $beta == NEG_ONE {
            tti!(SfpMov { src: $x, dest: $x, mode: MOV_NEGATE });
        } else if exact_as_bf16($beta) {
            push(SfpMulI { imm: $beta >> 16, dest: $x, mode: MAD_NONE });
        } else {
            tti!(SfpMul { a: BETA_V, b: $x, c: LREG_ZERO, dest: $x, mode: MAD_NONE });
            // The product's reader is the next instruction.
            tti!(SfpNop);
        }
    };
}

/// The two vectors at the row counter to their softplus (softplus_body_bf16_x2): both are worked out in every lane,
/// step by step in turn, and stored in the lanes where `beta * x <= threshold`, or in all of them if the
/// instantiation has no predicate. The counter stays. `beta`, `beta_reciprocal` and `threshold` are FP32 bit
/// patterns.
#[inline(always)]
fn body_bf16_x2<I: Instance>(is_fp32_dest_acc_en: bool, beta: u32, beta_reciprocal: u32, threshold: u32) {
    // y = 127 - |beta * x| / ln2.
    tti!(SfpLoadI { lreg: I::R.bias, format: ImmFormat::Bf16, imm: EXP_BIAS_BF16 });
    tti!(dst_load(I::R.y[0], 0));
    if !I::UNIT_BETA {
        scale_bf16!(I::R.y[0], beta);
    }
    tti!(SfpSetSgn { imm: 0, src: I::R.y[0], dest: I::R.y[0], mode: SETSGN_IMM });
    tti!(SfpMad { a: I::R.y[0], b: LREG_PRGM0, c: I::R.bias, dest: I::R.y[0], mode: MAD_NONE });
    tti!(dst_load(I::R.y[1], 1));
    if !I::UNIT_BETA {
        scale_bf16!(I::R.y[1], beta);
    }
    tti!(SfpSetSgn { imm: 0, src: I::R.y[1], dest: I::R.y[1], mode: SETSGN_IMM });
    tti!(SfpMad { a: I::R.y[1], b: LREG_PRGM0, c: I::R.bias, dest: I::R.y[1], mode: MAD_NONE });
    // max(y, 0): SFPSWAP's `a` takes the maximum, and a constant LReg is not written.
    tti!(SfpSwap { a: I::R.y[0], b: LREG_ZERO, mode: SWAP_MIN_MAX });
    tti!(SfpSwap { a: I::R.y[1], b: LREG_ZERO, mode: SWAP_MIN_MAX });
    // k = trunc(y), a 16-bit unsigned integer, and f = y - k.
    tti!(SfpStochRnd {
        rounding: Rounding::Zero,
        imm: 0,
        b: LREG_ZERO,
        src: I::R.y[0],
        dest: I::R.k[0],
        mode: STOCH_FP32_TO_UINT16
    });
    tti!(SfpStochRnd {
        rounding: Rounding::Zero,
        imm: 0,
        b: LREG_ZERO,
        src: I::R.y[1],
        dest: I::R.k[1],
        mode: STOCH_FP32_TO_UINT16
    });
    tti!(SfpCast { src: I::R.k[0], dest: I::R.kf[0], mode: SFPCAST_SM32_TO_FP32_RNE });
    tti!(SfpAdd { a: LREG_ONE, b: I::R.kf[0], c: I::R.y[0], dest: I::R.f[0], mode: MAD_NEGATE_A });
    tti!(SfpCast { src: I::R.k[1], dest: I::R.kf[1], mode: SFPCAST_SM32_TO_FP32_RNE });
    tti!(SfpAdd { a: LREG_ONE, b: I::R.kf[1], c: I::R.y[1], dest: I::R.f[1], mode: MAD_NEGATE_A });

    // p = 1 + f * (P1 + f * (P2 + f * P3)). With a unit beta the loop has P3 and P2 loaded.
    if !I::UNIT_BETA {
        tti!(SfpLoadI { lreg: I::R.p3, format: ImmFormat::Bf16, imm: P3_BF16 });
        tti!(SfpLoadI { lreg: I::R.p2, format: ImmFormat::Fp16, imm: P2_FP16 });
    }
    tti!(SfpMad { a: I::R.f[0], b: I::R.p3, c: I::R.p2, dest: I::R.p[0], mode: MAD_NONE });
    tti!(SfpMad { a: I::R.f[1], b: I::R.p3, c: I::R.p2, dest: I::R.p[1], mode: MAD_NONE });
    tti!(SfpMad { a: I::R.f[0], b: I::R.p[0], c: LREG_PRGM1, dest: I::R.p[0], mode: MAD_NONE });
    tti!(SfpMad { a: I::R.f[1], b: I::R.p[1], c: LREG_PRGM1, dest: I::R.p[1], mode: MAD_NONE });
    tti!(SfpMad { a: I::R.f[0], b: I::R.p[0], c: LREG_ONE, dest: I::R.f[0], mode: MAD_NONE });
    tti!(SfpMad { a: I::R.f[1], b: I::R.p[1], c: LREG_ONE, dest: I::R.f[1], mode: MAD_NONE });
    // u = p * 2^(k - 127): SFPSETEXP gives p the exponent in the low bits of its destination, k.
    tti!(SfpSetExp { imm: 0, src: I::R.f[0], dest: I::R.k[0], mode: SETEXP_NONE });
    tti!(SfpSetExp { imm: 0, src: I::R.f[1], dest: I::R.k[1], mode: SETEXP_NONE });

    // h = H0 + u * (H1 + u * (H2 + u * H3)).
    tti!(SfpLoadI { lreg: I::R.h3, format: ImmFormat::Fp16, imm: H3_FP16 });
    tti!(SfpLoadI { lreg: I::R.h2, format: ImmFormat::Fp16, imm: H2_FP16 });
    tti!(SfpMad { a: I::R.k[0], b: I::R.h3, c: I::R.h2, dest: I::R.h[0], mode: MAD_NONE });
    tti!(SfpMad { a: I::R.k[1], b: I::R.h3, c: I::R.h2, dest: I::R.h[1], mode: MAD_NONE });
    tti!(SfpMad { a: I::R.k[0], b: I::R.h[0], c: LREG_PRGM2, dest: I::R.h[0], mode: MAD_NONE });
    tti!(SfpMad { a: I::R.k[1], b: I::R.h[1], c: LREG_PRGM2, dest: I::R.h[1], mode: MAD_NONE });
    tti!(SfpLoadI { lreg: I::R.h0, format: ImmFormat::Fp16, imm: H0_FP16 });
    tti!(SfpMad { a: I::R.k[0], b: I::R.h[0], c: I::R.h0, dest: I::R.h[0], mode: MAD_NONE });
    tti!(SfpMad { a: I::R.k[1], b: I::R.h[1], c: I::R.h0, dest: I::R.h[1], mode: MAD_NONE });
    // q = 1 + u * h, and for a beta other than one q / beta, as a multiply by the reciprocal.
    if !I::UNIT_BETA && beta_reciprocal == NEG_ONE {
        // The compiler folds a multiply by -1.0 into the SFPMAD: -(u * h) - 1.
        tti!(SfpMad { a: I::R.k[0], b: I::R.h[0], c: LREG_ONE, dest: I::R.h[0], mode: MAD_NEGATE_A | MAD_NEGATE_C });
        tti!(SfpMad { a: I::R.k[1], b: I::R.h[1], c: LREG_ONE, dest: I::R.h[1], mode: MAD_NEGATE_A | MAD_NEGATE_C });
    } else {
        tti!(SfpMad { a: I::R.k[0], b: I::R.h[0], c: LREG_ONE, dest: I::R.h[0], mode: MAD_NONE });
        tti!(SfpMad { a: I::R.k[1], b: I::R.h[1], c: LREG_ONE, dest: I::R.h[1], mode: MAD_NONE });
        if !I::UNIT_BETA {
            if exact_as_bf16(beta_reciprocal) {
                // A reciprocal exact as BF16 is an SFPMULI.
                push(SfpMulI { imm: beta_reciprocal >> 16, dest: I::R.h[0], mode: MAD_NONE });
                push(SfpMulI { imm: beta_reciprocal >> 16, dest: I::R.h[1], mode: MAD_NONE });
            } else {
                // cRecip, in the LReg cH0 is done with. No build of the test has such a reciprocal: this is the C++
                // source's form, not a recorded one.
                load_float(I::R.h0, beta_reciprocal);
                tti!(SfpMul { a: I::R.h[0], b: I::R.h0, c: LREG_ZERO, dest: I::R.h[0], mode: MAD_NONE });
                tti!(SfpMul { a: I::R.h[1], b: I::R.h0, c: LREG_ZERO, dest: I::R.h[1], mode: MAD_NONE });
            }
        }
    }

    // m = max(x, 0), or min(x, 0) for a negative beta, on x read again: SFPSWAP's `a` takes the maximum and `b` the
    // minimum. Then r = u * q + m.
    tti!(dst_load(I::R.m[0], 0));
    if I::POSITIVE_BETA {
        tti!(SfpSwap { a: I::R.m[0], b: LREG_ZERO, mode: SWAP_MIN_MAX });
    } else {
        tti!(SfpSwap { a: LREG_ZERO, b: I::R.m[0], mode: SWAP_MIN_MAX });
    }
    tti!(dst_load(I::R.m[1], 1));
    if I::POSITIVE_BETA {
        tti!(SfpSwap { a: I::R.m[1], b: LREG_ZERO, mode: SWAP_MIN_MAX });
    } else {
        tti!(SfpSwap { a: LREG_ZERO, b: I::R.m[1], mode: SWAP_MIN_MAX });
    }
    tti!(SfpMad { a: I::R.k[0], b: I::R.h[0], c: I::R.m[0], dest: I::R.k[0], mode: MAD_NONE });
    tti!(SfpMad { a: I::R.k[1], b: I::R.h[1], c: I::R.m[1], dest: I::R.k[1], mode: MAD_NONE });
    if !is_fp32_dest_acc_en {
        // To the nearest BF16: the store to a 16-bit Dst truncates.
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: I::R.k[0],
            dest: I::R.k[0],
            mode: STOCH_FP32_TO_BF16
        });
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: I::R.k[1],
            dest: I::R.k[1],
            mode: STOCH_FP32_TO_BF16
        });
    }

    if I::THRESHOLD_PRED {
        // Each result is stored in the lanes where `beta * x <= threshold`, on x read once more; the others keep x.
        load_float(I::R.thr, threshold);
        tti!(dst_load(I::R.t[0], 0));
        if !I::UNIT_BETA {
            scale_bf16!(I::R.t[0], beta);
        }
        tti!(SfpLe { imm: 0, src: I::R.thr, dest: I::R.t[0], mode: SFPCMP_SET_CC });
        tti!(dst_store(I::R.k[0], 0));
        tti!(ALL_LANES);
        tti!(dst_load(I::R.t[1], 1));
        if !I::UNIT_BETA {
            scale_bf16!(I::R.t[1], beta);
        }
        tti!(SfpLe { imm: 0, src: I::R.thr, dest: I::R.t[1], mode: SFPCMP_SET_CC });
        tti!(dst_store(I::R.k[1], 1));
        tti!(ALL_LANES);
    } else {
        tti!(dst_store(I::R.k[0], 0));
        tti!(dst_store(I::R.k[1], 1));
    }
}

/// `iterations` vectors, two at a time (softplus_loop_bf16_x2). What the body reads in every iteration and no
/// iteration writes is loaded first: P3 and P2 for a unit beta, else beta where the multiply by it needs an LReg.
#[inline(never)]
fn loop_bf16_x2<I: Instance>(
    iterations: u32,
    is_fp32_dest_acc_en: bool,
    beta: u32,
    beta_reciprocal: u32,
    threshold: u32,
) {
    if I::UNIT_BETA {
        tti!(SfpLoadI { lreg: I::R.p3, format: ImmFormat::Bf16, imm: P3_BF16 });
        tti!(SfpLoadI { lreg: I::R.p2, format: ImmFormat::Fp16, imm: P2_FP16 });
    } else if !exact_as_bf16(beta) {
        load_float(BETA_V, beta);
    }
    for _ in 0..iterations / 2 {
        body_bf16_x2::<I>(is_fp32_dest_acc_en, beta, beta_reciprocal, threshold);
        tti!(NEXT_PAIR);
    }
}

/// `iterations` vectors to their softplus (calculate_softplus without INP_FLOAT32, which does not read its
/// APPROXIMATION_MODE); `iterations` must be even. `beta`, `beta_reciprocal` (1 / beta) and `threshold` are FP32 bit
/// patterns. Where `beta * x` is above the threshold the value stays as it is.
///
/// The tests on the parameters are the C++ kernel's, which picks an instantiation of its loop by them: a unit beta
/// (beta and its reciprocal both 1.0) has no multiply by either, and with a threshold from 16.0 to +infinity no
/// predicate, as the formula returns x there by itself; else beta's sign picks the linear term. The compiler's LRegs
/// are known for the instantiations the LLK test builds. A unit beta with a predicate and a beta other than one
/// are built there for a 32-bit Dst only: for a 16-bit Dst they run here on the same LRegs, with the rounding added.
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool, beta: u32, beta_reciprocal: u32, threshold: u32) {
    llk_assert!(iterations % 2 == 0);
    if beta == ONE && beta_reciprocal == ONE {
        if threshold.wrapping_sub(SIXTEEN) <= INFINITY - SIXTEEN {
            // The one instantiation whose LRegs are known for both Dst formats: they differ.
            if is_fp32_dest_acc_en {
                loop_bf16_x2::<UnitFp32>(iterations, is_fp32_dest_acc_en, beta, beta_reciprocal, threshold);
            } else {
                loop_bf16_x2::<UnitBf16>(iterations, is_fp32_dest_acc_en, beta, beta_reciprocal, threshold);
            }
        } else {
            loop_bf16_x2::<UnitPred>(iterations, is_fp32_dest_acc_en, beta, beta_reciprocal, threshold);
        }
    } else if beta.wrapping_sub(1) < INFINITY {
        // Above zero, +infinity included, on the bits.
        loop_bf16_x2::<Positive>(iterations, is_fp32_dest_acc_en, beta, beta_reciprocal, threshold);
    } else {
        loop_bf16_x2::<Negative>(iterations, is_fp32_dest_acc_en, beta, beta_reciprocal, threshold);
    }
}

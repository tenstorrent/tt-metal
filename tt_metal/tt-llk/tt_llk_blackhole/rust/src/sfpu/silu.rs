// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! SiLU of a float tile, `x * sigmoid(x)` (ckernel_sfpu_silu.h).
//!
//! With `t = exp(-|x|)`, which cannot overflow, the result is `x / (1 + t)` for `x >= 0` and `(x * t) / (1 + t)`
//! for `x < 0`. Far below zero `t` is smaller than the smallest normal float while `x * t` is not, so the kernel
//! holds `t` times a power of two (`tk`) and takes the power off after the multiplication by `x`.
//!
//! As in sigmoid.rs, a vector's instructions are written once over a table of LRegs, and the tables are the
//! compiler's allocations: one for the loop over more than eight vectors, and for eight (a face) one for all but
//! the last vector and one for the last.
use super::sigmoid::{
    EXP_21F_C0, EXP_FP32_C2, EXP_FP32_C3, EXP_FP32_C4, EXP_FP32_NEG_LN2_HI, EXP_FP32_NEG_LN2_LO, EXP_FP32_P0_FP16,
    EXP_FP32_P1, UNROLL,
};
use super::*;
use crate::llk::kernels::math_common;

/// The 16-bit Dst arm's scale, 2^32: what its exponent's bias grows to (127 + SILU_BF16_SHIFT), and what takes the
/// scale off (SILU_BF16_SCALE), as BF16 immediates.
const BF16_SCALED_BIAS: u32 = 0x431f; // 159.0
const BF16_UNSCALE: u32 = 0x2f80; // 2^-32

/// The polynomial of the exponential in sigmoid.rs for 2 to the power of a fraction, its last two coefficients
/// rescaled from a 23-bit integer argument to a fraction in [0, 1) (SILU_C1F, SILU_C2F): by 2^23 and by 2^46.
const SILU_C1F: u32 = 0x3f28_5ada; // 0.65763628
const SILU_C2F: u32 = 0x3eac_a418; // 0.33718944

/// The 32-bit Dst arm's scale, 2^49: the bound `-|x|` is held above, where the scaled exponent reaches zero
/// (SILU_FP32_CLAMP) and what takes the scale off (SILU_FP32_UNSCALE), as BF16 immediates, and the exponent's bias
/// with the scale in it (SILU_FP32_SHIFT + 127).
const FP32_CLAMP: u32 = 0xc2f4; // -122.0
const FP32_UNSCALE: u32 = 0x2700; // 2^-49
const FP32_SCALED_BIAS: u32 = 176;

/// The row counters to zero, then the exact sigmoid's init, which resets them again and programs the 2 and the
/// 1/ln 2 this kernel reads (silu_init, whatever its APPROXIMATION_MODE). Follows the frame's `init`.
pub fn init() {
    math_common::reset_counters();
    sigmoid::init(false);
}

/// `iterations` vectors to their SiLU (calculate_silu). With a 16-bit Dst the results are rounded to BF16.
pub fn calculate(is_fp32_dest_acc_en: bool, iterations: u32) {
    if is_fp32_dest_acc_en {
        calculate_fp32(iterations);
    } else {
        calculate_bf16(iterations);
    }
}

// The 16-bit Dst arm --------------------------------------------------------------------------------------------------

/// The LRegs of the bf16 arm's values.
struct Bf16Regs {
    /// The polynomial's coefficients, loaded once, before the vectors.
    c0: u32,
    c1f: u32,
    c2f: u32,
    /// The vector; where it is negative, then `x * t`; the result.
    x: u32,
    /// `-|x|`, then the scaled exponent xlog2.
    xlog2: u32,
    /// The exponent's bias, then 2^-32.
    k: u32,
    /// The integer part of xlog2, then `tk`.
    i: u32,
    /// The fraction of xlog2, then the polynomial of it; the polynomial's intermediate value.
    f: u32,
    pt: u32,
    /// `1 + t`, then the Newton step's factor.
    d: u32,
    /// The reciprocal's estimate.
    y: u32,
}

/// More than `UNROLL` vectors: every vector of the loop.
const BF16_LOOP: Bf16Regs = Bf16Regs { c0: 3, c1f: 2, c2f: 1, x: 0, xlog2: 7, k: 4, i: 6, f: 5, pt: 7, d: 4, y: 5 };

/// No more than `UNROLL` vectors: all but the last.
const BF16_UNROLLED: Bf16Regs = Bf16Regs { c0: 2, c1f: 3, c2f: 1, ..BF16_LOOP };

/// The last of them: the coefficients' LRegs are taken over as each has been read.
const BF16_UNROLLED_LAST: Bf16Regs = Bf16Regs { pt: 1, d: 1, y: 2, ..BF16_UNROLLED };

/// The three coefficients calculate_silu keeps in LRegs over its vectors when Dst is 16-bit (its `HoistedIf`
/// declarations), into the LRegs of `$r`, a `Bf16Regs`.
macro_rules! bf16_constants {
    ($r:ident) => {
        tti!(load_low($r.c0, EXP_21F_C0));
        tti!(load_high($r.c0, EXP_21F_C0));
        tti!(load_low($r.c1f, SILU_C1F));
        tti!(load_high($r.c1f, SILU_C1F));
        tti!(load_low($r.c2f, SILU_C2F));
        tti!(load_high($r.c2f, SILU_C2F));
    };
}

/// `2^($xlog2 - 127)` for an `$xlog2` in [0, 255), into `$i` (_silu_exp2_): the integer part of xlog2 is the
/// result's exponent field, and a polynomial of the fraction its significand. `$f` and `$pt` are used on the way.
macro_rules! silu_exp2 {
    (xlog2: $xlog2:expr, i: $i:expr, f: $f:expr, pt: $pt:expr, c0: $c0:expr, c1f: $c1f:expr, c2f: $c2f:expr) => {
        // i = xlog2 rounded toward zero (a sign-magnitude integer), and f = xlog2 - i.
        tti!(SfpStochRnd {
            rounding: Rounding::Zero,
            imm: 0,
            b: LREG_ZERO,
            src: $xlog2,
            dest: $i,
            mode: STOCH_FP32_TO_SMAG16
        });
        tti!(SfpCast { src: $i, dest: $f, mode: SFPCAST_SM32_TO_FP32_RNE });
        tti!(SfpAdd { a: LREG_ONE, b: $f, c: $xlog2, dest: $f, mode: MAD_NEGATE_A });
        // p = c0 + f * (c1f + f * c2f), then p with i as its exponent: SFPSETEXP reads the exponent from its
        // destination, which is where the result is left.
        tti!(SfpMad { a: $f, b: $c2f, c: $c1f, dest: $pt, mode: MAD_NONE });
        tti!(SfpMad { a: $f, b: $pt, c: $c0, dest: $f, mode: MAD_NONE });
        tti!(SfpSetExp { imm: 0, src: $f, dest: $i, mode: SETEXP_NONE });
    };
}

/// The SiLU of the vector in `$r.x`, in place, through the LRegs of `$r`, a `Bf16Regs` (_sfpu_silu_bf16_).
macro_rules! sfpu_silu_bf16 {
    ($r:ident) => {
        // -|x|, and xlog2 = -|x| / ln 2 + 127 + 32, held at zero from below (SFPSWAP leaves the maximum in `a`; a
        // constant LReg is not written). Before the clamp, 2^-32 replaces the bias in its LReg.
        tti!(SfpSetSgn { imm: 1, src: $r.x, dest: $r.xlog2, mode: SETSGN_IMM });
        tti!(SfpLoadI { lreg: $r.k, format: ImmFormat::Bf16, imm: BF16_SCALED_BIAS });
        tti!(SfpMad { a: $r.xlog2, b: LREG_PRGM1, c: $r.k, dest: $r.xlog2, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: $r.k, format: ImmFormat::Bf16, imm: BF16_UNSCALE });
        tti!(SfpSwap { a: $r.xlog2, b: LREG_ZERO, mode: SWAP_MIN_MAX });
        // tk = t * 2^32.
        silu_exp2!(xlog2: $r.xlog2, i: $r.i, f: $r.f, pt: $r.pt, c0: $r.c0, c1f: $r.c1f, c2f: $r.c2f);
        // d = tk * 2^-32 + 1 = 1 + t, the estimate y of its reciprocal, and the Newton step's factor 2 - d * y, which
        // takes d's LReg.
        tti!(SfpMad { a: $r.i, b: $r.k, c: LREG_ONE, dest: $r.d, mode: MAD_NONE });
        tti!(SfpARecip { src: $r.d, dest: $r.y, mode: RecipMode::Recip });
        tti!(SfpMad { a: $r.d, b: $r.y, c: LREG_PRGM0, dest: $r.d, mode: MAD_NEGATE_A });
        // Where x < 0 (SFPGT: 0 > x), the numerator is x * t: x * tk, then the scale off. The 2^-32 the C++ has
        // in a variable is SFPMULI's immediate here, its LReg being d's by now.
        tti!(SfpGt { imm: 0, src: $r.x, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpMul { a: $r.x, b: $r.i, c: LREG_ZERO, dest: $r.x, mode: MAD_NONE });
        tti!(SfpMulI { imm: BF16_UNSCALE, dest: $r.x, mode: MAD_NONE });
        tti!(ALL_LANES);
        // (numerator * y) * the factor.
        tti!(SfpMul { a: $r.x, b: $r.y, c: LREG_ZERO, dest: $r.x, mode: MAD_NONE });
        tti!(SfpMul { a: $r.x, b: $r.d, c: LREG_ZERO, dest: $r.x, mode: MAD_NONE });
    };
}

/// One vector of calculate_silu's loop with a 16-bit Dst: the result is rounded to the nearest BF16 for the store,
/// which truncates.
macro_rules! bf16_vector {
    ($r:ident) => {
        tti!(dst_load($r.x, 0));
        sfpu_silu_bf16!($r);
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: $r.x,
            dest: $r.x,
            mode: STOCH_FP32_TO_BF16
        });
        tti!(dst_store($r.x, 0));
        tti!(NEXT_VECTOR);
    };
}

/// `iterations` vectors, Dst 16-bit. The C++ kernel's launches on record are of 32 vectors and of 8; other counts
/// are taken to follow the same two patterns.
fn calculate_bf16(iterations: u32) {
    if iterations > UNROLL {
        bf16_constants!(BF16_LOOP);
        for _ in 0..iterations {
            bf16_vector!(BF16_LOOP);
        }
    } else if iterations > 0 {
        bf16_constants!(BF16_UNROLLED);
        for _ in 1..iterations {
            bf16_vector!(BF16_UNROLLED);
        }
        bf16_vector!(BF16_UNROLLED_LAST);
    }
}

// The 32-bit Dst arm --------------------------------------------------------------------------------------------------

/// The LRegs of the fp32 arm's values.
struct Fp32Regs {
    /// -ln 2 in two parts and the polynomial's second coefficient, loaded once, before the vectors.
    neg_ln2_hi: u32,
    neg_ln2_lo: u32,
    p1: u32,
    /// The vector; where it is negative, then `x * t`; the result.
    x: u32,
    /// `-|x|`, held above the clamp.
    na: u32,
    /// The clamp's bound, then the polynomial as it is evaluated.
    r: u32,
    /// `-|x| / ln 2`, rounded to an integer in place, then that integer's magnitude.
    j: u32,
    /// The integer as a float; as a two's-complement integer; the scaled exponent; the power of two it stands for;
    /// and last the first Newton step's `d * y - 2`.
    jf: u32,
    /// The two stages of the reduced argument.
    f0: u32,
    f: u32,
    /// The polynomial's later coefficients, then the unscaled power of two.
    k: u32,
    /// The polynomial's value, then `tk`.
    r2: u32,
    /// `1 + t`, then the second Newton step's `2 - d * y`.
    d: u32,
    /// The reciprocal's estimate, and the reciprocal after each step.
    y: u32,
    y1: u32,
}

/// More than `UNROLL` vectors: every vector of the loop.
const FP32_LOOP: Fp32Regs = Fp32Regs {
    neg_ln2_hi: 7,
    neg_ln2_lo: 6,
    p1: 5,
    x: 1,
    na: 4,
    r: 0,
    j: 2,
    jf: 3,
    f0: 4,
    f: 4,
    k: 2,
    r2: 0,
    d: 2,
    y: 4,
    y1: 3,
};

/// No more than `UNROLL` vectors: all but the last.
const FP32_UNROLLED: Fp32Regs = Fp32Regs {
    neg_ln2_hi: 5,
    neg_ln2_lo: 0,
    p1: 4,
    x: 2,
    na: 7,
    r: 1,
    j: 3,
    jf: 6,
    f0: 7,
    f: 7,
    k: 3,
    r2: 1,
    d: 3,
    y: 7,
    y1: 6,
};

/// The last of them: the three constants' LRegs are taken over as each has been read.
const FP32_UNROLLED_LAST: Fp32Regs =
    Fp32Regs { j: 6, jf: 3, f0: 5, f: 0, k: 4, r2: 0, d: 1, y: 4, y1: 0, ..FP32_UNROLLED };

/// The three constants calculate_silu keeps in LRegs over its vectors when Dst is 32-bit (its `HoistedIf`
/// declarations), into the LRegs of `$r`, an `Fp32Regs`.
macro_rules! fp32_constants {
    ($r:ident) => {
        tti!(load_low($r.neg_ln2_hi, EXP_FP32_NEG_LN2_HI));
        tti!(load_high($r.neg_ln2_hi, EXP_FP32_NEG_LN2_HI));
        tti!(load_low($r.neg_ln2_lo, EXP_FP32_NEG_LN2_LO));
        tti!(load_high($r.neg_ln2_lo, EXP_FP32_NEG_LN2_LO));
        tti!(load_low($r.p1, EXP_FP32_P1));
        tti!(load_high($r.p1, EXP_FP32_P1));
    };
}

/// The SiLU of the vector in `$r.x`, in place, through the LRegs of `$r`, an `Fp32Regs` (_sfpu_silu_fp32_). The
/// order is the C++ source's, which places the work on the exponent between the multiply-adds of the polynomial.
macro_rules! sfpu_silu_fp32 {
    ($r:ident) => {
        // nc = max(-|x|, -122): SFPSWAP leaves the maximum in `a`.
        tti!(SfpSetSgn { imm: 1, src: $r.x, dest: $r.na, mode: SETSGN_IMM });
        tti!(SfpLoadI { lreg: $r.r, format: ImmFormat::Bf16, imm: FP32_CLAMP });
        tti!(SfpSwap { a: $r.na, b: $r.r, mode: SWAP_MIN_MAX });
        // j = nc / ln 2, rounded to an integer in place (sign-magnitude), and that integer as a float. Between them
        // the polynomial's first coefficient, exact as FP16, goes where the clamp's bound was.
        tti!(SfpMul { a: LREG_PRGM1, b: $r.na, c: LREG_ZERO, dest: $r.j, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: $r.r, format: ImmFormat::Fp16, imm: EXP_FP32_P0_FP16 });
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: $r.j,
            dest: $r.j,
            mode: STOCH_FP32_TO_SMAG16
        });
        tti!(SfpCast { src: $r.j, dest: $r.jf, mode: SFPCAST_SM32_TO_FP32_RNE });
        // f = nc - j ln 2, ln 2 in two parts. Between and after them, j from sign-magnitude to two's complement:
        // SFPABS negates a negative one, and the sign of the float over that makes it the integer.
        tti!(SfpMad { a: $r.jf, b: $r.neg_ln2_hi, c: $r.na, dest: $r.f0, mode: MAD_NONE });
        tti!(SfpAbs { imm: 0, src: $r.j, dest: $r.j, mode: SFPABS_INT });
        tti!(SfpMad { a: $r.jf, b: $r.neg_ln2_lo, c: $r.f0, dest: $r.f, mode: MAD_NONE });
        tti!(SfpSetSgn { imm: 0, src: $r.j, dest: $r.jf, mode: SETSGN_FROM_DEST });
        // e = j + 49 + 127, the exponent field of 2^(j + 49).
        tti!(SfpIAdd { imm: FP32_SCALED_BIAS, src: $r.jf, dest: $r.jf, mode: IADD_IMM | IADD_CC_NONE });
        // r = exp(f) by Horner's rule.
        tti!(SfpMad { a: $r.r, b: $r.f, c: $r.p1, dest: $r.r, mode: MAD_NONE });
        tti!(load_low($r.k, EXP_FP32_C2));
        tti!(load_high($r.k, EXP_FP32_C2));
        tti!(SfpMad { a: $r.r, b: $r.f, c: $r.k, dest: $r.r, mode: MAD_NONE });
        tti!(load_low($r.k, EXP_FP32_C3));
        tti!(load_high($r.k, EXP_FP32_C3));
        tti!(SfpMad { a: $r.r, b: $r.f, c: $r.k, dest: $r.r, mode: MAD_NONE });
        tti!(load_low($r.k, EXP_FP32_C4));
        tti!(load_high($r.k, EXP_FP32_C4));
        tti!(SfpMad { a: $r.r, b: $r.f, c: $r.k, dest: $r.r, mode: MAD_NONE });
        // Between the last steps: p = 2^(j + 49), which is 1.0 with e as its exponent (SFPSETEXP reads the exponent
        // from its destination), and q = p * 2^-49 = 2^j, in the LReg the coefficients were in.
        tti!(SfpSetExp { imm: 0, src: LREG_ONE, dest: $r.jf, mode: SETEXP_NONE });
        tti!(SfpMad { a: $r.r, b: $r.f, c: LREG_ONE, dest: $r.r, mode: MAD_NONE });
        tti!(SfpMov { src: $r.jf, dest: $r.k, mode: MOV_ALL_LANES });
        tti!(SfpMulI { imm: FP32_UNSCALE, dest: $r.k, mode: MAD_NONE });
        tti!(SfpMad { a: $r.r, b: $r.f, c: LREG_ONE, dest: $r.r2, mode: MAD_NONE });
        // d = r * q + 1 = 1 + t, and tk = r * p.
        tti!(SfpMad { a: $r.r2, b: $r.k, c: LREG_ONE, dest: $r.d, mode: MAD_NONE });
        tti!(SfpMul { a: $r.r2, b: $r.jf, c: LREG_ZERO, dest: $r.r2, mode: MAD_NONE });
        // The estimate y of 1 / d, and c = d * y - 2 for the first Newton step.
        tti!(SfpARecip { src: $r.d, dest: $r.y, mode: RecipMode::Recip });
        tti!(SfpMad { a: $r.d, b: $r.y, c: LREG_PRGM0, dest: $r.jf, mode: MAD_NEGATE_C });
        // Where x < 0 (SFPGT: 0 > x), the numerator is x * t: x * tk, then the scale off.
        tti!(SfpGt { imm: 0, src: $r.x, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpMul { a: $r.x, b: $r.r2, c: LREG_ZERO, dest: $r.x, mode: MAD_NONE });
        tti!(SfpMulI { imm: FP32_UNSCALE, dest: $r.x, mode: MAD_NONE });
        tti!(ALL_LANES);
        // y = y * -c. The second step's two negations are folded by the compiler into one: 2 - d * y takes d's
        // LReg, and y = y * that.
        tti!(SfpMul { a: $r.jf, b: $r.y, c: LREG_ZERO, dest: $r.y1, mode: MAD_NEGATE_A });
        tti!(SfpMad { a: $r.d, b: $r.y1, c: LREG_PRGM0, dest: $r.d, mode: MAD_NEGATE_A });
        tti!(SfpMul { a: $r.y1, b: $r.d, c: LREG_ZERO, dest: $r.y1, mode: MAD_NONE });
        // numerator * y.
        tti!(SfpMul { a: $r.x, b: $r.y1, c: LREG_ZERO, dest: $r.x, mode: MAD_NONE });
    };
}

/// One vector of calculate_silu's loop with a 32-bit Dst.
macro_rules! fp32_vector {
    ($r:ident) => {
        tti!(dst_load($r.x, 0));
        sfpu_silu_fp32!($r);
        tti!(dst_store($r.x, 0));
        tti!(NEXT_VECTOR);
    };
}

/// `iterations` vectors, Dst 32-bit, on the same two patterns.
fn calculate_fp32(iterations: u32) {
    if iterations > UNROLL {
        fp32_constants!(FP32_LOOP);
        for _ in 0..iterations {
            fp32_vector!(FP32_LOOP);
        }
    } else if iterations > 0 {
        fp32_constants!(FP32_UNROLLED);
        for _ in 1..iterations {
            fp32_vector!(FP32_UNROLLED);
        }
        fp32_vector!(FP32_UNROLLED_LAST);
    }
}

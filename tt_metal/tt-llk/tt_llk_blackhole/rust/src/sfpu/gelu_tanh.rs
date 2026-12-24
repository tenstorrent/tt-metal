// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! GELU by its tanh form on a float tile, `0.5 * x * (1 + tanh(z))` with `z = sqrt(2/pi) * (x + 0.044715 * x^3)`:
//! calculate_gelu_tanh and gelu_tanh_init of ckernel_sfpu_gelu.h, and the kernel the first hands a 16-bit Dst to,
//! calculate_gelu_tanh_bf16 of ckernel_sfpu_gelu_tanh_bf16.h.
//!
//! With a 32-bit Dst the formula is evaluated as written, on the FP32 tanh of ckernel_sfpu_tanh.h. That header has
//! no file here yet: `tanh_init_fp32` and `tanh_fp32_accurate` below are copies of what this operation calls in it,
//! to merge with its port.
use super::*;
use crate::llk::kernels::math_common;

const BF16_HALF: u32 = 0x3f00; // 0.5
const BF16_NEG_HALF: u32 = 0xbf00; // -0.5
const BF16_NEG_TWO: u32 = 0xc000; // -2.0
const BF16_NEG_ZERO: u32 = 0x8000; // -0.0

/// An SFPIADD's 12-bit immediate for `value`.
const fn imm12(value: i32) -> u32 {
    (value as u32) & 0xfff
}

/// The row counters to zero and, for a 32-bit Dst, the init of the tanh its calculation calls (gelu_tanh_init). The
/// BF16 kernel reads no state of its own. Follows the frame's `init`.
pub fn init(is_fp32_dest_acc_en: bool) {
    math_common::reset_counters();
    if is_fp32_dest_acc_en {
        tanh_init_fp32();
    }
}

// calculate_gelu_tanh's constants.
const GELU_TANH_K: u32 = 0x3d37_2713; // 0.044715
const SQRT_2_OVER_PI: u32 = 0x3f4c_422a; // 0.7978845608028654

/// `iterations` vectors to `0.5 * x * (1 + tanh(z))` (calculate_gelu_tanh): the fitted BF16 kernel with a 16-bit
/// Dst, the formula in FP32 with a 32-bit one.
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool) {
    if !is_fp32_dest_acc_en {
        calculate_bf16(iterations);
        return;
    }
    for _ in 0..iterations {
        tti!(dst_load(1, 0));
        // p = x^2 * GELU_TANH_K + 1.
        tti!(SfpMul { a: 1, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::UInt16, imm: GELU_TANH_K & 0xffff });
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::High16, imm: GELU_TANH_K >> 16 });
        tti!(SfpMad { a: 0, b: 2, c: LREG_ONE, dest: 0, mode: MAD_NONE });
        // z = x * p * SQRT_2_OVER_PI.
        tti!(SfpMul { a: 1, b: 0, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::UInt16, imm: SQRT_2_OVER_PI & 0xffff });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::High16, imm: SQRT_2_OVER_PI >> 16 });
        tti!(SfpMul { a: 1, b: 0, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        // LReg 1 to tanh(z).
        tanh_fp32_accurate();
        // x again from Dst, as the C++ reloads it rather than hold it across the tanh, halved; then
        // half_x * tanh(z) + half_x.
        tti!(dst_load(0, 0));
        tti!(SfpMulI { imm: BF16_HALF, dest: 0, mode: MAD_NONE });
        tti!(SfpMad { a: 0, b: 1, c: 0, dest: 0, mode: MAD_NONE });
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

// The BF16 kernel (ckernel_sfpu_gelu_tanh_bf16.h) ---------------------------------------------------------------------
//
// `1 + tanh(z)` is `2 / (1 + w)` with `w = e^(-2z)`, so with `w = e^(-2|z|)` the result is `x / (1 + w)` at and above
// zero and `x * w / (1 + w)` below it.

/// `-2|z| * log2(e)`, the exponent of `w` as a power of two, is `|x| * g` with `g = x^2 * G_SLOPE + G_OFFSET`.
const G_SLOPE: u32 = 0xbdd2_d3e8; // -0.10294324159622192
const G_OFFSET: u32 = 0xc013_5761; // -2.302208185195923
/// The exponent bias, as a BF16.
const BF16_EXPONENT_BIAS: u32 = 0x42fe; // 127.0
/// The fit of `2^fraction` on the fraction's 23 bits `f` as an integer:
/// `((W_CUBE * f + W_QUAD) * f + W_LIN) * f + 1`.
const W_CUBE: u32 = 0x1b1d_d09c; // 1.305414094153441e-22
const W_QUAD: u32 = 0x2769_1bec; // 3.235038207097512e-15
const W_LIN: u32 = 0x33b1_f393; // 8.286510677635306e-08

/// LReg 0 rounded to the nearest BF16 (sfpi's `convert<vFloat16b>` with `RoundMode::Nearest`).
const ROUND_TO_BF16: SfpStochRnd =
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: 0, dest: 0, mode: STOCH_FP32_TO_BF16 };

/// LReg `$y` takes the reciprocal of LReg `$a`, a positive normal float: SFPARECIP's estimate `y`, and one Newton
/// step on it, `y * (2 - a * y)` (_gelu_tanh_reciprocal_). LReg `$a` and `$c` are used on the way.
macro_rules! reciprocal {
    ($a:expr, $y:expr, $c:expr) => {
        tti!(SfpARecip { src: $a, dest: $y, mode: RecipMode::Recip });
        // The C++'s `t = a * y - 2` and the `-t` of its next line in one instruction: the product negated, and the
        // addend of -2 as well.
        tti!(SfpLoadI { lreg: $c, format: ImmFormat::Bf16, imm: BF16_NEG_TWO });
        tti!(SfpMad { a: $a, b: $y, c: $c, dest: $a, mode: MAD_NEGATE_A | MAD_NEGATE_C });
        // The C++'s `- 0.0f`, as an addend of -0.0.
        tti!(SfpLoadI { lreg: $c, format: ImmFormat::Bf16, imm: BF16_NEG_ZERO });
        tti!(SfpMad { a: $y, b: $a, c: $c, dest: $y, mode: MAD_NONE });
    };
}

/// `iterations` vectors to the GELU, rounded to BF16 (calculate_gelu_tanh_bf16).
fn calculate_bf16(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // |x|, and g from x^2.
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 2, mode: SETSGN_IMM });
        tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::UInt16, imm: G_SLOPE & 0xffff });
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::High16, imm: G_SLOPE >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::UInt16, imm: G_OFFSET & 0xffff });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: G_OFFSET >> 16 });
        tti!(SfpMad { a: 1, b: 3, c: 4, dest: 1, mode: MAD_NONE });
        // w's biased exponent as a float: w_c = |x| * g + 127.
        tti!(SfpLoadI { lreg: 3, format: ImmFormat::Bf16, imm: BF16_EXPONENT_BIAS });
        tti!(SfpMad { a: 2, b: 1, c: 3, dest: 2, mode: MAD_NONE });
        // w_z = max(w_c, 0.5) (SFPSWAP: `a` takes the maximum). Below one it gives an exponent field of zero: w
        // underflows.
        tti!(SfpLoadI { lreg: 1, format: ImmFormat::Bf16, imm: BF16_HALF });
        tti!(SfpSwap { a: 2, b: 1, mode: SWAP_MIN_MAX });
        // w = 2^(w_z - 127) by the exponent ALU. w_z's mantissa shifted left by its exponent is w_z in fixed point,
        // and read as a float (w_y, LReg 1) it has w_z's whole part as its exponent field and the fraction as its
        // mantissa.
        tti!(SfpExMan { imm: 0, src: 2, dest: 1, mode: SFPEXMAN_PAD8 });
        tti!(SfpExExp { imm: 0, src: 2, dest: 2, mode: SFPEXEXP_DEBIAS });
        tti!(SfpShft { imm: 0, src: 2, dest: 1, mode: SFPSHFT_NONE });
        // The fraction: w_y's mantissa as an integer, then as a float.
        tti!(SfpExMan { imm: 0, src: 1, dest: 3, mode: SFPEXMAN_PAD9 });
        tti!(SfpCast { src: 3, dest: 3, mode: SFPCAST_SM32_TO_FP32_RNE });
        // 2^fraction, by Horner in LReg 2.
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::UInt16, imm: W_CUBE & 0xffff });
        tti!(SfpLoadI { lreg: 2, format: ImmFormat::High16, imm: W_CUBE >> 16 });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::UInt16, imm: W_QUAD & 0xffff });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: W_QUAD >> 16 });
        tti!(SfpMad { a: 2, b: 3, c: 4, dest: 2, mode: MAD_NONE });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::UInt16, imm: W_LIN & 0xffff });
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::High16, imm: W_LIN >> 16 });
        tti!(SfpMad { a: 2, b: 3, c: 4, dest: 2, mode: MAD_NONE });
        tti!(SfpMad { a: 2, b: 3, c: LREG_ONE, dest: 2, mode: MAD_NONE });
        // It takes w_y's exponent field as its exponent. SFPSETEXP reads that from `dest`'s low bits: the field goes
        // there first.
        tti!(SfpExExp { imm: 0, src: 1, dest: 1, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpSetExp { imm: 0, src: 2, dest: 1, mode: SETEXP_NONE });
        // The numerator: x, and x * w in the lanes where 0 > x.
        tti!(SfpGt { imm: 0, src: 0, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpMul { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(ALL_LANES);
        // The denominator, w + 1.
        tti!(SfpAdd { a: LREG_ONE, b: 1, c: LREG_ONE, dest: 1, mode: MAD_NONE });
        reciprocal!(1, 2, 3);
        // The quotient, as a multiply-add with zero: every input's NaN reaches the product through it.
        tti!(SfpMad { a: 0, b: 2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(ROUND_TO_BF16);
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

// Copies from ckernel_sfpu_tanh.h -------------------------------------------------------------------------------------

/// What `tanh_fp32_accurate` reads from the programmable LRegs.
const TWO_LOG2_E: u32 = 0x4038_aa3b; // 2 * 1.442695 = 2 / ln(2)
const NEG_LN_2: u32 = 0xbf31_7218; // -0.6931471805599453
const EXPM1_C1: u32 = 0x3e2a_aaae; // 1.666667163e-1
/// The other coefficients of its fit of expm1, highest first: a BF16, two FP16s and an FP32.
const BF16_EXPM1_C5: u32 = 0x394f; // 1.974105835e-04
const FP16_EXPM1_C4: u32 = 0x15b5; // 1.393318176e-3
const FP16_EXPM1_C3: u32 = 0x2044; // 8.331298828e-3
const EXPM1_C2: u32 = 0x3d2a_aacf; // 4.166680202e-2

/// The row counters to zero, and the constants `tanh_fp32_accurate` reads from the programmable LRegs (a copy of
/// tanh_init, as `tanh_init<false, true>`: the accurate tanh with a 32-bit Dst).
fn tanh_init_fp32() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, TWO_LOG2_E);
    set_prgm_float(LREG_PRGM1, NEG_LN_2);
    set_prgm_float(LREG_PRGM2, EXPM1_C1);
}

/// LReg 1 from `x` to `tanh(x)` in FP32 (a copy of _sfpu_tanh_fp32_accurate_, with the LRegs it compiles to inside
/// calculate_gelu_tanh): with `t = expm1(2|x|) / 2`, the sign of `x` on `t / (t + 1)`. LReg 0 and 2 to 6 are used on
/// the way.
#[inline(always)]
fn tanh_fp32_accurate() {
    // j = x * 2 / ln(2) and a = x + x.
    tti!(SfpMul { a: 1, b: LREG_PRGM0, c: LREG_ZERO, dest: 2, mode: MAD_NONE });
    tti!(SfpAdd { a: LREG_ONE, b: 1, c: 1, dest: 3, mode: MAD_NONE });
    // i = round(|j|), at most 255 (LReg 2), and the same as a float, j again (LReg 4).
    tti!(SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: 2, dest: 2, mode: STOCH_FP32_TO_UINT8 });
    tti!(SfpCast { src: 2, dest: 4, mode: SFPCAST_SM32_TO_FP32_RNE });
    // f = |a| - j * ln(2): 2|x| is i * ln(2) + f.
    tti!(SfpSetSgn { imm: 0, src: 3, dest: 3, mode: SETSGN_IMM });
    tti!(SfpMad { a: 4, b: LREG_PRGM1, c: 3, dest: 4, mode: MAD_NONE });
    // expm1(f) = r * f^2 + f, r by Horner in LReg 0 down to its constant term of 0.5.
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: BF16_EXPM1_C5 });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: FP16_EXPM1_C4 });
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::Fp16, imm: FP16_EXPM1_C3 });
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::UInt16, imm: EXPM1_C2 & 0xffff });
    tti!(SfpLoadI { lreg: 5, format: ImmFormat::High16, imm: EXPM1_C2 >> 16 });
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    // s = f * f, between two steps of the chain as the C++ has it.
    tti!(SfpMul { a: 4, b: 4, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
    tti!(SfpMad { a: 0, b: 4, c: LREG_PRGM2, dest: 0, mode: MAD_NONE });
    tti!(SfpLoadI { lreg: 6, format: ImmFormat::Bf16, imm: BF16_HALF });
    tti!(SfpMad { a: 0, b: 4, c: 6, dest: 0, mode: MAD_NONE });
    // e = i + 126, the biased exponent of 2^(i - 1). It takes the 0.5's LReg: the C++ reads that again below (`w`),
    // and the compiler has folded the read into an immediate.
    tti!(SfpIAdd { imm: 126, src: 2, dest: 6, mode: IADD_IMM | IADD_CC_NONE });
    tti!(SfpMad { a: 0, b: 5, c: 4, dest: 0, mode: MAD_NONE });
    // scale = 2^(i - 1): zero with e as its exponent. SFPSETEXP reads the exponent from `dest`: a copy of e goes
    // there first.
    tti!(SfpMov { src: 6, dest: 4, mode: MOV_ALL_LANES });
    tti!(SfpSetExp { imm: 0, src: LREG_ZERO, dest: 4, mode: SETEXP_NONE });
    // bias0 = scale - 0.5.
    tti!(SfpMov { src: 4, dest: 5, mode: MOV_ALL_LANES });
    tti!(SfpAddI { imm: BF16_NEG_HALF, dest: 5, mode: MAD_NONE });
    // a's bits less one: an infinity becomes finite, a NaN stays one or becomes an infinity.
    tti!(SfpIAdd { imm: imm12(-1), src: 3, dest: 3, mode: IADD_IMM | IADD_CC_NONE });
    // x0 = expm1(f) * scale + bias0, which is t.
    tti!(SfpMad { a: 0, b: 4, c: 5, dest: 0, mode: MAD_NONE });
    // y = a * 0 + 1: the saturated result, one, and NaN for a NaN (LReg 3).
    tti!(SfpMad { a: 3, b: LREG_ZERO, c: LREG_ONE, dest: 3, mode: MAD_NONE });
    // x1 = x0 + 1.
    tti!(SfpAdd { a: LREG_ONE, b: 0, c: LREG_ONE, dest: 4, mode: MAD_NONE });
    // Where i < 61 (from there on the quotient rounds to one): x0 / x1, by SFPARECIP's estimate of 1 / x1 and a
    // correction of it, then a correction of the quotient y0.
    tti!(SfpIAdd { imm: imm12(-61), src: 2, dest: 2, mode: IADD_IMM });
    tti!(SfpARecip { src: 4, dest: 2, mode: RecipMode::Recip });
    tti!(SfpMad { a: 4, b: 2, c: LREG_ONE, dest: 5, mode: MAD_NEGATE_A });
    // y = x, which is what tanh(x) rounds to for a tiny x.
    tti!(SfpMov { src: 1, dest: 3, mode: MOV_NONE });
    tti!(SfpMad { a: 2, b: 5, c: 2, dest: 2, mode: MAD_NONE });
    tti!(SfpMul { a: 0, b: 2, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
    tti!(SfpExExp { imm: 0, src: 1, dest: 6, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpMad { a: 4, b: 5, c: 0, dest: 0, mode: MAD_NEGATE_A });
    // Of those lanes, where x's biased exponent is at least 115 (|x| >= 2^-12): y = t * rcp + y0, the quotient.
    tti!(SfpIAdd { imm: imm12(-115), src: 6, dest: 6, mode: IADD_IMM | IADD_CC_GTE0 });
    tti!(SfpMad { a: 0, b: 2, c: 5, dest: 3, mode: MAD_NONE });
    tti!(ALL_LANES);
    // y with x's sign (SFPSETSGN takes the sign from `dest`).
    tti!(SfpSetSgn { imm: 0, src: 3, dest: 1, mode: SETSGN_FROM_DEST });
}

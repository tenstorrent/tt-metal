// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! QuickGELU of a float tile, `x * sigmoid(1.702 x)`, fitted on BF16 inputs (ckernel_sfpu_quick_gelu.h).
//!
//! With `w = e^(-1.702 |x|)` the result is `x / (1 + w)` at and above zero and `x * w / (1 + w)` below it. The kernel
//! holds `w` scaled by 2^32, which keeps it a normal float further out, and takes the scale off with the third
//! programmable constant.
use super::*;
use crate::llk::kernels::math_common;

/// `-1.702 * log2(e)`: times `|x|`, the exponent of `w` as a power of two.
const W_SLOPE: u32 = 0xc01d_265f; // -2.4554669857025146
/// What that exponent starts from, as a BF16: the exponent bias and the scale's 32 (127 + QUICK_GELU_SHIFT).
const BF16_W_BIAS: u32 = 0x431f; // 159.0
/// The fit of `2^fraction` on the fraction's 23 bits `f` as an integer: `(W_QUAD * f + W_LIN) * f + 1`.
const W_QUAD: u32 = 0x27a8_d9e6; // 4.686561299357527e-15
const W_LIN: u32 = 0x33aa_814c; // 7.939760848785227e-08
/// The scale off again (QUICK_GELU_INV_SCALE).
const INV_SCALE: u32 = 0x2f80_0000; // 2^-32

const BF16_HALF: u32 = 0x3f00; // 0.5
const BF16_NEG_TWO: u32 = 0xc000; // -2.0
const BF16_NEG_ZERO: u32 = 0x8000; // -0.0

/// LReg 0 rounded to the nearest BF16 (sfpi's `convert<vFloat16b>` with `RoundMode::Nearest`).
const ROUND_TO_BF16: SfpStochRnd =
    SfpStochRnd { rounding: Rounding::Nearest, imm: 0, b: LREG_ZERO, src: 0, dest: 0, mode: STOCH_FP32_TO_BF16 };

/// The row counters to zero, and the three constants the calculation reads from the programmable LRegs: `W_SLOPE`,
/// `W_QUAD` and `INV_SCALE` (quick_gelu_init). Follows the frame's `init`.
pub fn init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, W_SLOPE);
    set_prgm_float(LREG_PRGM1, W_QUAD);
    set_prgm_float(LREG_PRGM2, INV_SCALE);
}

/// LReg 1 from `w_z`, the biased exponent of `w` as a float of at least 0.5, to `w = 2^(w_z - 127)`, by the exponent
/// ALU. `w_z`'s mantissa shifted left by its exponent is `w_z` in fixed point, and read as a float (`w_y`) it has
/// `w_z`'s whole part as its exponent field and the fraction as its mantissa. The polynomial in that mantissa is
/// `2^fraction`, and takes `w_y`'s exponent field as its exponent. Below one, `w_z` gives an exponent field of zero:
/// `w` underflows.
///
/// The compiler holds `w_y` in LReg `$y`, the fraction in `$f` and the polynomial's two steps in `$p` and `$q`: its
/// choice differs between the two Dst formats. LReg 2 holds `W_LIN`.
macro_rules! pow2 {
    ($y:expr, $f:expr, $p:expr, $q:expr) => {
        tti!(SfpExMan { imm: 0, src: 1, dest: $y, mode: SFPEXMAN_PAD8 });
        tti!(SfpExExp { imm: 0, src: 1, dest: 1, mode: SFPEXEXP_DEBIAS });
        tti!(SfpShft { imm: 0, src: 1, dest: $y, mode: SFPSHFT_NONE });
        // The fraction: w_y's mantissa as an integer, then as a float.
        tti!(SfpExMan { imm: 0, src: $y, dest: $f, mode: SFPEXMAN_PAD9 });
        tti!(SfpCast { src: $f, dest: $f, mode: SFPCAST_SM32_TO_FP32_RNE });
        tti!(SfpMad { a: $f, b: LREG_PRGM1, c: 2, dest: $p, mode: MAD_NONE });
        tti!(SfpMad { a: $p, b: $f, c: LREG_ONE, dest: $q, mode: MAD_NONE });
        // SFPSETEXP takes the exponent from `dest`'s low bits: w_y's exponent field goes there first.
        tti!(SfpExExp { imm: 0, src: $y, dest: 1, mode: SFPEXEXP_NODEBIAS });
        tti!(SfpSetExp { imm: 0, src: $q, dest: 1, mode: SETEXP_NONE });
    };
}

/// LReg `$y` takes the reciprocal of LReg `$a`, a positive normal float: SFPARECIP's estimate `y`, and one Newton
/// step on it, `y * (2 - a * y)` (_quick_gelu_reciprocal_). LReg `$a` and `$c` are used on the way.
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

/// `iterations` vectors to `x * sigmoid(1.702 x)` (calculate_quick_gelu); with a 16-bit Dst the result is rounded to
/// BF16 first. The C++ kernel's `APPROXIMATION_MODE` changes nothing in it.
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool) {
    // w_bias and w_lin, in LReg 3 and 2 for every vector.
    tti!(SfpLoadI { lreg: 3, format: ImmFormat::Bf16, imm: BF16_W_BIAS });
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::UInt16, imm: W_LIN & 0xffff });
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::High16, imm: W_LIN >> 16 });
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // w's biased exponent as a float: w_c = |x| * W_SLOPE + w_bias.
        tti!(SfpSetSgn { imm: 0, src: 0, dest: 1, mode: SETSGN_IMM });
        tti!(SfpMad { a: 1, b: LREG_PRGM0, c: 3, dest: 1, mode: MAD_NONE });
        // w_z = max(w_c, 0.5) (SFPSWAP: `a` takes the maximum).
        tti!(SfpLoadI { lreg: 4, format: ImmFormat::Bf16, imm: BF16_HALF });
        tti!(SfpSwap { a: 1, b: 4, mode: SWAP_MIN_MAX });
        if is_fp32_dest_acc_en {
            pow2!(5, 4, 1, 4);
        } else {
            pow2!(4, 1, 5, 5);
        }
        // The denominator, w1 = w * INV_SCALE + 1.
        tti!(SfpMad { a: 1, b: LREG_PRGM2, c: LREG_ONE, dest: 4, mode: MAD_NONE });
        // The numerator: x, and x * w * INV_SCALE in the lanes where 0 > x.
        tti!(SfpGt { imm: 0, src: 0, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpMul { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(SfpMul { a: 0, b: LREG_PRGM2, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        tti!(ALL_LANES);
        reciprocal!(4, 1, 5);
        // The quotient, as a multiply-add with zero: every input's NaN reaches the product through it.
        tti!(SfpMad { a: 0, b: 1, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        if !is_fp32_dest_acc_en {
            tti!(ROUND_TO_BF16);
        }
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

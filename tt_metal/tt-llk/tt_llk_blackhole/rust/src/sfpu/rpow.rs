// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! A scalar base to the power of a float tile (ckernel_sfpu_rpow.h): `rpow(tile, base) = base ** tile`.
//!
//! The C++ kernel is the binary power's per-vector function with the scalar as its base, behind the binary power's
//! init. Those are of ckernel_sfpu_binary_pow.h and are ported here, for this kernel alone, until that header has a
//! file of its own: `init` (sfpu_binary_pow_init), `binary_power_21f` and `binary_power_f32`. What they share with
//! the unary power (the exp_21f algorithm of a 16-bit Dst, the double-float core of a 32-bit one) is in
//! unary_power.rs.
use super::unary_power::{
    INFINITY_BF16, LOW_THRESHOLD, NAN_BF16, NEG_255, PowDf, exp_21f, load_run_time_float, lowest_bit_to_sign, pow_z_df,
    pow2_df, to_bf16_nearest, to_sm16_nearest,
};
use super::*;
use crate::llk::kernels::math_common;

/// sfpu_binary_pow_init's 1 / ln(2): the float nearest 1.442695.
const LOG2_E: u32 = 0x3fb8_aa3b;

/// The row counters to zero, and the constants the 16-bit kernel reads from the programmable LRegs: 1 / ln(2) and
/// -127 (sfpu_binary_pow_init of ckernel_sfpu_binary_pow.h). Follows the frame's `init`.
pub fn init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, LOG2_E);
    set_prgm_float(LREG_PRGM1, LOW_THRESHOLD);
}

/// In `iterations` vectors, every value `v` becomes `base ** v`; `base` is an FP32 bit pattern (calculate_rpow).
///
/// How the base is loaded follows the compiled C++ test. Its 32-bit kernel is a function that takes the base at run
/// time: two SFPLOADI, whatever the value. Its 16-bit kernel is inlined where the base is a constant, and the
/// compiler loads that the way it loads any constant (`load_float`), 2.0 in one SFPLOADI. A base that is exact as
/// FP16 but not as BF16, the compiler loads in one SFPLOADI and `load_float` in two; and for 0, 1, -1 and 0.8373
/// it reads the constant LReg where the base is used and numbers the other LRegs differently, which this does not
/// follow.
///
/// The compiled loop is unrolled eight times, which shows in the 16-bit kernel alone: it does eight vectors a round,
/// behind the vectors that do not fill a round, and the last vector of each of those stretches has one LReg numbered
/// differently (`binary_power_21f`). A call of eight vectors or fewer the compiler unrolls whole, with LRegs
/// numbered another way from vector to vector: that is not followed here.
#[inline(never)]
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool, base: u32) {
    if is_fp32_dest_acc_en {
        load_run_time_float(BASE_FP32, base);
        for _ in 0..iterations {
            tti!(dst_load(POW_FP32, 0));
            binary_power_f32();
            tti!(dst_store(0, 0));
            tti!(NEXT_VECTOR);
        }
    } else {
        load_float(BASE_BF16, base);
        for vectors_left in (0..iterations).rev() {
            tti!(dst_load(POW_BF16, 0));
            if vectors_left & 7 == 0 {
                binary_power_21f::<4>();
            } else {
                binary_power_21f::<6>();
            }
            tti!(dst_store(0, 0));
            tti!(NEXT_VECTOR);
        }
    }
}

// The 16-bit kernel has the base in LReg 2 for the whole call and a vector's exponent in LReg 1, as `exp_21f` takes
// them, and the base's absolute value in LReg 3. The 32-bit kernel has the first two the other way round.
const POW_BF16: u32 = 1;
const BASE_BF16: u32 = 2;
const ABS_BASE_BF16: u32 = 3;
const BASE_FP32: u32 = 1;
const POW_FP32: u32 = 2;

/// LReg 0 takes `base ** pow` rounded to BF16 (_sfpu_binary_power_21f_ of ckernel_sfpu_binary_pow.h, for a 16-bit
/// Dst). `T` is the LReg of the temporary in the test for a whole-number exponent: LReg 6, and LReg 4 in the
/// vectors `calculate` picks.
fn binary_power_21f<const T: u32>() {
    // |base|, as the base with its sign cleared.
    tti!(SfpSetSgn { imm: 0, src: BASE_BF16, dest: ABS_BASE_BF16, mode: SETSGN_IMM });
    // y, in LReg 4.
    exp_21f();
    // pow_int = pow rounded to a 16-bit integer, in LReg 6; pow_rounded = that as a float, in LReg 5.
    tti!(to_sm16_nearest(POW_BF16, 6));
    tti!(SfpCast { src: 6, dest: 5, mode: SFPCAST_SM32_TO_FP32_RNE });
    // v_if (base < 0): zero is greater than the base.
    tti!(SfpGt { imm: 0, src: BASE_BF16, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    // y = setsgn2(y, pow_int): negative where the exponent is odd. The result goes to LReg 0 in every lane first.
    tti!(lowest_bit_to_sign(6));
    tti!(SfpMov { src: 4, dest: 0, mode: MOV_ALL_LANES });
    tti!(SfpMov { src: 6, dest: 0, mode: MOV_NONE });
    tti!(SfpSetSgn { imm: 0, src: 4, dest: 0, mode: SETSGN_FROM_DEST });
    // v_if (pow_rounded != pow), an integer subtract of the bits: a negative base to a power that is no whole number.
    tti!(SfpMov { src: POW_BF16, dest: T, mode: MOV_ALL_LANES });
    tti!(SfpIAdd { imm: 0, src: 5, dest: T, mode: IADD_SUB | IADD_CC_NONE });
    tti!(SfpSetCc { imm: 0, src: T, dest: 0, mode: SETCC_NE0 });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: NAN_BF16 });
    tti!(ALL_LANES);
    // v_if (absbase == 0) v_if (pow != 0): zero, and behind v_and (pow < 0) a NaN. The second compare narrows the
    // first one's lanes and the third the second's, so one v_endif ends them all.
    tti!(SfpSetCc { imm: 0, src: ABS_BASE_BF16, dest: 0, mode: SETCC_EQ0 });
    tti!(SfpSetCc { imm: 0, src: POW_BF16, dest: 0, mode: SETCC_NE0 });
    tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
    tti!(SfpGt { imm: 0, src: POW_BF16, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: NAN_BF16 });
    tti!(ALL_LANES);
    // The store truncates to 16 bits, so the result is rounded first.
    tti!(to_bf16_nearest(0, 0));
}

/// The LRegs of the 32-bit core's instance in _sfpu_binary_power_f32_, as rpow compiles it.
struct BinaryPower;

impl PowDf for BinaryPower {
    const POW: u32 = POW_FP32;
    const ABS_BASE: u32 = 3;
    const M: u32 = 4;
    const DL: u32 = 6;
    const U: u32 = 4;
    const SH: u32 = 7;
    const REM: u32 = 6;
    const SL: u32 = 0;
    const ZC: u32 = 6;
    const TH: u32 = 4;
    const KH: u32 = 5;
    const W: u32 = 5;
    const P: u32 = 7;
    const H: u32 = 5;
    const Z_HI: u32 = 3;
    const S: u32 = 4;
    const CLAMP: u32 = 3;
    const S_KEPT: u32 = 4;
    const ROUND_FROM: u32 = 4;
    const K: u32 = 5;
    const OUT_EXP: u32 = 4;
    const Y: u32 = 3;
    const POW_CAN_BE_INF: bool = true;
}

/// LReg 0 takes `base ** pow` (_sfpu_binary_power_f32_ of ckernel_sfpu_binary_pow.h, for a 32-bit Dst): the
/// double-float core, then the cases a logarithm does not cover. LReg 3 to 6 are used for those.
fn binary_power_f32() {
    tti!(SfpAbs { imm: 0, src: BASE_FP32, dest: BinaryPower::ABS_BASE, mode: SFPABS_FLOAT });
    pow_z_df::<BinaryPower>();
    // y, in LReg 3.
    pow2_df::<BinaryPower>();
    // abs_pow, in LReg 4: the tests below take the exponent without its sign, so that a negative zero is a zero.
    tti!(SfpAbs { imm: 0, src: POW_FP32, dest: 4, mode: SFPABS_FLOAT });
    // v_if (base < 0): zero is greater than the base, the negative zero included.
    tti!(SfpGt { imm: 0, src: BASE_FP32, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    // pow_int = abs_pow rounded to a 16-bit integer, in LReg 6; pow_rounded = that as a float, in LReg 5.
    tti!(to_sm16_nearest(4, 6));
    tti!(SfpCast { src: 6, dest: 5, mode: SFPCAST_SM32_TO_FP32_RNE });
    // y = setsgn2(y, pow_int): negative where the exponent is odd. The result goes to LReg 0 in every lane first.
    tti!(lowest_bit_to_sign(6));
    tti!(SfpMov { src: BinaryPower::Y, dest: 0, mode: MOV_ALL_LANES });
    tti!(SfpMov { src: 6, dest: 0, mode: MOV_NONE });
    tti!(SfpSetSgn { imm: 0, src: BinaryPower::Y, dest: 0, mode: SETSGN_FROM_DEST });
    // v_if (pow_rounded != abs_pow), an integer subtract of the bits: a negative base to a power that is no whole
    // number.
    tti!(SfpMov { src: 4, dest: 3, mode: MOV_ALL_LANES });
    tti!(SfpIAdd { imm: 0, src: 5, dest: 3, mode: IADD_SUB | IADD_CC_NONE });
    tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_NE0 });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: NAN_BF16 });
    tti!(ALL_LANES);
    // v_if (|base| == 0), with |base| taken again: the core has no LReg to keep it in.
    tti!(SfpAbs { imm: 0, src: BASE_FP32, dest: 3, mode: SFPABS_FLOAT });
    tti!(SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_EQ0 });
    tti!(SfpPushC { imm: 0, src: 0, dest: 0, mode: 0 });
    // v_if (abs_pow != 0): a zero with y's sign, and behind v_and (pow < 0) an infinity with y's sign.
    tti!(SfpSetCc { imm: 0, src: 4, dest: 0, mode: SETCC_NE0 });
    tti!(SfpSetSgn { imm: 0, src: LREG_ZERO, dest: 0, mode: SETSGN_FROM_DEST });
    tti!(SfpGt { imm: 0, src: POW_FP32, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
    tti!(SfpLoadI { lreg: 3, format: ImmFormat::Bf16, imm: INFINITY_BF16 });
    tti!(SfpSetSgn { imm: 0, src: 3, dest: 0, mode: SETSGN_FROM_DEST });
    tti!(SfpPopC { imm: 0, src: 0, dest: 0, mode: 0 });
    // v_if (is_nan(pow)): a biased exponent of 255 and a mantissa that is not zero. A NaN.
    tti!(SfpExExp { imm: 0, src: POW_FP32, dest: 3, mode: SFPEXEXP_NODEBIAS });
    tti!(SfpIAdd { imm: NEG_255, src: 3, dest: 3, mode: IADD_IMM | IADD_CC_GTE0 });
    tti!(SfpExMan { imm: 0, src: POW_FP32, dest: POW_FP32, mode: SFPEXMAN_PAD9 });
    tti!(SfpSetCc { imm: 0, src: POW_FP32, dest: 0, mode: SETCC_NE0 });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: NAN_BF16 });
    tti!(ALL_LANES);
}

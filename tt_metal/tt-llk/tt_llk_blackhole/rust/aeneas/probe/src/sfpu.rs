// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Two SFPU kernels of ../../src/sfpu and what they use of sfpu/mod.rs and kernels/math_common.rs, written from
//! those files by ../make_probe.py: the text is theirs, with the thread passed along (`thread: &mut Thread`,
//! `tti!(thread, ..)`, `push(thread, ..)`) and the SrcB format read from it. Do not edit: run the script.
use crate::hw::{Thread, push};
use crate::isa::*;
use crate::isa_llk::*;

/// helpers/addr_mod.rs: the address modifier the SFPU's loads and stores use, which moves no counter.
pub const ADDR_MOD_HOLD: u32 = 7;

/// helpers/defs.rs `format`: the data formats abs branches on.
pub mod format {
    pub const FLOAT16_B: u32 = 5;
    pub const BFP8_B: u32 = 6;
    pub const BFP4_B: u32 = 7;
    pub const BFP2_B: u32 = 15;
}

/// The row counters of SrcA, SrcB and Dst, and the fidelity phase, to zero (kernels/math_common.rs).
pub fn reset_counters(thread: &mut Thread) {
    tti!(
        thread,
        SetRwc { flip: FLIP_NONE, cr: 0, dst: 0, srcb: 0, srca: 0, set: RWC_SRCA | RWC_SRCB | RWC_DST | RWC_FIDELITY }
    );
}

/// LReg `lreg` takes vector `index` past the row counter (sfpi's `dst_reg[index]`), converted from the format the
/// thread is configured to read Dst in (`SfpFormat::SrcB`: FP32 when the SFPU is set to a 32-bit Dst, else FP16 or
/// BF16 as the SrcB format says); the counter stays.
pub const fn dst_load(lreg: u32, index: u32) -> SfpLoad {
    SfpLoad { lreg, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_HOLD, dst_addr: 2 * index }
}

/// Vector `index` past the row counter takes LReg `lreg`, in the lanes enabled.
pub const fn dst_store(lreg: u32, index: u32) -> SfpStore {
    SfpStore { lreg, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_HOLD, dst_addr: 2 * index }
}

/// The row counter to the next vector (sfpi's `dst_reg++`).
pub const NEXT_VECTOR: IncRwc = IncRwc { cr: 0, d: 2, b: 0, a: 0 };

/// All lanes active again after a compare (sfpi's `v_endif`): the lane flags stay in use, and every flag is set.
pub const ALL_LANES: SfpEnCc =
    SfpEnCc { imm: ENCC_ENABLE | ENCC_FLAGS, dest: 0, mode: ENCC_SET_ENABLE | ENCC_SET_FLAGS };

/// LReg `lreg` takes the FP32 value of bit pattern `bits` in every lane, the way sfpi loads a constant into a
/// general LReg: a copy of the constant LReg that holds the value if one does, one SFPLOADI when the low half is zero
/// (the value is exact as BF16), else the low half and then the high half.
///
/// Two of sfpi's forms are not followed: it loads a value exact as FP16 in one SFPLOADI (two here), and a compiled
/// kernel reads a constant LReg in place where it can instead of copying it (an operation here keeps its LRegs).
pub fn load_float(thread: &mut Thread, lreg: u32, bits: u32) {
    if let Some(constant) = const_lreg(bits) {
        push(thread, SfpMov { src: constant, dest: lreg, mode: MOV_ALL_LANES });
    } else if bits & 0xffff == 0 {
        push(thread, SfpLoadI { lreg, format: ImmFormat::Bf16, imm: bits >> 16 });
    } else {
        push(thread, SfpLoadI { lreg, format: ImmFormat::UInt16, imm: bits & 0xffff });
        push(thread, SfpLoadI { lreg, format: ImmFormat::High16, imm: bits >> 16 });
    }
}

/// Programmable constant `prgm` (`LREG_PRGM0` to `2`) takes the FP32 value of bit pattern `bits`. LReg 0 is used
/// on the way.
pub fn set_prgm_float(thread: &mut Thread, prgm: u32, bits: u32) {
    load_float(thread, 0, bits);
    push(thread, SfpConfig { imm: 0, dest: prgm, mode: CONFIG_FROM_LREG0 });
}

pub mod abs {
    use super::*;

    /// Whether the SFPU reads Dst as BF16 (bf16_dest_abs): the formats the whole-tile BF16 form below is fitted on.
    fn bf16_dest(thread: &Thread) -> bool {
        matches!(thread.srcb_format, format::FLOAT16_B | format::BFP8_B | format::BFP4_B | format::BFP2_B)
    }

    /// `iterations` vectors to their absolute value (calculate_abs).
    pub fn calculate(thread: &mut Thread, iterations: u32, is_fp32_dest_acc_en: bool) {
        if !is_fp32_dest_acc_en && iterations == 32 && bf16_dest(thread) {
            calculate_bf16_tile(thread);
            return;
        }
        for _ in 0..iterations {
            tti!(thread, dst_load(0, 0));
            tti!(thread, SfpAbs { imm: 0, src: 0, dest: 0, mode: SFPABS_FLOAT });
            tti!(thread, dst_store(0, 0));
            tti!(thread, NEXT_VECTOR);
        }
    }

    /// A whole BF16 tile (calculate_abs_bf16): two vectors at a time through LReg 0 and 1, sixteen times. The C++
    /// kernel records the six instructions of a pair in the replay buffer and plays them for the other fifteen pairs.
    fn calculate_bf16_tile(thread: &mut Thread) {
        const NEXT_PAIR: IncRwc = IncRwc { cr: 0, d: 4, b: 0, a: 0 };
        for _ in 0..16u32 {
            tti!(thread, dst_load(0, 0));
            tti!(thread, dst_load(1, 1));
            tti!(thread, SfpAbs { imm: 0, src: 0, dest: 0, mode: SFPABS_FLOAT });
            tti!(thread, SfpAbs { imm: 0, src: 1, dest: 1, mode: SFPABS_FLOAT });
            tti!(thread, dst_store(0, 0));
            tti!(thread, dst_store(1, 1));
            tti!(thread, NEXT_PAIR);
        }
    }
}

pub mod fmod {
    use super::*;

    /// The width of an FP32 mantissa: a float with an exponent of 23 or more has no fraction bits. Here negated, as
    /// SFPIADD's 12-bit immediate: `exp - 23`.
    const NEG_MANTISSA_BITS: u32 = (-23i32 as u32) & 0xfff;

    /// A quiet NaN, 0x7fc0_0000, as a BF16 immediate (`std::numeric_limits<float>::quiet_NaN()`): the result of a
    /// division by zero.
    const QUIET_NAN: u32 = 0x7fc0;

    /// How many times the divisor comes off a remainder that is still at or above it (the C++ kernel's `iter`).
    const ITER: u32 = 10;

    /// sfpi's `shft(vUInt, vInt)`: `dest` shifted by the amount in `src`, to the left where the amount is positive and
    /// to the right where it is negative, zeros coming in.
    const SHIFT_BY_LREG: u32 = 0;

    /// The flag stack under a condition inside another: SFPPUSHC keeps the lanes the outer one has on, SFPCOMPC turns
    /// the lanes of the compare before it off and the others of those kept on (sfpi's `v_elseif` and `v_else`), and
    /// SFPPOPC ends the inner condition.
    const PUSH_LANES: SfpPushC = SfpPushC { imm: 0, src: 0, dest: 0, mode: 0 };
    const OTHER_LANES: SfpCompC = SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 };
    const POP_LANES: SfpPopC = SfpPopC { imm: 0, src: 0, dest: 0, mode: 0 };

    /// `s`, the divisor's magnitude, and `recip_val`, its reciprocal's: the LRegs that hold them for the whole call.
    const S: u32 = 1;
    const RECIP_VAL: u32 = 2;

    /// The row counters to zero, and the divisor `value` and its reciprocal `recip`, FP32 bit patterns, as the first
    /// two programmable constants (init_fmod). Follows the frame's `init`.
    pub fn init(thread: &mut Thread, value: u32, recip: u32) {
        reset_counters(thread);
        set_prgm_float(thread, LREG_PRGM0, value);
        set_prgm_float(thread, LREG_PRGM1, recip);
    }

    /// `iterations` vectors to their remainder of the division by the divisor `init` set, with the value's own sign
    /// (calculate_fmod); NaN where the divisor is zero.
    ///
    /// LReg 0 holds the value and then the result, LReg 4 the value's magnitude `v`, LReg 5 `exp` and then
    /// `quotient * s`, LReg 3 the quotient and then the remainder's magnitude; LReg 6 and 7 are the truncation's.
    ///
    /// Not inlined: the frame calls an operation from two places, and inlined there the kernel is in the image twice.
    pub fn calculate(thread: &mut Thread, iterations: u32) {
        tti!(thread, SfpAbs { imm: 0, src: LREG_PRGM0, dest: S, mode: SFPABS_FLOAT });
        tti!(thread, SfpAbs { imm: 0, src: LREG_PRGM1, dest: RECIP_VAL, mode: SFPABS_FLOAT });
        for _ in 0..iterations {
            tti!(thread, dst_load(0, 0));
            // v = |val|
            tti!(thread, SfpAbs { imm: 0, src: 0, dest: 4, mode: SFPABS_FLOAT });
            // exp = exexp(v * recip_val), and v_if (exp < 0): SFPEXEXP itself flags the lanes of a negative exponent.
            // That branch's `quotient = 0.0f` comes further down.
            tti!(thread, SfpMul { a: 4, b: RECIP_VAL, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
            tti!(thread, SfpExExp { imm: 0, src: 5, dest: 5, mode: SFPEXEXP_DEBIAS | SFPEXEXP_CC_SGN });
            // v_elseif (exp < 23), as a condition inside the first one's else: of the other lanes, those where exp - 23
            // is negative.
            tti!(thread, OTHER_LANES);
            tti!(thread, PUSH_LANES);
            tti!(thread, SfpIAdd { imm: NEG_MANTISSA_BITS, src: 5, dest: 3, mode: IADD_IMM });
            // The bits of v * recip_val shifted by exp - 23, which is to the right by the count of its fraction bits.
            // The compiler works the product and exp - 23 out again for each use.
            tti!(thread, SfpMul { a: 4, b: RECIP_VAL, c: LREG_ZERO, dest: 7, mode: MAD_NONE });
            tti!(thread, SfpIAdd { imm: NEG_MANTISSA_BITS, src: 5, dest: 3, mode: IADD_IMM | IADD_CC_NONE });
            tti!(thread, SfpShft { imm: 0, src: 3, dest: 7, mode: SHIFT_BY_LREG });
            // 0 - (exp - 23), the amount of the shift back.
            tti!(thread, SfpIAdd { imm: NEG_MANTISSA_BITS, src: 5, dest: 6, mode: IADD_IMM | IADD_CC_NONE });
            tti!(thread, SfpIAdd { imm: 0, src: LREG_ZERO, dest: 6, mode: IADD_SUB | IADD_CC_NONE });
            // The quotient takes LReg 3, which exp - 23 leaves: the first branch's 0.0 in every lane, flagged or not,
            // and then this branch's value in its lanes.
            tti!(thread, SfpMov { src: LREG_ZERO, dest: 3, mode: MOV_ALL_LANES });
            tti!(thread, SfpMov { src: 7, dest: 3, mode: MOV_NONE });
            tti!(thread, SfpShft { imm: 0, src: 6, dest: 3, mode: SHIFT_BY_LREG });
            // v_else: quotient = v * recip_val, which has no fraction bits.
            tti!(thread, OTHER_LANES);
            tti!(thread, SfpMul { a: 4, b: RECIP_VAL, c: LREG_ZERO, dest: 3, mode: MAD_NONE });
            // v_endif
            tti!(thread, POP_LANES);
            tti!(thread, ALL_LANES);
            // v_if (exp < 23 && quotient * s > v): the first as the sign of exp - 23, which LReg 5 takes in place of
            // exp, and the product after it.
            tti!(thread, SfpIAdd { imm: NEG_MANTISSA_BITS, src: 5, dest: 5, mode: IADD_IMM });
            tti!(thread, SfpMul { a: 3, b: S, c: LREG_ZERO, dest: 5, mode: MAD_NONE });
            tti!(thread, SfpGt { imm: 0, src: 4, dest: 5, mode: SFPCMP_SET_CC });
            // quotient = quotient - 1, as 1.0 * quotient + -1.0.
            tti!(thread, SfpAdd { a: LREG_ONE, b: 3, c: LREG_NEG_ONE, dest: 3, mode: MAD_NONE });
            tti!(thread, ALL_LANES);
            // v = v - quotient * s
            tti!(thread, SfpMad { a: 3, b: S, c: 4, dest: 3, mode: MAD_NEGATE_A });
            // v = copysgn(v, val): the remainder under the sign of LReg 0, the value, which it replaces there.
            tti!(thread, SfpSetSgn { imm: 0, src: 3, dest: 0, mode: SETSGN_FROM_DEST });
            // v_if (s == 0) { v = NaN }
            tti!(thread, SfpSetCc { imm: 0, src: S, dest: 0, mode: SETCC_EQ0 });
            tti!(thread, SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: QUIET_NAN });
            tti!(thread, ALL_LANES);
            for _ in 0..ITER {
                // v_if (v >= s) { v = v - s }: the compare as s <= v, the subtraction as -(1.0 * s) + v.
                tti!(thread, SfpLe { imm: 0, src: 0, dest: S, mode: SFPCMP_SET_CC });
                tti!(thread, SfpAdd { a: LREG_ONE, b: S, c: 0, dest: 0, mode: MAD_NEGATE_A });
                tti!(thread, ALL_LANES);
            }
            // v_if (abs(v) - s == 0.0f) { v = 0.0f }
            tti!(thread, SfpAbs { imm: 0, src: 0, dest: 3, mode: SFPABS_FLOAT });
            tti!(thread, SfpAdd { a: LREG_ONE, b: S, c: 3, dest: 3, mode: MAD_NEGATE_A });
            tti!(thread, SfpSetCc { imm: 0, src: 3, dest: 0, mode: SETCC_EQ0 });
            tti!(thread, SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_NONE });
            tti!(thread, ALL_LANES);
            tti!(thread, dst_store(0, 0));
            tti!(thread, NEXT_VECTOR);
        }
    }
}

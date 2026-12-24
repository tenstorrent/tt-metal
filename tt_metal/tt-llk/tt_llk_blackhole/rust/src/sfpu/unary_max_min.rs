// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! Maximum or minimum of a tile and a scalar, on floats and on 32-bit integers (ckernel_sfpu_unary_max_min.h).
//!
//! The tile kernels are SFPLOADMACRO sequences: the init programs what a load schedules behind itself (the SFPSWAP
//! that sorts the loaded vector against the scalar, and the store of the result), and a calculation issues the
//! loads. This is the C++ header's default build. Its `DISABLE_SFPLOADMACRO` build, which loads, swaps and stores
//! each vector with plain instructions, is not ported.
//!
//! `load_value_param_float` and `float_body` are the header's work on one vector, which the clamp (`super::clamp`)
//! is made of.
use super::*;
use crate::llk::helpers::addr_mod::ADDR_MOD_NEXT_VECTOR;
use crate::llk::kernels::math_common;

/// Programmable constant 0 takes the scalar `value`, an FP32 bit pattern, for `float_body` to compare with
/// (load_value_param_float). LReg 0 is used on the way.
#[inline(always)]
pub fn load_value_param_float(value: u32) {
    set_prgm_float(LREG_PRGM0, value);
}

/// The vector at the row counter to its maximum (`IS_MAX_OP`) or its minimum with programmable constant 0
/// (calculate_unary_max_min_float_body); the counter stays.
#[inline(always)]
pub fn float_body<const IS_MAX_OP: bool>() {
    tti!(dst_load(0, 0));
    // SFPSWAP's `b` (the hardware's VD) is LReg 0, which takes the maximum or the minimum; `a` (VC) would take the
    // other, but a constant LReg is not written.
    if IS_MAX_OP {
        tti!(SfpSwap { a: LREG_PRGM0, b: 0, mode: SWAP_MAX_MIN });
    } else {
        tti!(SfpSwap { a: LREG_PRGM0, b: 0, mode: SWAP_MIN_MAX });
    }
    tti!(dst_store(0, 0));
}

/// SFPSWAP's mode for a sort that leaves the maximum in `b` (the hardware's VD), or the minimum. The scalar is `a`
/// (VC), a constant LReg, which the swap does not write.
const fn swap_mode(max_to_b: bool) -> SwapMode {
    if max_to_b { SWAP_MAX_MIN } else { SWAP_MIN_MAX }
}

/// Sequence 0: template 0, the swap, runs on the first instruction after the load, with the LReg loaded as its `b`;
/// the store of that LReg runs on the third.
const SWAP_AND_STORE: u32 = macro_sequence(
    macro_step(MACRO_RUN_TEMPLATE0, 0, MACRO_LREG_AS_VB),
    MACRO_RUN_NOTHING,
    MACRO_RUN_NOTHING,
    macro_step(MACRO_RUN_STORE, 2, 0),
);

/// Sequence 1, around a swap of inverted integers that the kernel issues itself: template 1, the SFPNOT that
/// inverts the result back, runs on the fourth instruction after the load, from the LReg loaded into LReg 16; the
/// store of LReg 16 runs on the fifth.
const INVERT_BACK_AND_STORE: u32 = macro_sequence(
    macro_step(MACRO_RUN_TEMPLATE0 + 1, 3, MACRO_LREG16),
    MACRO_RUN_NOTHING,
    MACRO_RUN_NOTHING,
    macro_step(MACRO_RUN_STORE, 4, MACRO_LREG16),
);

/// A load of the vector at the row counter into LReg `lreg` that starts sequence `sequence` and steps the row
/// counter to the next vector. The scheduled store writes the vector loaded, in the load's `format`.
const fn macro_load(sequence: u32, lreg: u32, format: SfpFormat) -> SfpLoadMacro {
    SfpLoadMacro {
        lreg: (sequence << 2) | (lreg & 3),
        format: format as u32,
        addr_mod: ADDR_MOD_NEXT_VECTOR,
        dst_addr: lreg >> 2,
    }
}

/// The row counters to zero, and SFPLOADMACRO set up for `calculate`: the maximum with LReg 12 if `is_max_op`, else
/// the minimum (unary_max_min_init). Follows the frame's `init`.
pub fn init(is_max_op: bool) {
    math_common::reset_counters();
    // Template 0: the loaded vector takes its maximum (minimum) with the scalar.
    push(SfpSwap { a: LREG_PRGM0, b: MACRO_TEMPLATE0, mode: swap_mode(is_max_op) });
    set_macro_sequence(0, SWAP_AND_STORE);
    // Sequence 0 stores in its load's format, and the simple sub-unit's delay counts instructions.
    tti!(SfpConfig {
        imm: macro_ctrl(SfpFormat::SrcB as u32, 0b0001, 0b0001),
        dest: SFPCONFIG_DEST_MACRO_CTRL,
        mode: CONFIG_IMM
    });
}

/// `iterations` vectors to their maximum or minimum, as the init set up, with `value`, an FP32 bit pattern
/// (calculate_unary_max_min). Two instructions a vector:
///
/// | Instruction    | Simple                           | Store             |
/// |----------------|----------------------------------|-------------------|
/// | load `a`       |                                  |                   |
/// | SFPNOP         | `a` = max or min(`a`, LReg 12)   |                   |
/// | the next load  |                                  |                   |
/// | its SFPNOP     | the next vector's swap           | `a`               |
pub fn calculate(iterations: u32, value: u32) {
    // The scalar is loaded as an integer (load_value_param_float).
    set_prgm_int(LREG_PRGM0, value);
    for d in 0..iterations {
        // LReg 0 and LReg 1 in turn: a vector's store runs after the next vector's load.
        push(macro_load(0, d & 1, SfpFormat::SrcB));
        // The swap runs with this instruction.
        tti!(SfpNop);
    }
    // For the last vector's store.
    tti!(SfpNop);
    tti!(SfpNop);
}

/// The row counters to zero, and SFPLOADMACRO set up for `calculate_int32` with the same two arguments
/// (unary_max_min_int32_init). Follows the frame's `init`.
pub fn init_int32(is_max_op: bool, is_unsigned: bool) {
    math_common::reset_counters();
    // Template 0: the swap of sequence 0. On unsigned integers it sorts the other way round (`calculate_int32`).
    push(SfpSwap { a: LREG_PRGM0, b: MACRO_TEMPLATE0, mode: swap_mode(is_max_op ^ is_unsigned) });
    // Template 1: the SFPNOT of sequence 1.
    tti!(SfpNot { imm: 0, src: 0, dest: MACRO_TEMPLATE0 + 1, mode: 0 });
    set_macro_sequence(0, SWAP_AND_STORE);
    set_macro_sequence(1, INVERT_BACK_AND_STORE);
    // Both sequences store in their load's format, and the delays of the simple and the MAD sub-unit count
    // instructions, as the C++ kernel sets them.
    tti!(SfpConfig {
        imm: macro_ctrl(SfpFormat::SrcB as u32, 0b0011, 0b0011),
        dest: SFPCONFIG_DEST_MACRO_CTRL,
        mode: CONFIG_IMM
    });
}

/// `iterations` vectors of 32-bit integers, unsigned if `is_unsigned`, else two's complement, to their maximum with
/// `value` if `is_max_op`, else their minimum (calculate_unary_max_min_int32).
///
/// SFPSWAP sorts sign-magnitude integers. Against a scalar whose top bit is clear it sorts two's-complement integers
/// correctly, and against one whose top bit is set it sorts unsigned integers exactly the other way round. For the
/// other scalars both sides are inverted, which flips the scalar's top bit and reverses the order once more; that
/// takes four instructions a vector instead of two:
///
/// | Instruction    | Simple                                | Store             |
/// |----------------|---------------------------------------|-------------------|
/// | load `a`       |                                       |                   |
/// | SFPNOT         | `a` = !`a`                            |                   |
/// | SFPSWAP        | `a` = min or max(`a`, LReg 12)        |                   |
/// | SFPNOP         |                                       |                   |
/// | the next load  | LReg 16 = !`a`                        |                   |
/// | its SFPNOT     | the next vector's                     | LReg 16           |
pub fn calculate_int32(is_max_op: bool, is_unsigned: bool, iterations: u32, value: u32) {
    let inverted = is_unsigned ^ ((value as i32) < 0);
    // The scalar as the swap compares it (load_value_param_int).
    set_prgm_int(LREG_PRGM0, if inverted { !value } else { value });
    if inverted {
        for _ in 0..iterations {
            tti!(macro_load(1, 0, SfpFormat::Int32));
            tti!(SfpNot { imm: 0, src: 0, dest: 0, mode: 0 });
            push(SfpSwap { a: LREG_PRGM0, b: 0, mode: swap_mode(!(is_max_op ^ is_unsigned)) });
            // The swap takes two cycles.
            tti!(SfpNop);
        }
    } else {
        // As `calculate`, on integers.
        for d in 0..iterations {
            push(macro_load(0, d & 1, SfpFormat::Int32));
            tti!(SfpNop);
        }
    }
    // For the last vector's store.
    tti!(SfpNop);
    tti!(SfpNop);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! The sign bit of a tile, as a number: 1 where it is set and 0 where it is clear (ckernel_sfpu_signbit.h). There
//! is a kernel for a float tile, which gives 1.0 and 0.0, and one for a tile of 32-bit integers, which gives 1 and
//! 0. Each has its own init.
//!
//! Both are load macros (SFPLOADMACRO): the init programs sequence 0, and the calculation is one SFPLOADMACRO a
//! vector, a cycle each, with the vector's shift, its conversion and its store scheduled behind the loads that
//! follow.
use super::*;
use crate::llk::helpers::addr_mod::ADDR_MOD_NEXT_VECTOR;
use crate::llk::kernels::math_common;

/// A shift right by 31 bits, as SFPSHFT2's 12-bit immediate.
const RIGHT_31: u32 = (-31i32 as u32) & 0xfff;

/// The control word of both kernels: sequence 0 stores in the format of its SFPLOADMACRO, and the simple sub-unit's
/// delay counts instructions.
const CTRL: u32 = macro_ctrl(SfpFormat::SrcB as u32, 1, 1);

/// The vector at the row counter into LReg `lreg` (0 to 3), read as `format`, with sequence 0 scheduled behind it;
/// the row counter steps to the next vector.
const fn load_macro(lreg: u32, format: SfpFormat) -> SfpLoadMacro {
    SfpLoadMacro { lreg, format: format as u32, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 }
}

/// The row counters to zero, and the load macro of `calculate` (signbit_init). Follows the frame's `init`.
///
/// For a vector loaded into LReg `a`, in the cycles after its load: `a >>= 31` on the round sub-unit, LReg 16 =
/// `a` as FP32 on the simple sub-unit, LReg 16 stored.
pub fn init() {
    math_common::reset_counters();
    // Template 0: the sign bit as the integer 0 or 1.
    tti!(SfpShft2 { imm: RIGHT_31, src: 0, dest: MACRO_TEMPLATE0, mode: Shft2Mode::ShiftImm });
    // Template 1: that integer to FP32.
    tti!(SfpCast { src: 0, dest: MACRO_TEMPLATE0 + 1, mode: SFPCAST_SM32_TO_FP32_RNE });
    const SEQUENCE: u32 = macro_sequence(
        macro_step(MACRO_RUN_TEMPLATE0 + 1, 1, MACRO_LREG16),
        MACRO_RUN_NOTHING,
        macro_step(MACRO_RUN_TEMPLATE0, 0, MACRO_LREG_AS_VB),
        macro_step(MACRO_RUN_STORE, 2, MACRO_LREG16),
    );
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Low16, imm: SEQUENCE & 0xffff });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::High16, imm: SEQUENCE >> 16 });
    tti!(SfpConfig { imm: 0, dest: SFPCONFIG_DEST_MACRO_SEQ0, mode: CONFIG_FROM_LREG0 });
    tti!(SfpConfig { imm: CTRL, dest: SFPCONFIG_DEST_MACRO_CTRL, mode: CONFIG_IMM });
}

/// The row counters to zero, and the load macro of `calculate_int32` (signbit_int32_init). Follows the frame's
/// `init`.
///
/// For a vector loaded into LReg `a`, in the cycles after its load: LReg 16 = `a >> 31` on the round sub-unit,
/// LReg 16 stored.
pub fn init_int32() {
    math_common::reset_counters();
    // Template 0: the sign bit as the integer 0 or 1.
    tti!(SfpShft2 { imm: RIGHT_31, src: 0, dest: MACRO_TEMPLATE0, mode: Shft2Mode::ShiftImm });
    const SEQUENCE: u32 = macro_sequence(
        MACRO_RUN_NOTHING,
        MACRO_RUN_NOTHING,
        macro_step(MACRO_RUN_TEMPLATE0, 0, MACRO_LREG_AS_VB | MACRO_LREG16),
        macro_step(MACRO_RUN_STORE, 1, MACRO_LREG16),
    );
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Low16, imm: SEQUENCE & 0xffff });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::High16, imm: SEQUENCE >> 16 });
    tti!(SfpConfig { imm: 0, dest: SFPCONFIG_DEST_MACRO_SEQ0, mode: CONFIG_FROM_LREG0 });
    tti!(SfpConfig { imm: CTRL, dest: SFPCONFIG_DEST_MACRO_CTRL, mode: CONFIG_IMM });
}

/// `iterations` float vectors to 1.0 where the sign bit is set and 0.0 where it is clear (calculate_signbit). With
/// `iterations` 32 the row counter walks the whole tile.
pub fn calculate(iterations: u32) {
    // The vectors alternate between LReg 0 and 1, as the C++ kernel's do: a vector's shift writes its LReg in the
    // cycle the next vector is loaded.
    for _ in 0..iterations / 2 {
        tti!(load_macro(0, SfpFormat::SrcB));
        tti!(load_macro(1, SfpFormat::SrcB));
    }
    if iterations & 1 != 0 {
        tti!(load_macro(0, SfpFormat::SrcB));
    }
    // The last vector's shift, conversion and store.
    tti!(SfpNop);
    tti!(SfpNop);
    tti!(SfpNop);
}

/// `iterations` vectors of 32-bit integers to 1 where the sign bit is set and 0 where it is clear
/// (calculate_signbit_int32).
pub fn calculate_int32(iterations: u32) {
    for _ in 0..iterations {
        tti!(load_macro(0, SfpFormat::Int32));
    }
    // The last vector's shift and store.
    tti!(SfpNop);
    tti!(SfpNop);
}

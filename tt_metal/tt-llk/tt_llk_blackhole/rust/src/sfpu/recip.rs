// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! Reciprocal of a float tile (ckernel_sfpu_recip.h): three kernels, picked by the approximation mode and the Dst
//! format, and the reciprocal of one vector that other operations build on (`reciprocal_iter`, with its
//! `reciprocal_init`).
//!
//! The three tile kernels are load macros (SFPLOADMACRO). Their init records instruction templates and programs
//! sequences of them; an SFPLOADMACRO in the calculation loads a vector and schedules its sequence's instructions
//! on the SFPU's sub-units (simple, MAD, round, store) behind the instructions that follow it, so that several run
//! in one cycle. A kernel therefore ends in SFPNOPs: the instructions its last vector's schedule still waits for.
use super::*;
use crate::llk::helpers::addr_mod::ADDR_MOD_NEXT_VECTOR;
use crate::llk::kernels::{math_common, math_eltwise_unary_sfpu as sfpu_frame};

/// 2.0, the constant of a Newton-Raphson step, `y * (2 - x * y)`.
const TWO: u32 = 0x4000_0000;

/// -0.0, as BF16.
const NEG_ZERO_BF16: u32 = 0x8000;

// The reciprocal of one vector --------------------------------------------------------------------------------------

/// The constant `reciprocal_iter` reads, 2.0 in programmable constant 0 (sfpu_reciprocal_init); the approximation
/// alone needs none.
#[inline(always)]
pub fn reciprocal_init(approximate: bool) {
    if !approximate {
        set_prgm_float(LREG_PRGM0, TWO);
    }
}

/// LReg 0 takes the reciprocal of LReg 1: SFPARECIP's approximation, improved by `max_iter` Newton-Raphson steps, 0
/// to 2 (sfpu_reciprocal_iter, in its form for any input: the `normalized` one is not here). A step needs
/// `reciprocal_init(false)`. With a step LReg 1 does not keep the input and LReg 2 is used on the way, with two
/// LReg 3 as well: the registers are the ones the compiler gives the C++ function in calculate_rdiv.
///
/// A step works on `t = x * y - 2`, the negative of the textbook's factor, and applies `y = y * -t - 0.0`. Where
/// the input is zero or infinite `t` is NaN, which does not compare below zero: those lanes keep the approximation
/// (an infinity or a zero).
#[inline(always)]
pub fn reciprocal_iter(max_iter: u32) {
    const Y: u32 = 0;
    const X: u32 = 1;
    tti!(SfpARecip { src: X, dest: Y, mode: RecipMode::Recip });
    if max_iter > 1 {
        const Y1: u32 = 2;
        const T: u32 = 3;
        tti!(SfpMad { a: X, b: Y, c: LREG_PRGM0, dest: T, mode: MAD_NEGATE_C });
        // The -0.0 of the first step's `- 0.0`; the step's result takes its LReg.
        tti!(SfpLoadI { lreg: Y1, format: ImmFormat::Bf16, imm: NEG_ZERO_BF16 });
        // The first step is made in every lane, into Y1.
        tti!(SfpMad { a: T, b: Y, c: Y1, dest: Y1, mode: MAD_NEGATE_A });
        // Lanes where `t < 0`: the compare is issued here, between the SFPMAD and the first reader of its result.
        tti!(SfpGt { imm: 0, src: T, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        // The second step's `-t`, as `2 - x * y1`, in the input's LReg.
        tti!(SfpMad { a: X, b: Y1, c: LREG_PRGM0, dest: X, mode: MAD_NEGATE_A });
        // The second step's -0.0, in the LReg the first `t` leaves free.
        tti!(SfpLoadI { lreg: T, format: ImmFormat::Bf16, imm: NEG_ZERO_BF16 });
        tti!(SfpMad { a: Y1, b: X, c: T, dest: Y, mode: MAD_NONE });
        tti!(ALL_LANES);
    } else if max_iter == 1 {
        const NEG_ZERO: u32 = 2;
        // `t` takes the input's LReg.
        tti!(SfpMad { a: X, b: Y, c: LREG_PRGM0, dest: X, mode: MAD_NEGATE_C });
        // Lanes where `t < 0`.
        tti!(SfpGt { imm: 0, src: X, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        tti!(SfpLoadI { lreg: NEG_ZERO, format: ImmFormat::Bf16, imm: NEG_ZERO_BF16 });
        tti!(SfpMad { a: X, b: Y, c: NEG_ZERO, dest: Y, mode: MAD_NEGATE_A });
        tti!(ALL_LANES);
    }
}

// The operation -----------------------------------------------------------------------------------------------------

/// The SFPU control write and the row counters to zero once more, 2.0 for `reciprocal_iter`, and the load macros of
/// the kernel `calculate` runs with the same arguments (recip_init). Follows the frame's `init`.
pub fn init(approximation_mode: bool, is_fp32_dest_acc_en: bool) {
    sfpu_frame::init_once();
    math_common::reset_counters();
    reciprocal_init(false);
    if approximation_mode {
        init_fast_7b();
    } else if is_fp32_dest_acc_en {
        init_fast_24b_5c();
    } else {
        init_fast_8b_3c();
    }
}

/// `iterations` vectors to their reciprocal (calculate_reciprocal): SFPARECIP's approximation as it is in the
/// approximation mode; else corrected, to FP32 precision for a 32-bit Dst and in its BF16 LSB for a 16-bit one.
/// Needs `init` with the same arguments.
pub fn calculate(iterations: u32, approximation_mode: bool, is_fp32_dest_acc_en: bool) {
    if approximation_mode {
        calculate_fast_7b(iterations);
    } else if is_fp32_dest_acc_en {
        calculate_fast_24b_5c(iterations);
    } else {
        calculate_fast_8b_3c(iterations);
    }
}

/// Sequence `$index` takes the word `$sequence`, through LReg 0: its low half, then its high half.
macro_rules! set_sequence {
    ($index:expr, $sequence:expr) => {
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::Low16, imm: $sequence & 0xffff });
        tti!(SfpLoadI { lreg: 0, format: ImmFormat::High16, imm: $sequence >> 16 });
        tti!(SfpConfig { imm: 0, dest: SFPCONFIG_DEST_MACRO_SEQ0 + $index, mode: CONFIG_FROM_LREG0 });
    };
}

/// An SFPLOADMACRO of sequence `sequence` into LReg `lreg` (0 to 7): the vector `offset` Dst rows past the row
/// counter, an even 10-bit number (so -2 is the vector before), read in the format the thread is configured for;
/// the counter then steps as `addr_mod` says. The instruction's LReg field holds the sequence above the LReg's low
/// two bits, and the LReg's third bit is the lowest of the address field.
const fn load_macro(sequence: u32, lreg: u32, addr_mod: u32, offset: u32) -> SfpLoadMacro {
    SfpLoadMacro {
        lreg: (sequence << 2) | (lreg & 3),
        format: SfpFormat::SrcB as u32,
        addr_mod,
        dst_addr: (offset & 0x3fe) | (lreg >> 2),
    }
}

// About 7 bits: SFPARECIP alone, one instruction a vector -----------------------------------------------------------

/// The load macro of `calculate_fast_7b` (_init_reciprocal_fast_7b_). For a vector loaded into LReg `x`: LReg 16 =
/// arecip(`x`) with the next instruction, and LReg 16 stored with the one after.
fn init_fast_7b() {
    // Template 0: the approximate reciprocal.
    tti!(SfpARecip { src: 0, dest: MACRO_TEMPLATE0, mode: RecipMode::Recip });
    set_sequence!(
        0,
        macro_sequence(
            macro_step(MACRO_RUN_TEMPLATE0, 0, MACRO_LREG16),
            MACRO_RUN_NOTHING,
            MACRO_RUN_NOTHING,
            macro_step(MACRO_RUN_STORE, 1, MACRO_LREG16),
        )
    );
    // Sequence 0 stores in the format of its load; the simple sub-unit's delay counts instructions.
    tti!(SfpConfig { imm: macro_ctrl(0, 0b0001, 0b0001), dest: SFPCONFIG_DEST_MACRO_CTRL, mode: CONFIG_IMM });
}

/// `iterations` vectors to SFPARECIP's approximation of their reciprocal (_calculate_reciprocal_fast_7b_): one
/// SFPLOADMACRO a vector, which also steps the row counter.
fn calculate_fast_7b(iterations: u32) {
    for _ in 0..iterations {
        tti!(load_macro(0, 0, ADDR_MOD_NEXT_VECTOR, 0));
    }
    // The last vector's reciprocal and its store.
    tti!(SfpNop);
    tti!(SfpNop);
}

// BF16: the approximation and a correction of its BF16 LSB ----------------------------------------------------------

/// The load macro of `calculate_fast_8b_3c` (_init_reciprocal_fast_8b_3c_). For a vector loaded into LReg `y`, with
/// the next instruction: `y` = arecip(`y`), and the vector as loaded copied to the LReg that LReg 7 names.
fn init_fast_8b_3c() {
    // Template 0: the approximate reciprocal.
    tti!(SfpARecip { src: 0, dest: MACRO_TEMPLATE0, mode: RecipMode::Recip });
    // Template 1: `0 * 0 + c`, a copy of `c`, to the LReg whose number LReg 7 holds.
    tti!(SfpMad { a: LREG_ZERO, b: LREG_ZERO, c: 0, dest: MACRO_TEMPLATE0 + 1, mode: MAD_INDIRECT_DEST });
    set_sequence!(
        0,
        macro_sequence(
            macro_step(MACRO_RUN_TEMPLATE0, 0, 0),
            macro_step(MACRO_RUN_TEMPLATE0 + 1, 0, 0),
            MACRO_RUN_NOTHING,
            MACRO_RUN_NOTHING,
        )
    );
    // No sequence stores; the delays of the simple and the MAD sub-unit count instructions.
    tti!(SfpConfig { imm: macro_ctrl(0, 0, 0b0011), dest: SFPCONFIG_DEST_MACRO_CTRL, mode: CONFIG_IMM });
}

/// `iterations` vectors to their reciprocal in BF16 precision (_calculate_reciprocal_fast_8b_3c_): SFPARECIP's
/// approximation with its BF16 LSB corrected. With its low half set to 0x8000 the approximation `y` is the middle of
/// its BF16 step. The error `e = x * y - 1` is negative where that is below the reciprocal: there the sign bit of
/// `e`, shifted down to bit 15 and added as an integer, carries out of the 0x8000 into the BF16 LSB. A 16-bit store
/// drops the low half.
fn calculate_fast_8b_3c(iterations: u32) {
    const Y: u32 = 0;
    const X: u32 = 1;
    /// Half a BF16 LSB, as an FP32's low half.
    const HALF_LSB: u32 = 0x8000;
    /// A shift right by 16 bits, as SFPSHFT's 12-bit immediate.
    const RIGHT_16: u32 = (-16i32 as u32) & 0xfff;

    // Template 1 writes the LReg that LReg 7 names: the copy of the input goes to X.
    tti!(SfpLoadI { lreg: 7, format: ImmFormat::UInt16, imm: X });
    for _ in 0..iterations {
        tti!(load_macro(0, Y, ADDR_MOD_HOLD, 0));
        // The sequence's two instructions run with this one, before Y is written below.
        tti!(SfpNop);
        tti!(SfpLoadI { lreg: Y, format: ImmFormat::Low16, imm: HALF_LSB });
        tti!(SfpMad { a: X, b: Y, c: LREG_NEG_ONE, dest: X, mode: MAD_NONE });
        tti!(SfpShft { imm: RIGHT_16, src: X, dest: X, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
        // An integer add.
        tti!(SfpIAdd { imm: 0, src: X, dest: Y, mode: IADD_CC_NONE });
        tti!(SfpStore { lreg: Y, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 });
    }
    tti!(SfpNop);
}

// FP32: the approximation and a cubic correction, five instructions a vector ----------------------------------------

/// The LRegs of the FP32 kernel: the error `e`, the correction `t2`, the result `z`, and the approximation `y`.
mod fp32_lreg {
    pub const E: u32 = 0;
    pub const T2: u32 = 1;
    pub const Z: u32 = 2;
    pub const Y: u32 = 3;
}

/// The load macros of `calculate_fast_24b_5c` (_init_reciprocal_fast_24b_5c_): four templates and four sequences,
/// one for each load a vector takes. The C++ init goes on to record the kernel's instructions in the replay buffer;
/// here the kernel issues them itself.
///
/// With `y` = arecip(`x`) and `e = 1 - x * y`, the result is `y * (1 + e + e² + e³)`, as `t2 * y + y` with `t2 =
/// (e * e + e) * e + e`. A vector at instruction 0 of the kernel's five-instruction loop has its instructions
/// spread over three turns of it, and Dst holds its `e` and then its `y` on the way:
///
/// | Instruction | Load | Simple sub-unit | MAD sub-unit | Store sub-unit |
/// |---|---|---|---|---|
/// | 0 | `x` into Y (sequence 0) | | | |
/// | 1 | | Y = arecip(Y) | | |
/// | 2 | `x` into E (sequence 1) | | | |
/// | 3 | | LReg 16 = arecip(E) | E = 1 - E * Y (the kernel's SFPMAD) | |
/// | 5 | | | E = E * E + E | E, still `e`, to Dst |
/// | 6 | `e` from Dst into T2 (sequence 2) | | | |
/// | 7 | | | T2 = T2 * E + T2 | LReg 16, which is `y`, to Dst |
/// | 9 | `y` from Dst into Z (sequence 3) | T2 = min(T2, 1.0) | | |
/// | 11 | | | Z = T2 * Z + Z | |
/// | 13 | | | | Z to Dst |
///
/// The minimum replaces a NaN `t2` (`x` zero or infinite) with 1.0, and the result is then `y + y`: the infinity or
/// the zero SFPARECIP gave.
fn init_fast_24b_5c() {
    use fp32_lreg::*;
    // Template 0: the approximate reciprocal.
    tti!(SfpARecip { src: 0, dest: MACRO_TEMPLATE0, mode: RecipMode::Recip });
    // Template 1: `E * E + c`.
    tti!(SfpMad { a: E, b: E, c: 0, dest: MACRO_TEMPLATE0 + 1, mode: MAD_NONE });
    // Template 2: `T2 * b + c`, with E and Z where the sequence does not put its LReg.
    tti!(SfpMad { a: T2, b: E, c: Z, dest: MACRO_TEMPLATE0 + 2, mode: MAD_NONE });
    // Template 3: the minimum with 1.0 (SFPSWAP: `b` takes the minimum).
    tti!(SfpSwap { a: LREG_ONE, b: MACRO_TEMPLATE0 + 3, mode: SWAP_MIN_MAX });
    // Sequence 0, the load into Y.
    set_sequence!(
        0,
        macro_sequence(
            macro_step(MACRO_RUN_TEMPLATE0, 0, 0),
            MACRO_RUN_NOTHING,
            MACRO_RUN_NOTHING,
            macro_step(MACRO_RUN_STORE, 6, MACRO_LREG16),
        )
    );
    // Sequence 1, the load into E.
    set_sequence!(
        1,
        macro_sequence(
            macro_step(MACRO_RUN_TEMPLATE0, 0, MACRO_LREG16),
            macro_step(MACRO_RUN_TEMPLATE0 + 1, 2, 0),
            MACRO_RUN_NOTHING,
            macro_step(MACRO_RUN_STORE, 2, 0),
        )
    );
    // Sequence 2, the load into T2. Its word fits SFPCONFIG's immediate.
    tti!(SfpConfig {
        imm: macro_sequence(
            macro_step(MACRO_RUN_TEMPLATE0 + 3, 2, MACRO_LREG_AS_VB),
            macro_step(MACRO_RUN_TEMPLATE0 + 2, 0, 0),
            MACRO_RUN_NOTHING,
            MACRO_RUN_NOTHING,
        ),
        dest: SFPCONFIG_DEST_MACRO_SEQ0 + 2,
        mode: CONFIG_IMM
    });
    // Sequence 3, the load into Z. The result stays in Z: LReg 16 still holds the next vector's `y` for sequence
    // 0's store.
    set_sequence!(
        3,
        macro_sequence(
            MACRO_RUN_NOTHING,
            macro_step(MACRO_RUN_TEMPLATE0 + 2, 1, MACRO_LREG_AS_VB),
            MACRO_RUN_NOTHING,
            macro_step(MACRO_RUN_STORE, 3, 0),
        )
    );
    // Every sequence stores in the format of its load, and every sub-unit's delay counts instructions.
    tti!(SfpConfig { imm: macro_ctrl(0, 0b1111, 0b1111), dest: SFPCONFIG_DEST_MACRO_CTRL, mode: CONFIG_IMM });
}

/// `iterations` vectors to their reciprocal in FP32 precision (_calculate_reciprocal_fast_24b_5c_): five
/// instructions a vector, three vectors under way at a time (the table at `init_fast_24b_5c`). The C++ kernel plays
/// the five from the replay buffer.
fn calculate_fast_24b_5c(iterations: u32) {
    use fp32_lreg::*;
    /// The offset of the vector before the row counter's.
    const PREVIOUS: u32 = -2i32 as u32;
    const LOAD_Y: SfpLoadMacro = load_macro(0, Y, ADDR_MOD_HOLD, 0);
    const LOAD_T2: SfpLoadMacro = load_macro(2, T2, ADDR_MOD_HOLD, PREVIOUS);
    const LOAD_E: SfpLoadMacro = load_macro(1, E, ADDR_MOD_HOLD, 0);
    /// `e = 1 - x * y`.
    const ERROR: SfpMad = SfpMad { a: E, b: Y, c: LREG_ONE, dest: E, mode: MAD_NEGATE_A };
    /// Also steps the row counter to the next vector.
    const LOAD_Z: SfpLoadMacro = load_macro(3, Z, ADDR_MOD_NEXT_VECTOR, PREVIOUS);

    tti!(LOAD_Y);
    tti!(LOAD_T2);
    tti!(LOAD_E);
    tti!(ERROR);
    // The first vector has none before it to finish: a plain load in LOAD_Z's place steps the row counter.
    tti!(SfpLoad { lreg: 7, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 });
    for _ in 1..iterations {
        tti!(LOAD_Y);
        tti!(LOAD_T2);
        tti!(LOAD_E);
        tti!(ERROR);
        tti!(LOAD_Z);
    }
    // One more turn for the last vector, with an SFPNOP where a next vector's loads would be.
    tti!(SfpNop);
    tti!(LOAD_T2);
    tti!(SfpNop);
    tti!(ERROR);
    tti!(LOAD_Z);
    // The last vector's multiply and its store.
    tti!(SfpNop);
    tti!(SfpNop);
    tti!(SfpNop);
    tti!(SfpNop);
}

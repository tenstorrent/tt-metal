// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Shifts of an integer tile by one amount for every lane (ckernel_sfpu_unary_shift.h). Of the C++ header's data
//! formats this is `DataFormat::Int32`: Dst is read and written as 32-bit integers (sfpi's `DataLayout::I32`, the
//! load and store format `SfpFormat::Int32` in place of the thread's configured one). The operations' init is the
//! frame's (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// sfpi's `vInt << unsigned` and `vInt >> unsigned`: `dest` takes `src` shifted by the immediate, in arithmetic
/// mode, where a shift to the right fills in with the sign bit. The compiler sets the mode for a shift to the left
/// as well.
const SHIFT_BY_IMM: u32 = SFPSHFT_ARG_IMM | SFPSHFT_ARITHMETIC | SFPSHFT_ARG_IMM_USE_VC;

/// `iterations` vectors of 32-bit integers shifted left by `shift_amt` bits (calculate_left_shift on
/// `DataFormat::Int32`). An amount of 32 or more gives zero.
pub fn left_shift(iterations: u32, shift_amt: u32) {
    let out_of_range = shift_amt >= 32;
    for _ in 0..iterations {
        tti!(SfpLoad { lreg: 0, format: SfpFormat::Int32, addr_mod: ADDR_MOD_HOLD, dst_addr: 0 });
        if out_of_range {
            // The compiler keeps the load, though nothing reads it, and stores the zero constant in place.
            tti!(SfpStore { lreg: LREG_ZERO, format: SfpFormat::Int32, addr_mod: ADDR_MOD_HOLD, dst_addr: 0 });
        } else {
            push(SfpShft { imm: shift_amt, src: 0, dest: 0, mode: SHIFT_BY_IMM });
            tti!(SfpStore { lreg: 0, format: SfpFormat::Int32, addr_mod: ADDR_MOD_HOLD, dst_addr: 0 });
        }
        tti!(NEXT_VECTOR);
    }
}

/// `iterations` vectors of signed 32-bit integers shifted right by `shift_amt` bits, the sign bit filling in
/// (calculate_right_shift on `DataFormat::Int32`). An amount of 32 or more counts as 31.
pub fn right_shift(iterations: u32, shift_amt: u32) {
    let eff = if shift_amt >= 32 { 31 } else { shift_amt };
    // SFPSHFT shifts right by a negative amount, in the 12 bits of its immediate.
    let right_by_eff = eff.wrapping_neg() & 0xfff;
    for _ in 0..iterations {
        tti!(SfpLoad { lreg: 0, format: SfpFormat::Int32, addr_mod: ADDR_MOD_HOLD, dst_addr: 0 });
        push(SfpShft { imm: right_by_eff, src: 0, dest: 0, mode: SHIFT_BY_IMM });
        tti!(SfpStore { lreg: 0, format: SfpFormat::Int32, addr_mod: ADDR_MOD_HOLD, dst_addr: 0 });
        tti!(NEXT_VECTOR);
    }
}

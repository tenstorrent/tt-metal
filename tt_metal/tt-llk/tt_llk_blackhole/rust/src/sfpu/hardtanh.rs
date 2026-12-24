// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Hardtanh of a float tile: a clamp to a range (ckernel_sfpu_hardtanh.h). The operation's init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// `iterations` vectors clamped to `[min_val, max_val]`, both FP32 bit patterns (calculate_hardtanh, through sfpi's
/// `clamp`): the maximum with the lower bound, then the minimum with the upper.
///
/// The bounds are where the compiled kernel has them. One that a constant LReg holds is read there. Any other is
/// loaded once, into LReg 1, or the lower bound into LReg 2 when both are loaded.
pub fn calculate(iterations: u32, min_val: u32, max_val: u32) {
    let (min_const, max_const) = (const_lreg(min_val), const_lreg(max_val));
    let max_lreg = 1;
    let min_lreg = if max_const.is_some() { 1 } else { 2 };
    // The LReg the loaded bounds are copied through: the next one free.
    let copy = if min_const.is_some() || max_const.is_some() { 2 } else { 3 };
    if min_const.is_none() {
        load_float(min_lreg, min_val);
    }
    if max_const.is_none() {
        load_float(max_lreg, max_val);
    }
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // SFPSWAP's `b` (the hardware's VD) takes the minimum and `a` (VC) the maximum: LReg 0 is the maximum of the
        // first swap and the minimum of the second.
        let min = swap_operand(min_const, min_lreg, copy);
        push(SfpSwap { a: 0, b: min, mode: SWAP_MIN_MAX });
        let max = swap_operand(max_const, max_lreg, copy);
        push(SfpSwap { a: max, b: 0, mode: SWAP_MIN_MAX });
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

/// The LReg an SFPSWAP reads a bound from. SFPSWAP writes both its operands, except a constant LReg: a bound in
/// `constant` is read in place, and one loaded into `lreg` is first copied to `copy`, which the swap may overwrite.
#[inline(always)]
fn swap_operand(constant: Option<u32>, lreg: u32, copy: u32) -> u32 {
    match constant {
        Some(constant) => constant,
        None => {
            push(SfpMov { src: lreg, dest: copy, mode: MOV_ALL_LANES });
            copy
        }
    }
}

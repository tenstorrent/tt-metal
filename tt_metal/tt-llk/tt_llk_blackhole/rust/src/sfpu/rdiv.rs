// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! A constant divided by a float tile (ckernel_sfpu_rdiv.h): the tile's reciprocal times the constant.
use super::*;
use crate::llk::kernels::math_common;

/// The row counters to zero, and the reciprocal's constant (rdiv_init). Follows the frame's `init`.
pub fn init(approximation_mode: bool) {
    math_common::reset_counters();
    recip::reciprocal_init(approximation_mode);
}

/// `iterations` vectors `x` to `value / x`, `value` an FP32 bit pattern (calculate_rdiv with `RoundingMode::None`;
/// its Trunc and Floor forms are not here). The reciprocal is SFPARECIP's approximation in the approximation mode;
/// else it takes two Newton-Raphson steps for a 32-bit Dst, and one step and a rounding to BF16 for a 16-bit one.
///
/// The test compiles the C++ kernel with `value` a constant, 2.0, which the compiler makes SFPMULI's BF16 immediate:
/// a value exact as BF16 is multiplied that way here. Any other value is loaded into LReg 4 before the loop and
/// multiplied with SFPMUL. That form is this port's own, and so is the approximation mode's choice of LRegs: no
/// recorded launch of the C++ kernel has either.
pub fn calculate(iterations: u32, approximation_mode: bool, is_fp32_dest_acc_en: bool, value: u32) {
    const VALUE_LREG: u32 = 4;
    let value_is_bf16 = value & 0xffff == 0;
    if !value_is_bf16 {
        load_float(VALUE_LREG, value);
    }
    for _ in 0..iterations {
        // The input goes to LReg 1 and its reciprocal comes in LReg 0 (`recip::reciprocal_iter`).
        tti!(dst_load(1, 0));
        if approximation_mode {
            recip::reciprocal_iter(0);
        } else if is_fp32_dest_acc_en {
            recip::reciprocal_iter(2);
        } else {
            recip::reciprocal_iter(1);
            // To BF16, to the nearest. `b` is not read in this mode; the compiler puts LReg 9 there.
            tti!(SfpStochRnd {
                rounding: Rounding::Nearest,
                imm: 0,
                b: LREG_ZERO,
                src: 0,
                dest: 0,
                mode: STOCH_FP32_TO_BF16
            });
        }
        if value_is_bf16 {
            push(SfpMulI { imm: value >> 16, dest: 0, mode: MAD_NONE });
        } else {
            tti!(SfpMul { a: 0, b: VALUE_LREG, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        }
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

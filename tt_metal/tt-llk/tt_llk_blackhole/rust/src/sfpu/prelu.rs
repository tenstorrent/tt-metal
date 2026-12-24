// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! PReLU of a float tile: values below zero are multiplied by a slope (ckernel_sfpu_prelu.h). The operation's init
//! is the frame's (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

const ONE: u32 = 0x3f80_0000; // 1.0
const NEG_ONE: u32 = 0xbf80_0000; // -1.0

/// How the compiled kernel multiplies a vector by its slope. The C++ caller passes the slope as a constant, and the
/// compiler picks the multiply by the constant's value.
#[derive(Clone, Copy)]
enum Slope {
    /// 1.0: the product is the value, and no instruction is left of the multiply.
    One,
    /// -1.0: a negating SFPMOV.
    NegOne,
    /// Exact as BF16: the immediate of an SFPMULI.
    Bf16(u32),
    /// Anything else: an SFPMUL by an LReg, a constant one that holds the slope or LReg 1, loaded ahead of the loop.
    LReg(u32),
}

/// In `iterations` vectors, every value below zero is multiplied by `slope`, an FP32 bit pattern (calculate_prelu).
#[inline(never)]
pub fn calculate(iterations: u32, slope: u32) {
    // sfpi's `vFloat init = slope`: nothing is issued for it unless the multiply below needs the slope in an LReg.
    let slope = match (slope, const_lreg(slope)) {
        (ONE, _) => Slope::One,
        (NEG_ONE, _) => Slope::NegOne,
        (_, Some(constant)) => Slope::LReg(constant),
        _ if slope & 0xffff == 0 => Slope::Bf16(slope >> 16),
        _ => {
            // The compiler's load too, but for a slope exact as FP16, which it loads in one SFPLOADI.
            load_float(1, slope);
            Slope::LReg(1)
        }
    };
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // v_if (a < 0.0): the lanes where zero is greater than the value.
        tti!(SfpGt { imm: 0, src: 0, dest: LREG_ZERO, mode: SFPCMP_SET_CC });
        // a = a * slope
        match slope {
            Slope::One => {}
            Slope::NegOne => tti!(SfpMov { src: 0, dest: 0, mode: MOV_NEGATE }),
            Slope::Bf16(imm) => push(SfpMulI { imm, dest: 0, mode: MAD_NONE }),
            Slope::LReg(lreg) => push(SfpMul { a: 0, b: lreg, c: LREG_ZERO, dest: 0, mode: MAD_NONE }),
        }
        // v_endif
        tti!(ALL_LANES);
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

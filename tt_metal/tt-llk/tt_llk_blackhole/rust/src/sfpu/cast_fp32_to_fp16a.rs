// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! A float tile rounded to the precision of FP16 (ckernel_sfpu_cast_fp32_to_fp16a.h). The operation's init is the
//! frame's (`kernels::math_eltwise_unary_sfpu::init`).
//!
//! The C++ loop is unrolled by eight, and the compiler shortens the copies with a replay record. Here the four
//! instructions of a vector are issued for every vector.
use super::*;

/// `iterations` vectors rounded to FP16's ten mantissa bits, to the nearest value (cast_fp32_to_fp16a: sfpi's
/// `convert<vFloat16a>` with `RoundMode::Nearest`). The values stay FP32 in the LReg, and the store converts them to
/// the format Dst is read in.
pub fn calculate(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // The float conversions take no second operand: the compiler fills `b` with LReg 9.
        tti!(SfpStochRnd {
            rounding: Rounding::Nearest,
            imm: 0,
            b: LREG_ZERO,
            src: 0,
            dest: 0,
            mode: STOCH_FP32_TO_FP16
        });
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

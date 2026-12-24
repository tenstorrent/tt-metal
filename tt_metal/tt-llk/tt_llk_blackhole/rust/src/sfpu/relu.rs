// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The ReLU family on a float tile (ckernel_sfpu_relu.h). Their init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;

/// `iterations` vectors clamped to `[0, threshold]`, an FP32 bit pattern (_relu_max_ on floats): the minimum with
/// the threshold, then the maximum with zero.
pub fn relu_max(iterations: u32, threshold: u32) {
    set_prgm_float(LREG_PRGM1, threshold);
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        // SFPSWAP's `b` (the hardware's VD) takes the minimum and `a` (VC) the maximum; a constant LReg is not written.
        tti!(SfpSwap { a: LREG_PRGM1, b: 0, mode: SWAP_MIN_MAX });
        tti!(SfpSwap { a: 0, b: LREG_ZERO, mode: SWAP_MIN_MAX });
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

/// In `iterations` vectors, every value below `threshold`, an FP32 bit pattern, becomes the threshold (_relu_min_
/// on floats).
pub fn relu_min(iterations: u32, threshold: u32) {
    load_float(0, threshold);
    for _ in 0..iterations {
        tti!(dst_load(1, 0));
        tti!(SfpGt { imm: 0, src: 1, dest: 0, mode: SFPCMP_SET_CC });
        tti!(dst_store(0, 0));
        tti!(ALL_LANES);
        tti!(NEXT_VECTOR);
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Activation functions on a float tile (ckernel_sfpu_activations.h). Of the C++ header's set this is the
//! hardsigmoid.
use super::*;
use crate::llk::kernels::math_common;

/// The row counters to zero, and the hardsigmoid's slope and offset: 1/6 and 0.5 (hardsigmoid_init). Follows the
/// frame's `init`.
pub fn hardsigmoid_init() {
    math_common::reset_counters();
    set_prgm_float(LREG_PRGM0, 0x3e2a_aaab);
    set_prgm_float(LREG_PRGM1, 0x3f00_0000);
}

/// `iterations` vectors to `clamp(x / 6 + 0.5, 0, 1)` (calculate_activation with `ActivationType::Hardsigmoid`).
pub fn hardsigmoid(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        tti!(SfpMad { a: 0, b: LREG_PRGM0, c: LREG_PRGM1, dest: 0, mode: MAD_NONE });
        // SFPMAD's result is not there for the instruction right after it.
        tti!(SfpNop);
        // The minimum with one, then the maximum with zero (SFPSWAP: `b` takes the minimum, `a` the maximum).
        tti!(SfpSwap { a: LREG_ONE, b: 0, mode: SWAP_MIN_MAX });
        tti!(SfpSwap { a: 0, b: LREG_ZERO, mode: SWAP_MIN_MAX });
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Reciprocal square root of a float tile (ckernel_sfpu_rsqrt.h): the square root's kernel with the reciprocal asked
//! for, so the instructions are in sqrt.rs.
use super::sqrt;
use crate::llk::kernels::math_common;

/// The row counters to zero, and then the square root's init, which zeroes them again and loads the algorithm's
/// constants (rsqrt_init). Follows the frame's `init`.
pub fn init(approximation_mode: bool) {
    math_common::reset_counters();
    sqrt::init(approximation_mode);
}

/// `iterations` vectors to their reciprocal square root (calculate_rsqrt): by algorithm SQRT_10-bits in
/// approximation mode and SQRT_23-bits otherwise, and without NaN for negative values when `fast_approx`.
pub fn calculate(iterations: u32, approximation_mode: bool, is_fp32_dest_acc_en: bool, fast_approx: bool) {
    sqrt::calculate_internal(iterations, approximation_mode, is_fp32_dest_acc_en, true, fast_approx);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! Clamp of a float tile to a range (ckernel_sfpu_clamp.h). The operation's init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::unary_max_min::{float_body, load_value_param_float};
use super::*;

/// The two steps of a clamp, as `float_body`'s `IS_MAX_OP` (the C++ header's clamp mode).
const MAX: bool = true;
const MIN: bool = false;

/// `iterations` vectors clamped to `[min_val, max_val]`, both FP32 bit patterns (calculate_clamp): the maximum with
/// the lower bound, then the minimum with the upper. The two steps share programmable constant 0, so every vector
/// loads it twice, and is itself loaded and stored twice.
pub fn calculate(iterations: u32, min_val: u32, max_val: u32) {
    for _ in 0..iterations {
        load_value_param_float(min_val);
        float_body::<MAX>();
        load_value_param_float(max_val);
        float_body::<MIN>();
        tti!(NEXT_VECTOR);
    }
}

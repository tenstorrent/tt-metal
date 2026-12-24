// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

//! The maximum or minimum of a float tile and a scalar (ckernel_sfpu_unary_max_min.h). Of the C++ header's set this
//! is what the clamp (`super::clamp`) is made of: the scalar's load and the work on one vector.
use super::*;

/// Programmable constant 0 takes the scalar `value`, an FP32 bit pattern, for `float_body` to compare with
/// (load_value_param_float). LReg 0 is used on the way.
#[inline(always)]
pub fn load_value_param_float(value: u32) {
    set_prgm_float(LREG_PRGM0, value);
}

/// The vector at the row counter to its maximum (`IS_MAX_OP`) or its minimum with programmable constant 0
/// (calculate_unary_max_min_float_body); the counter stays.
#[inline(always)]
pub fn float_body<const IS_MAX_OP: bool>() {
    tti!(dst_load(0, 0));
    // SFPSWAP's `b` (the hardware's VD) is LReg 0, which takes the maximum or the minimum; `a` (VC) would take the
    // other, but a constant LReg is not written.
    if IS_MAX_OP {
        tti!(SfpSwap { a: LREG_PRGM0, b: 0, mode: SWAP_MAX_MIN });
    } else {
        tti!(SfpSwap { a: LREG_PRGM0, b: 0, mode: SWAP_MIN_MAX });
    }
    tti!(dst_store(0, 0));
}

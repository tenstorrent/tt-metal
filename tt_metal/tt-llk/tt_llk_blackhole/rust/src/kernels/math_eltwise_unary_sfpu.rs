// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! What every unary SFPU operation runs in (llk_math_eltwise_unary_sfpu.h, llk_math_eltwise_unary_sfpu_params.h,
//! sfpu/common.h): the SFPU's own configuration, and the frame around a tile's calculation. The operations
//! themselves are in `crate::llk::sfpu`; they work on the tile in Dst that `start` points the row counter at.
//!
//! Of the C++ frame's forms this is `VectorMode::None`: the operation is called once, for the whole tile.
use super::math_common;
use crate::llk::helpers::isa::*;
use crate::llk::helpers::isa_llk::*;

/// The SFPU control register to its defaults (_llk_math_eltwise_unary_sfpu_init_once_): once a kernel, before any
/// operation's own init.
#[inline(always)]
pub fn init_once() {
    tti!(SfpConfig { imm: 0, dest: SFPCONFIG_DEST_SFPU_CTRL, mode: CONFIG_IMM });
}

/// The same, and the row counters to zero (_llk_math_eltwise_unary_sfpu_init_): the init of an operation that has
/// nothing of its own to set up.
pub fn init() {
    init_once();
    math_common::reset_counters();
}

/// Points the SFPU at Dst tile `dst_index` of the section and holds it until math has written the tile
/// (sfpu::calculation_start).
#[inline(always)]
pub fn start(dst_index: u32) {
    math_common::set_dst_write_addr(dst_index);
    tti!(StallWait { stall: STALL_SFPU, wait: WAIT_MATH });
}

/// The Dst row counter back to zero for the next tile (sfpu::calculation_end).
#[inline(always)]
pub fn done() {
    math_common::clear_dst_reg_addr();
}

/// Runs `calculate` on the whole of Dst tile `dst_index` (_llk_math_eltwise_unary_sfpu_params_ with
/// `VectorMode::None`).
#[inline(always)]
pub fn apply(dst_index: u32, calculate: impl FnOnce()) {
    start(dst_index);
    calculate();
    done();
}

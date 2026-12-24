// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! What every unary SFPU operation runs in (llk_math_eltwise_unary_sfpu.h, llk_math_eltwise_unary_sfpu_params.h,
//! sfpu/common.h): the SFPU's own configuration, and the frame around a tile's calculation. The operations
//! themselves are in `crate::llk::sfpu`; they work on the tile in Dst that `start` points the row counter at.
//!
//! `apply` is the C++ frame's `_llk_math_eltwise_unary_sfpu_params_`: the whole tile in one call of the operation
//! (`VectorMode::None`), or a call per face of the tile's faces, a row of them or a column of them.
use super::math_common;
use crate::llk::helpers::hw::push;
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

/// The part of a tile an operation runs over (ckernel::VectorMode): all of it in one call of the operation, or a call
/// per face of the first row of faces, the first column of faces, or all four.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum VectorMode {
    None,
    R,
    C,
    RC,
    RcCustom,
}

impl VectorMode {
    /// From the value of the C++ enumerator.
    pub const fn from_u32(value: u32) -> VectorMode {
        match value {
            1 => VectorMode::R,
            2 => VectorMode::C,
            4 => VectorMode::RC,
            6 => VectorMode::RcCustom,
            _ => VectorMode::None,
        }
    }
}

/// The Dst row counter and its base `faces` faces on, for the next call of a per-face operation
/// (llk::sfpu::step_faces): the base moves 16 rows a face, at most 15 an instruction, and the counter restarts
/// from it.
#[inline(always)]
fn step_faces(faces: u32) {
    const CR_DST: u32 = 4;
    let mut rows = 16 * faces;
    while rows > 0 {
        let step = if rows > 15 { 15 } else { rows };
        push(SetRwc { flip: FLIP_NONE, cr: CR_DST, dst: step, srcb: 0, srca: 0, set: RWC_DST });
        rows -= step;
    }
}

/// Runs `calculate` on Dst tile `dst_index` (_llk_math_eltwise_unary_sfpu_params_): once for the whole tile, or
/// once per face of the faces `vector_mode` names, the row counter at the face's first row each time.
#[inline(always)]
pub fn apply(dst_index: u32, vector_mode: VectorMode, calculate: impl Fn()) {
    // (faces, the step between them): a row of faces is the two side by side, a column is every second face.
    let (faces, stride) = match vector_mode {
        VectorMode::RC => (4, 1),
        VectorMode::R => (2, 1),
        VectorMode::C => (2, 2),
        VectorMode::None | VectorMode::RcCustom => (0, 0),
    };
    start(dst_index);
    if faces == 0 {
        calculate();
    } else {
        for _ in 0..faces {
            calculate();
            step_faces(stride);
        }
    }
    done();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Cumulative product down the columns of a float tile (ckernel_sfpu_cumprod.h): the cumulative sum's walk over the
//! tile (cumsum.rs) with a chain of multiplies.
use super::cumsum::{scan_tile_columns, set_carried_lregs};
use super::*;
use crate::llk::kernels::math_common;

/// The row counters to zero (cumprod_init). The C++ init then records the product chain in the replay buffer
/// without running it, which issues nothing; `calculate` issues the chain. Follows the frame's `init`.
pub fn init() {
    math_common::reset_counters();
}

/// The multiplies of a pass on LReg `LREG` to `LREG + 3`: half of the chain cumprod_init records, issued where the
/// C++ replays it. Each row takes the product above it; the first row's is in the last LReg of the other half
/// (LReg 7 for LReg 0), where the pass before, or the tile before, left it. No SFPNOPs: Blackhole stalls an SFPU
/// instruction that reads the SFPMUL before it.
#[inline(always)]
fn multiply_rows<const LREG: u32>() {
    tti!(SfpMul { a: LREG, b: (LREG + 7) % 8, c: LREG_ZERO, dest: LREG, mode: MAD_NONE });
    tti!(SfpMul { a: LREG + 1, b: LREG, c: LREG_ZERO, dest: LREG + 1, mode: MAD_NONE });
    tti!(SfpMul { a: LREG + 2, b: LREG + 1, c: LREG_ZERO, dest: LREG + 2, mode: MAD_NONE });
    tti!(SfpMul { a: LREG + 3, b: LREG + 2, c: LREG_ZERO, dest: LREG + 3, mode: MAD_NONE });
}

/// The whole tile's columns to their running products, top to bottom (calculate_cumprod). `first` starts the
/// products from one; otherwise they go on from the tile of the call before.
pub fn calculate(first: bool) {
    if first {
        set_carried_lregs::<LREG_ONE>();
    }
    scan_tile_columns(multiply_rows::<0>, multiply_rows::<4>);
}

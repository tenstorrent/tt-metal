// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! An approximate sigmoid of a float tile, by the SFPU's three-segment lookup (ckernel_sfpu_sigmoid_appx.h).
use super::*;

/// The lookup's segments, each a slope and an offset as 8-bit floats (sfpi's `vLut8si(slope, offset)`): for
/// `|x| < 1`, for `1 <= |x| < 2` and for `2 <= |x|`.
const SEGMENT_BELOW_1: u32 = 0x3dff; // 0.22656, 0.0
const SEGMENT_BELOW_2: u32 = 0x21d8; // 0.26562, -0.04687
const SEGMENT_FROM_2: u32 = 0xff10; // 0.0, 0.5

/// The value the lookup's odd function is raised by, as SFPADDI's BF16 immediate.
const HALF: u32 = 0x3f00; // 0.5

/// The lookup's segments into LReg 0 to 2, where SFPLUT reads them (sigmoid_appx_init).
pub fn init() {
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::UInt16, imm: SEGMENT_BELOW_1 });
    tti!(SfpLoadI { lreg: 1, format: ImmFormat::UInt16, imm: SEGMENT_BELOW_2 });
    tti!(SfpLoadI { lreg: 2, format: ImmFormat::UInt16, imm: SEGMENT_FROM_2 });
}

/// `iterations` vectors to `sign(x) * (slope * |x| + offset) + 0.5` (calculate_sigmoid_appx). SFPLUT looks up
/// LReg 3, so that is where a vector is loaded.
pub fn calculate(iterations: u32) {
    for _ in 0..iterations {
        tti!(dst_load(3, 0));
        tti!(SfpLut { lreg: 3, mode: SFPLUT_SGN_RETAIN, dst_addr: 0 });
        tti!(SfpAddI { imm: HALF, dest: 3, mode: MAD_NONE });
        tti!(dst_store(3, 0));
        tti!(NEXT_VECTOR);
    }
}

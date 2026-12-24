// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Absolute value of a float tile (ckernel_sfpu_abs.h, ckernel_sfpu_abs_bf16.h). The operation's init is the frame's
//! (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;
use crate::llk::helpers::defs::format;
use crate::llk::kernels::math_common;

/// Whether the SFPU reads Dst as BF16 (bf16_dest_abs): the formats the whole-tile BF16 form below is fitted on.
fn bf16_dest() -> bool {
    matches!(math_common::srcb_format(), format::FLOAT16_B | format::BFP8_B | format::BFP4_B | format::BFP2_B)
}

/// `iterations` vectors to their absolute value (calculate_abs).
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool) {
    if !is_fp32_dest_acc_en && iterations == 32 && bf16_dest() {
        calculate_bf16_tile();
        return;
    }
    for _ in 0..iterations {
        tti!(dst_load(0, 0));
        tti!(SfpAbs { imm: 0, src: 0, dest: 0, mode: SFPABS_FLOAT });
        tti!(dst_store(0, 0));
        tti!(NEXT_VECTOR);
    }
}

/// A whole BF16 tile (calculate_abs_bf16): two vectors at a time through LReg 0 and 1, sixteen times. The C++
/// kernel records the six instructions of a pair in the replay buffer and plays them for the other fifteen pairs.
#[inline(never)]
fn calculate_bf16_tile() {
    const NEXT_PAIR: IncRwc = IncRwc { cr: 0, d: 4, b: 0, a: 0 };
    for _ in 0..16 {
        tti!(dst_load(0, 0));
        tti!(dst_load(1, 1));
        tti!(SfpAbs { imm: 0, src: 0, dest: 0, mode: SFPABS_FLOAT });
        tti!(SfpAbs { imm: 0, src: 1, dest: 1, mode: SFPABS_FLOAT });
        tti!(dst_store(0, 0));
        tti!(dst_store(1, 1));
        tti!(NEXT_PAIR);
    }
}

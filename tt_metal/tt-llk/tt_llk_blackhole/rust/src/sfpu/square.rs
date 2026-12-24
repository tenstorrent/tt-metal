// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Square of a float tile (ckernel_sfpu_square.h).
use super::*;
use crate::llk::helpers::addr_mod::{ADDR_MOD_NEXT_VECTOR, Math};
use crate::llk::kernels::math_common;

/// The row counters to zero, and the constants the rounding below adds: 1 and 0x7fff (square_init). Follows the
/// frame's `init_once`.
pub fn init() {
    math_common::reset_counters();
    set_prgm_uint16(LREG_PRGM0, 1);
    set_prgm_uint16(LREG_PRGM1, 0x7fff);
}

/// A shift right by 16 bits, as SFPSHFT's 12-bit immediate.
const RIGHT_16: u32 = (-16i32 as u32) & 0xfff;

/// LReg `$r`, an FP32 value, rounded to the nearest BF16, ties to even, for a store that truncates to 16 bits
/// (float32_to_bf16_rne_for_16b_store): the bits plus 0x7fff plus bit 16. LReg 2 is used on the way.
macro_rules! round_to_bf16 {
    ($r:expr) => {
        tti!(SfpShft { imm: RIGHT_16, src: $r, dest: 2, mode: SFPSHFT_ARG_IMM | SFPSHFT_ARG_IMM_USE_VC });
        tti!(SfpAnd { imm: 2, src: LREG_PRGM0, dest: 2, mode: SFPAND_USE_VB });
        tti!(SfpIAdd { imm: 0, src: LREG_PRGM1, dest: $r, mode: IADD_CC_NONE });
        tti!(SfpIAdd { imm: 0, src: 2, dest: $r, mode: IADD_CC_NONE });
    };
}

/// `iterations` vectors squared, two at a time (calculate_square); `iterations` must be even. With a 16-bit Dst the
/// products are rounded first.
pub fn calculate(iterations: u32, is_fp32_dest_acc_en: bool) {
    llk_assert!(iterations % 2 == 0);
    // The second store of a pair steps the row counter past both vectors.
    set_addr_mod!(ADDR_MOD_NEXT_VECTOR, Math { dest_incr: 4, ..Math::HOLD });
    for _ in 0..iterations / 2 {
        tti!(dst_load(1, 0));
        tti!(dst_load(0, 1));
        tti!(SfpMul { a: 1, b: 1, c: LREG_ZERO, dest: 1, mode: MAD_NONE });
        tti!(SfpMul { a: 0, b: 0, c: LREG_ZERO, dest: 0, mode: MAD_NONE });
        if !is_fp32_dest_acc_en {
            round_to_bf16!(1);
            round_to_bf16!(0);
        }
        tti!(dst_store(1, 0));
        tti!(SfpStore { lreg: 0, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 2 });
    }
    // The modifier back to the value the other kernels rely on.
    set_addr_mod!(ADDR_MOD_NEXT_VECTOR, Math { dest_incr: 2, ..Math::HOLD });
}

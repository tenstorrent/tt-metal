// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Softshrink of a float tile: values move λ towards zero, and those within λ of it become zero
//! (ckernel_sfpu_softshrink.h). The operation's init is the frame's (`kernels::math_eltwise_unary_sfpu::init`).
use super::*;
use crate::llk::helpers::addr_mod::ADDR_MOD_NEXT_VECTOR;

/// SFPCOMPC: the lanes of the compare before it off and the others on (sfpi's `v_elseif` and `v_else`).
const OTHER_LANES: SfpCompC = SfpCompC { imm: 0, src: 0, dest: 0, mode: 0 };

/// `iterations` vectors to `x - lambda` where `x > lambda`, `x + lambda` where `x < -lambda` and zero elsewhere;
/// `lambda` is an FP32 bit pattern (calculate_softshrink).
///
/// The result starts as zero in every lane and each arm overwrites its own lanes. There is one store a vector, and
/// it steps the row counter to the next one (address modifier 6). The compiled kernel has two forms: a λ that is
/// exact as BF16 is added as SFPADDI's immediate, any other from its LReg, and the LRegs are allotted differently.
pub fn calculate(iterations: u32, lambda: u32) {
    if lambda & 0xffff == 0 {
        // λ in LReg 1 and -λ in LReg 2, for the compares.
        load_float(1, lambda);
        tti!(SfpMov { src: 1, dest: 2, mode: MOV_NEGATE });
        // λ and -λ as BF16, for SFPADDI.
        let add_lambda = lambda >> 16;
        let sub_lambda = add_lambda ^ 0x8000;
        for _ in 0..iterations {
            tti!(dst_load(3, 0));
            tti!(SfpGt { imm: 0, src: 1, dest: 3, mode: SFPCMP_SET_CC });
            // The zero goes to the lanes the compare turned off as well.
            tti!(SfpMov { src: LREG_ZERO, dest: 0, mode: MOV_ALL_LANES });
            tti!(SfpMov { src: 3, dest: 0, mode: MOV_NONE });
            // No SFPNOP after either add: the instruction that follows it does not read the sum.
            push(SfpAddI { imm: sub_lambda, dest: 0, mode: MAD_NONE });
            tti!(OTHER_LANES);
            tti!(SfpGt { imm: 0, src: 3, dest: 2, mode: SFPCMP_SET_CC });
            tti!(SfpMov { src: 3, dest: 0, mode: MOV_NONE });
            push(SfpAddI { imm: add_lambda, dest: 0, mode: MAD_NONE });
            tti!(ALL_LANES);
            tti!(SfpStore { lreg: 0, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 });
        }
    } else {
        // λ in LReg 2 and -λ in LReg 3.
        load_float(2, lambda);
        tti!(SfpMov { src: 2, dest: 3, mode: MOV_NEGATE });
        for _ in 0..iterations {
            tti!(dst_load(0, 0));
            tti!(SfpGt { imm: 0, src: 2, dest: 0, mode: SFPCMP_SET_CC });
            // The zero goes to the lanes the compare turned off as well.
            tti!(SfpMov { src: LREG_ZERO, dest: 1, mode: MOV_ALL_LANES });
            // x - λ: the product 1 * λ negated, plus x. As above, no SFPNOP follows either add.
            tti!(SfpAdd { a: LREG_ONE, b: 2, c: 0, dest: 1, mode: MAD_NEGATE_A });
            tti!(OTHER_LANES);
            tti!(SfpGt { imm: 0, src: 0, dest: 3, mode: SFPCMP_SET_CC });
            tti!(SfpAdd { a: LREG_ONE, b: 0, c: 2, dest: 1, mode: MAD_NONE });
            tti!(ALL_LANES);
            tti!(SfpStore { lreg: 1, format: SfpFormat::SrcB, addr_mod: ADDR_MOD_NEXT_VECTOR, dst_addr: 0 });
        }
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "llk_defs.h"

// MATH for an elementwise multiply of SrcA values by per-row TF32 scales in SrcB, COL-broadcast, into 16-bit DEST
// (pairs with llk_unpack_AB_scale_rows.h). The scales use HiFi2's two fidelity phases: phase 2 (high A x low 4 B bits)
// accumulates before phase 0 (high A x high 7 B bits), so the high contribution is not rounded before the low one is
// added. Call these from the MATH thread.

namespace ckernel
{

// Scratch path, after the stock COL-broadcast ELWMUL init at HiFi2: start at fidelity phase 2 and step two phases per
// MOP pass (ADDR_MOD_2), clearing SrcA and SrcB.
inline void _llk_math_eltwise_mul_scale_rows_init_()
{
    TT_SETC16(FIDELITY_BASE_Phase_ADDR32, 2u);
    // Converted E4M3 fits high A. TF32 scales use high B (7 bits) and
    // low B (4 bits). Accumulate low B first to avoid rounding the high
    // contribution before adding the low one in 16-bit DEST.
    addr_mod_t {.srca = {.incr = 0, .clr = 1}, .srcb = {.incr = 0, .clr = 1}, .dest = {.incr = 0, .clr = 0, .cr = 1}, .fidelity = {.incr = 2}}.set(ADDR_MOD_2);
}

// Scratch path: four tiles, each half tile (32 DEST rows) multiplied twice through the stock ELWMUL MOP; SrcB is freed
// once per half.
inline void _llk_math_eltwise_mul_scale_rows_block4_()
{
    for (std::uint32_t half = 0; half < 2u; ++half)
    {
        for (std::uint32_t tile = 0; tile < 4u; ++tile)
        {
            math::clear_dst_reg_addr();
            TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base() + tile * 64u + half * 32u);
            ckernel_template::run();
            ckernel_template::run();
        }
        TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, 0);
    }
    math::clear_dst_reg_addr();
}

// One-pass path: the FPU reads SrcA's widened FP8 as srca_format (implied SrcA format off), starting at fidelity phase
// 2. The MOP runs 4 dvalids x 8 row groups x 2 phases per 4-tile block, writing the fast-tilize DEST layout (8 data
// rows, then 8 gap rows the strided pack skips); each dvalid frees both banks.
inline void _llk_math_eltwise_mul_scale_rows_one_pass_init_(const std::uint32_t srca_format)
{
    TTI_SETC16(CLR_DVALID_SrcA_Disable_ADDR32, 0);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
    TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 1);
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(srca_format);
    // Phase 2 (high A x low 4 B bits) then phase 0 (high A x high 7 B bits) into the zeroed BF16 DEST, as the
    // scratch path's _llk_math_eltwise_mul_scale_rows_init_ orders them.
    TT_SETC16(FIDELITY_BASE_Phase_ADDR32, 2u);
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}, .fidelity = {.incr = 2}}.set(ADDR_MOD_0);
    // Fast-tilize DEST layout: 8 data rows, then 8 gap rows the strided pack skips.
    addr_mod_t {.srca = {.incr = 8}, .srcb = {.incr = 8}, .dest = {.incr = 16}, .fidelity = {.incr = 0, .clr = 1}}.set(ADDR_MOD_1);
    // One run per 4-tile block: 4 dvalids x 8 row groups x 2 phases; each dvalid frees both banks.
    ckernel_template tmp(4u, 8u, TT_OP_ELWMUL(0, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_0, 0), TT_OP_ELWMUL(0, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_1, 0));
    tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB));
    tmp.program();
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
}

// One-pass path: one 4-tile block into DEST from tile 0.
inline void _llk_math_eltwise_mul_scale_rows_one_pass_block_()
{
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    ckernel_template::run();
    math::clear_dst_reg_addr();
}

// One-pass path: implied SrcA format back on, as the LLK leaves it (the explicit SrcA format is then ignored), and
// fidelity phase 0. Reconfigure the math formats after it.
inline void _llk_math_eltwise_mul_scale_rows_one_pass_uninit_()
{
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
    // Implied formats back on, as the LLK leaves them; the explicit SrcA format is then ignored.
    TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 0);
    TT_SETC16(FIDELITY_BASE_Phase_ADDR32, 0u);
}

} // namespace ckernel

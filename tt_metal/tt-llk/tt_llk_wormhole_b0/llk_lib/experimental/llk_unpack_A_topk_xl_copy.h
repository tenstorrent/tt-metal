// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// TopK-XL copy: single UNPACR (unpack_srca_to_dest encoding) per tile run for FP32 and 16-bit
// unpack-to-dest — no MOP wrapper — instead of face-by-face loops from stock _llk_unpack_A_mop_config_.

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cunpack_common.h"
#include "llk_assert.h"
#include "llk_unpack_common.h"

using namespace ckernel::unpacker;

namespace ckernel
{

// SrcA = -inf and SrcB = 0, both valid: math's ELWADD datacopy then writes a full tile of -inf padding.
inline void clear_srca_neginf_srcb_zero_set_dvalid()
{
    TTI_UNPACR_NOP(p_srcs::SrcA, p_unpacr_nop::UNP_NEGINFSRC);
    TTI_UNPACR_NOP(p_srcs::SrcA, p_unpacr_nop::UNP_SET_DVALID);
    TTI_UNPACR_NOP(p_srcs::SrcB, p_unpacr_nop::UNP_ZEROSRC);
    TTI_UNPACR_NOP(p_srcs::SrcB, p_unpacr_nop::UNP_SET_DVALID);
}

inline void _llk_unpack_topk_xl_copy_init_(const std::uint32_t unpack_src_format, const std::uint32_t unpack_dst_format)
{
    static constexpr std::uint32_t unpack_srca =
        TT_OP_UNPACR(p_srcs::SrcA, 0b0 /*Z inc*/, 0, 0, 0, 1 /* Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    static constexpr std::uint32_t unpack_srca_to_dest =
        TT_OP_UNPACR(p_srcs::SrcA, 0b0 /*Z inc*/, 0, 0, 0, 1 /* Set OvrdThreadId*/, 0 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    static constexpr std::uint32_t clear_srca_to_neginf = TT_OP_UNPACR_NOP(p_srcs::SrcA, p_unpacr_nop::UNP_NEGINFSRC);
    static constexpr std::uint32_t clear_srcb           = TT_OP_UNPACR_NOP(p_srcs::SrcB, p_unpacr_nop::UNP_ZEROSRC);
    static constexpr std::uint32_t set_srcb_dvalid      = TT_OP_UNPACR_NOP(p_srcs::SrcB, p_unpacr_nop::UNP_SET_DVALID);
    if (is_32bit_input(unpack_src_format, unpack_dst_format))
    {
        ckernel_template tmp(1, 1, unpack_srca_to_dest);
        tmp.program();
    }
    else
    {
        // The -inf clear must precede the partial SrcA unpack: the lanes it leaves unwritten are the padding.
        ckernel_template tmp(1, 1, clear_srcb, set_srcb_dvalid);
        tmp.set_start_op(clear_srca_to_neginf);
        tmp.set_end_op(unpack_srca);
        tmp.program();
    }
}

// Minimal unpack-to-dest execute path for TopK-XL copy (one TTI_UNPACR per tile).
inline void _llk_unpack_topk_xl_copy_(
    const std::uint32_t address, const std::uint32_t unpack_src_format, const std::uint32_t unpack_dst_format, const std::uint32_t elements_this_tile)
{
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);

    volatile std::uint32_t tt_reg_ptr *cfg = get_cfg_pointer();

    wait_for_next_context(2);

    const std::uint32_t upk0_reg = (unp_cfg_context == 0) ? THCON_SEC0_REG3_Base_address_ADDR32 : THCON_SEC0_REG3_Base_cntx1_address_ADDR32;
    cfg[upk0_reg]                = address;

    semaphore_post(semaphore::UNPACK_SYNC);

    if (elements_this_tile == 0)
    {
        // Zero-element tile: clear SrcA to -inf so math datacopy writes full -inf padding.
        // This avoids SETADC underflow behavior and avoids reading source tile data.
        clear_srca_neginf_srcb_zero_set_dvalid();

        t6_semaphore_get(semaphore::UNPACK_SYNC);
        switch_config_context(unp_cfg_context);
        return;
    }

    if (is_32bit_input(unpack_src_format, unpack_dst_format))
    {
        if (elements_this_tile < 1024)
        {
            // clear to -inf first for padding
            clear_srca_neginf_srcb_zero_set_dvalid();
        }
        set_dst_write_addr(unp_cfg_context, unpack_dst_format);
        wait_for_dest_available();
    }

    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);

    // Run MOP
    ckernel::ckernel_template::run();

    if (is_32bit_input(unpack_src_format, unpack_dst_format))
    {
        unpack_to_dest_tile_done(unp_cfg_context, unpack_dst_format);
    }

    // T6::SEMGET for context release, after unpack_to_dest_tile_done's config writes so that
    // configure_unpack_AB's wait_for_idle also waits for them
    t6_semaphore_get(semaphore::UNPACK_SYNC);

    switch_config_context(unp_cfg_context);
}

} // namespace ckernel

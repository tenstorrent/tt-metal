// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cunpack_common.h"
#include "llk_assert.h"
#include "llk_unpack_A.h"

using namespace ckernel;
using namespace ckernel::unpacker;

template <std::uint32_t num_tiles, BroadcastType BType>
inline void _llk_unpack_A_bcast_dest_reuse_mop_config_(const bool transpose_of_faces, const std::uint32_t num_faces)
{
    static_assert(BType == BroadcastType::SCALAR || BType == BroadcastType::COL, "bcast_dest_reuse supports BroadcastType::SCALAR and BroadcastType::COL only");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    static constexpr std::uint32_t unpack_srca =
        TT_OP_UNPACR(p_srcs::SrcA, 0b1 /*Z inc*/, 0, 0, 0, 1 /* Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);

    // Wormhole B0 hardware errata: UNP_ZEROSRC and UNP_SET_DVALID cannot be combined in a single
    // UNPACR_NOP (unlike Blackhole's 9-arg UNPACR_NOP). Record the 2-instruction pair at replay
    // slots [0..1], matching _llk_unpack_A_mop_config_.
    TTI_REPLAY(0, 2, 0, 1);
    TTI_UNPACR_NOP(p_srcs::SrcB, p_unpacr_nop::UNP_ZEROSRC);
    TTI_UNPACR_NOP(p_srcs::SrcB, p_unpacr_nop::UNP_SET_DVALID);
    static constexpr std::uint32_t unpack_srcb_zerosrc_set_dvalid = TT_OP_REPLAY(0, 2, 0, 0);

    if (num_faces == 1)
    {
        constexpr std::uint32_t outerloop = 1;
        constexpr std::uint32_t innerloop = num_tiles;
        ckernel_template tmp(outerloop, innerloop, unpack_srca);
        tmp.set_start_op(unpack_srcb_zerosrc_set_dvalid);
        tmp.program();
    }
    else if (transpose_of_faces)
    {
        LLK_ASSERT(num_tiles == 1, "bcast_dest_reuse transpose path supports num_tiles==1 only");
        LLK_ASSERT(num_faces == 4, "bcast_dest_reuse transpose path supports num_faces==4 only");
        // Occupy replay slots [2..6] so start_op's slots [0..1] are preserved.
        constexpr std::uint32_t replay_buf_start = 2;
        constexpr std::uint32_t replay_buf_len   = 5;
        TTI_REPLAY(replay_buf_start, replay_buf_len, 0, 1);
        TTI_UNPACR(p_srcs::SrcA, 0b10, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1); // face 0 (z=0->2)
        TTI_UNPACR(p_srcs::SrcA, 0b10, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1); // face 2 (z=2->4)
        TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 1, 0b0001);                                       // srcA ch0_z = 1
        TTI_UNPACR(p_srcs::SrcA, 0b10, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1); // face 1 (z=1->3)
        TTI_UNPACR(p_srcs::SrcA, 0b10, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1); // face 3 (z=3->5)
        constexpr std::uint32_t outerloop = 1;
        constexpr std::uint32_t innerloop = 1;
        ckernel_template tmp(outerloop, innerloop, TT_OP_REPLAY(replay_buf_start, replay_buf_len, 0, 0));
        tmp.set_start_op(unpack_srcb_zerosrc_set_dvalid);
        tmp.program();
    }
    else
    {
        constexpr std::uint32_t outerloop = 1;
        const std::uint32_t innerloop     = num_tiles * num_faces / 2;
        ckernel_template tmp(outerloop, innerloop, unpack_srca, unpack_srca);
        tmp.set_start_op(unpack_srcb_zerosrc_set_dvalid);
        tmp.program();
    }
}

/**
 * @brief Initialize unpacker A for bcast dest-reuse (`SCALAR` or `COL`, `num_tiles` per `_llk_unpack_A_`).
 * @note Pairs with @ref _llk_math_bcast_dest_reuse_init_ on the math thread and @ref _llk_unpack_A_
 *       with `<BType, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>`.
 */
template <std::uint32_t num_tiles, BroadcastType BType>
inline void _llk_unpack_A_bcast_dest_reuse_init_(
    const std::uint32_t transpose_of_faces          = 0,
    const std::uint32_t within_face_16x16_transpose = 0,
    const std::uint32_t face_r_dim                  = FACE_R_DIM,
    const std::uint32_t num_faces                   = 4)
{
    static_assert(BType == BroadcastType::SCALAR || BType == BroadcastType::COL, "bcast_dest_reuse supports BroadcastType::SCALAR and BroadcastType::COL only");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    // Set transpose register to prevent state pollution
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(within_face_16x16_transpose);

    // Real UNPACRs read L1 on SrcA only (SrcB gets a ZEROSRC NOP), so program x_end on UNP_A.
    static_assert(
        _llk_unpack_A_address_on_unpacker_A_<BType, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB, false>(),
        "bcast_dest_reuse unpack: the X span is programmed on unpacker A, so the operand address must be routed there too");
    config_unpacker_x_end<p_setadc::UNP_A>(face_r_dim);

    _llk_unpack_A_bcast_dest_reuse_mop_config_<num_tiles, BType>(transpose_of_faces > 0, num_faces);
}

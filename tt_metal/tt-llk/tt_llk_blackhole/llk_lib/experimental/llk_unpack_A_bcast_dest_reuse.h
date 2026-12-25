// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cunpack_common.h"
#include "hal/cfg.h"
#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/unpack.h"
#include "llk_assert.h"
#include "llk_unpack_A.h"

using namespace ckernel;
using namespace ckernel::unpacker;

template <std::uint32_t num_tiles, BroadcastType BType>
inline void _llk_unpack_A_bcast_dest_reuse_mop_config_(const bool transpose_of_faces, const std::uint32_t num_faces)
{
    static_assert(BType == BroadcastType::SCALAR || BType == BroadcastType::COL, "bcast_dest_reuse supports BroadcastType::SCALAR and BroadcastType::COL only");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    static constexpr std::uint32_t unpack_srcb_set_dvalid =
        hal::unpack::Unpacker1.operation().clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();

    if (num_faces == 1)
    {
        constexpr std::uint32_t outerloop = 1;
        constexpr std::uint32_t innerloop = num_tiles;
        hal::mop::program(hal::mop::loop(outerloop, unpack_srcb_set_dvalid, hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srca)));
    }
    else if (transpose_of_faces)
    {
        LLK_ASSERT(num_tiles == 1, "bcast_dest_reuse transpose path supports num_tiles==1 only");
        LLK_ASSERT(num_faces == 4, "bcast_dest_reuse transpose path supports num_faces==4 only");
        constexpr hal::replay::BufferRange replay_range {0 /*start*/, 5 /*count*/};
        hal::replay::record<replay_range>(
            []
            {
                hal::unpack::Unpacker0.transfer<hal_lib::unpack_A::unpack_srca_z2>(); // face 0 (z=0->2)
                hal::unpack::Unpacker0.transfer<hal_lib::unpack_A::unpack_srca_z2>(); // face 2 (z=2->4)
                hal::run(hal_lib::unpack_A::srca_set_z_1);                            // srcA ch0_z = 1
                hal::unpack::Unpacker0.transfer<hal_lib::unpack_A::unpack_srca_z2>(); // face 1 (z=1->3)
                hal::unpack::Unpacker0.transfer<hal_lib::unpack_A::unpack_srca_z2>(); // face 3 (z=3->5)
            });
        constexpr std::uint32_t outerloop = 1;
        constexpr std::uint32_t innerloop = 1;
        hal::mop::program(hal::mop::loop(outerloop, unpack_srcb_set_dvalid, hal::mop::loop(innerloop, hal::replay::get_operation<replay_range>())));
    }
    else
    {
        constexpr std::uint32_t outerloop = 1;
        const std::uint32_t innerloop     = num_tiles * num_faces / 2;
        hal::mop::program(
            hal::mop::loop(outerloop, unpack_srcb_set_dvalid, hal::mop::loop(innerloop, hal_lib::unpack_A::unpack_srca, hal_lib::unpack_A::unpack_srca)));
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
    namespace cfg = hal::cfg;
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0>(within_face_16x16_transpose);

    // Real UNPACRs read L1 on SrcA only (SrcB gets a ZEROSRC NOP), so program x_end on UNP_A.
    static_assert(
        _llk_unpack_A_address_on_unpacker_A_<BType, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB, false>(),
        "bcast_dest_reuse unpack: the X span is programmed on unpacker A, so the operand address must be routed there too");
    hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(face_r_dim);

    _llk_unpack_A_bcast_dest_reuse_mop_config_<num_tiles, BType>(transpose_of_faces > 0, num_faces);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cunpack_common.h"
#include "llk_unpack_common.h"

// Unpack side of the DSA indexer's scorer streams: the weighted head sum over a DEST batch of qk tiles, and the
// continuation of a K stream that sdpa_custom_mm's unpack MOP started. Unpack thread only.

namespace ckernel
{

// weighted_reduce_unpack_impl for a DEST batch of n qk tiles: qk tile i (faces 2i and 2i + 1 past address_a) into
// SrcA, the weights at address_b into SrcB with the first tile only (the math clears only SrcA until the last tile).
// One config context: each face-1 read steps the L1 face counter. Addresses in CB read-pointer units.
inline void _llk_unpack_weighted_reduce_batch_(const std::uint32_t address_a, const std::uint32_t address_b, const std::uint32_t n)
{
    volatile std::uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(address_a, address_b, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
#pragma GCC unroll 1
    for (std::uint32_t i = 0; i < n; ++i)
    {
        if (i != 0)
        {
            TTI_SETADCZW(0b001, 0, 0, 0, 0, 0b0100);
        }
        TTI_UNPACR(p_srcs::SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        if (i == 0)
        {
            TTI_UNPACR(p_srcs::SrcB, 0b00000000, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        }
        TTI_UNPACR(p_srcs::SrcA, 0b00000001, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
}

// One more chunk of a K stream: the programmed custom_mm unpack MOP over kt_tiles K tiles, which leaves the K base one
// chunk on. last: the stream's last chunk, which drains and releases the config context before the next unpack writes
// the unpacker's addresses. Ends with the address counters reset.
template <std::uint32_t kt_tiles>
inline void _llk_unpack_sdpa_custom_mm_next_chunk_(const bool last)
{
    if (last)
    {
        semaphore_post(semaphore::UNPACK_SYNC);
    }
    TT_MOP(0, kt_tiles - 1, 0);
    if (last)
    {
        t6_semaphore_get(semaphore::UNPACK_SYNC);
        wait_for_next_context(1);
        reset_config_context();
    }
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);
}

} // namespace ckernel

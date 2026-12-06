// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "cunpack_common.h"

// Unpack of the DSA indexer's four-query QK: two pairs' [16, 32] Q tiles into one SrcB bank (pair 0 at rows 0..31
// through address context 0, pair 1 at rows 32..63 through context 1) and K tiles into SrcA. Unpack thread only.
//
// A QK unpack runs _llk_unpack_indexer_qk_begin_ (or _resident_begin_), then its Q and K reads, then
// _llk_unpack_indexer_qk_end_. SrcB rows step 16 per count and wrap at 64: 0 -> 32 -> 16 -> 48 -> 0 puts each pair's
// face f at row 32 p + 16 f. The face counter moves only after pair 1's read of a face.

namespace ckernel
{

// Both pairs' Q faces for one K tile into a SrcB bank, pair 1 through the second address context; the last read sets
// the bank valid.
inline __attribute__((always_inline)) void _llk_unpack_indexer_qk_quad_q_()
{
    TTI_UNPACR_COMMON(p_srcs::SrcB, 0b00100000, 0);
    TTI_UNPACR_COMMON_EXPLICIT_CONTEXT(p_srcs::SrcB, 0b00110001, 1, 0);
    TTI_UNPACR_COMMON(p_srcs::SrcB, 0b00100000, 0);
    TTI_UNPACR_COMMON_EXPLICIT_CONTEXT(p_srcs::SrcB, 0b00010001, 1, 1);
}

// Sets the Q bases of both pairs (q0_address, q1_address), the K base (k_address) and the K stride the SrcA reads step
// by (k_stride), all in CB read-pointer units (fifo_rd_ptr - 1) and bytes / 16, then hands the config to the unpacker.
inline void _llk_unpack_indexer_qk_begin_(
    const std::uint32_t q0_address, const std::uint32_t q1_address, const std::uint32_t k_address, const std::uint32_t k_stride)
{
    volatile std::uint32_t* cfg = get_cfg_pointer();

    wait_for_next_context(1);
    reset_config_context();
    cfg[THCON_SEC1_REG3_Base_address_ADDR32]       = q0_address;
    cfg[THCON_SEC1_REG3_Base_cntx1_address_ADDR32] = q1_address;
    cfg[THCON_SEC0_REG3_Base_address_ADDR32]       = k_address;
    cfg[SCRATCH_SEC0_val_ADDR32]                   = k_stride;
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
}

// _llk_unpack_indexer_qk_begin_ for one pass of a Q-resident K batch. first_pass: the batch's first pass, which also
// sets what every pass of the batch reads the same (both Q bases and the K stride); later passes keep them. k_address
// is this pass's K tile.
inline void _llk_unpack_indexer_qk_resident_begin_(
    const bool first_pass, const std::uint32_t q0_address, const std::uint32_t q1_address, const std::uint32_t k_stride, const std::uint32_t k_address)
{
    volatile std::uint32_t* cfg = get_cfg_pointer();

    wait_for_next_context(1);
    reset_config_context();
    if (first_pass)
    {
        cfg[THCON_SEC1_REG3_Base_address_ADDR32]       = q0_address;
        cfg[THCON_SEC1_REG3_Base_cntx1_address_ADDR32] = q1_address;
        cfg[SCRATCH_SEC0_val_ADDR32]                   = k_stride;
    }
    cfg[THCON_SEC0_REG3_Base_address_ADDR32] = k_address;
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
}

// Points unpacker 1's L1 face counter at Q face `face` of both address contexts.
inline void _llk_unpack_indexer_qk_set_q_face_(const std::uint32_t face)
{
    TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Z, face);
}

// One K tile into SrcA, then the K base steps by the K stride. spaced: a NOP after the step, for back-to-back K reads.
template <bool spaced>
inline __attribute__((always_inline)) void _llk_unpack_indexer_qk_k_tile_()
{
    TTI_UNPACR_COMMON(p_srcs::SrcA, 0b00000000, 1);
    TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 0, THCON_SEC0_REG3_Base_address_ADDR32);
    if constexpr (spaced)
    {
        TTI_NOP;
    }
}

// Ends a QK unpack: releases the config context and resets the unpacker address counters.
inline void _llk_unpack_indexer_qk_end_()
{
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    wait_for_next_context(1);
    reset_config_context();
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);
}

} // namespace ckernel

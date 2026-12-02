// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#include "lltt.h"
#include "sfpi.h"
#include "sfpu/experimental/ckernel_wh_replay.h"

namespace ckernel
{
namespace sfpu
{

//**************************************************************
// SFPU SDPA REDUCE MAX ROW IMPLEMENTATION
//**************************************************************
namespace sdpa_reduce_row
{
// WH: instructions carry a 2-bit addr_mode; ADDR_MOD_7 / ADDR_MOD_5 are slots 3 / 1 of the upper bank, which the
// reduce functions select (ADDR_MOD_SET_Base) for their duration and release before returning (the FPU ops around
// them use the lower bank).
constexpr std::uint8_t ZERO_ADDR_MOD_CFG        = ADDR_MOD_7;
constexpr std::uint8_t TILE_OFFSET_ADDR_MOD_CFG = ADDR_MOD_5;
constexpr std::uint8_t ZERO_ADDR_MOD            = ADDR_MOD_7 & 0x3;
constexpr std::uint8_t TILE_OFFSET_ADDR_MOD     = ADDR_MOD_5 & 0x3;

inline void upper_addr_mod_bank(const bool on)
{
    TTI_SETC16(ADDR_MOD_SET_Base_ADDR32, on ? 1 : 0);
    if (!on)
    {
        // On Wormhole the SDPA SFPU runs on the math thread: leave the DEST RWC at 0 for the FPU ops that follow.
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    }
}

// WH: the math thread splits its replay buffer: slots 0..15 for the SFPU, 16..31 (math::replay_buf_offset) for the FPU.
constexpr std::uint32_t replay_start = 0;
} // namespace sdpa_reduce_row

inline void sfpu_sdpa_reduce_row_subblock_8x32_configure_addrmod()
{
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 0},
    }
        .set(sdpa_reduce_row::ZERO_ADDR_MOD_CFG);
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 16},
    }
        .set(sdpa_reduce_row::TILE_OFFSET_ADDR_MOD_CFG);
}

template <PoolType pool_type, std::uint32_t lreg_a, std::uint32_t lreg_b>
inline void reduce_lregs_instr()
{
    if constexpr (pool_type == PoolType::MAX)
    {
        TTI_SFPSWAP(0 /*unused*/, lreg_a /*lreg_src_c*/, lreg_b /*lreg_dest*/, p_sfpswap::ALL_ROWS_MAX /*instr_mod1*/);
    }
    else
    {
        TTI_SFPADD(lreg_a, p_sfpu::LCONST_1, lreg_b, lreg_a, 0);
    }
}

template <PoolType pool_type>
inline void reduce_row_8x32_instrs()
{
    TTI_SFPLOAD(p_sfpu::LREG1, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 0);
    reduce_lregs_instr<pool_type, p_sfpu::LREG0, p_sfpu::LREG1>();
    TTI_SFPLOAD(p_sfpu::LREG3, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 4);
    reduce_lregs_instr<pool_type, p_sfpu::LREG2, p_sfpu::LREG3>();
    TTI_SFPLOAD(p_sfpu::LREG1, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 2);
    reduce_lregs_instr<pool_type, p_sfpu::LREG0, p_sfpu::LREG1>();
    TTI_SFPLOAD(p_sfpu::LREG3, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 6);
    reduce_lregs_instr<pool_type, p_sfpu::LREG2, p_sfpu::LREG3>();
    TTI_SFPLOAD(p_sfpu::LREG1, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 8);
    reduce_lregs_instr<pool_type, p_sfpu::LREG0, p_sfpu::LREG1>();
    TTI_SFPLOAD(p_sfpu::LREG3, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 12);
    reduce_lregs_instr<pool_type, p_sfpu::LREG2, p_sfpu::LREG3>();
    TTI_SFPLOAD(p_sfpu::LREG1, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 10);
    reduce_lregs_instr<pool_type, p_sfpu::LREG0, p_sfpu::LREG1>();
    TTI_SFPLOAD(p_sfpu::LREG3, 0, sdpa_reduce_row::TILE_OFFSET_ADDR_MOD, 14);
    reduce_lregs_instr<pool_type, p_sfpu::LREG2, p_sfpu::LREG3>();
}

inline void _init_sdpa_reduce_max_row_8x32_replay_buffers_()
{
    // Record replay buffer at sdpa_reduce_row::replay_start.
    // LREG0 will contain the first 4 rows, LREG2 will contain the second 4 rows.
    // MAX and SUM inits share the same offset and the same 16-slot region; callers
    // must init the pool type they're about to compute right before invoking
    // _calculate_sdpa_reduce_row_8x32_<pool_type>(). Aligned with
    // tt-metal PR #43228.
    load_replay_buf<NoExec>(sdpa_reduce_row::replay_start, 16, [] { reduce_row_8x32_instrs<PoolType::MAX>(); });
}

inline void _init_sdpa_reduce_sum_row_8x32_replay_buffers_()
{
    // Record replay buffer at sdpa_reduce_row::replay_start.
    load_replay_buf<NoExec>(sdpa_reduce_row::replay_start, 16, [] { reduce_row_8x32_instrs<PoolType::SUM>(); });
}

template <DataFormat format>
inline void _init_sdpa_reduce_row_8x32_()
{
    static_assert(format == DataFormat::Float16_b, "Unsupported data format. Supported formats: Float16_b");

    _init_sfpu_config_reg();
    sfpu_sdpa_reduce_row_subblock_8x32_configure_addrmod();
}

template <DataFormat format, PoolType pool_type>
inline void _sdpa_reduce_row_8x32_epilogue_()
{
    static_assert(format == DataFormat::Float16_b, "Unsupported data format. Supported formats: Float16_b");
    static_assert(pool_type == PoolType::MAX || pool_type == PoolType::SUM, "Unsupported pool type. Supported pool types: MAX, SUM");

    // Reduce by 1/2 each time
    // 8 -> 4 -> 2 -> 1
    // Shift 4x
    TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0, p_sfpu::LREG2, p_sfpu::LREG3, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    reduce_lregs_instr<pool_type, p_sfpu::LREG0, p_sfpu::LREG1>();
    reduce_lregs_instr<pool_type, p_sfpu::LREG2, p_sfpu::LREG3>();
    // Shift 2x
    TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0, p_sfpu::LREG2, p_sfpu::LREG3, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    reduce_lregs_instr<pool_type, p_sfpu::LREG0, p_sfpu::LREG1>();
    reduce_lregs_instr<pool_type, p_sfpu::LREG2, p_sfpu::LREG3>();
    // Shift 1x
    TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0, p_sfpu::LREG2, p_sfpu::LREG3, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLSHR1);
    TTI_SFPNOP;
    reduce_lregs_instr<pool_type, p_sfpu::LREG0, p_sfpu::LREG1>();
    reduce_lregs_instr<pool_type, p_sfpu::LREG2, p_sfpu::LREG3>();
    TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPNOP;
}

template <
    PoolType pool_type,
    ReduceDim reduce_dim,
    DataFormat format,
    std::uint32_t block_width,
    bool skip_signalling             = false,
    std::uint32_t signal_granularity = 1>
inline void _calculate_sdpa_reduce_row_8x32_(std::uint32_t src_index)
{
    static_assert(reduce_dim == ReduceDim::REDUCE_ROW, "Only row reduction (REDUCE_ROW) is currently supported");
    static_assert(pool_type == PoolType::MAX || pool_type == PoolType::SUM, "Unsupported pool type. Supported pool types: MAX, SUM");
    static_assert(format == DataFormat::Float16_b, "SFPU reduce max col only supports Float16_b format");
    static_assert(block_width % signal_granularity == 0, "block_width must be divisible by signal_granularity");

    sdpa_reduce_row::upper_addr_mod_bank(true);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, src_index + get_dest_buffer_base());
    using sdpa_reduce_row::replay_start;

    // TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    // TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::PACK);

    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

    if constexpr (!skip_signalling)
    {
        t6_semaphore_wait_on_zero<p_stall::STALL_SFPU>(semaphore::FPU_SFPU);
    }

    TTI_SFPLOAD(p_sfpu::LREG0, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 0);
    TTI_SFPLOAD(p_sfpu::LREG2, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 4);
    lltt::replay(replay_start + 4, 12);

    if constexpr (block_width > 1)
    {
        for (std::uint32_t i = 0; i < block_width - 1; i++)
        {
            if constexpr (!skip_signalling)
            {
                if ((i + 1) % signal_granularity == 0)
                {
                    t6_semaphore_get<p_stall::WAIT_SFPU>(semaphore::FPU_SFPU);
                    t6_semaphore_wait_on_zero<p_stall::STALL_SFPU>(semaphore::FPU_SFPU);
                }
            }
            lltt::replay(replay_start, 16);
        }
    }
    _sdpa_reduce_row_8x32_epilogue_<format, pool_type>();
}

template <DataFormat format, std::uint32_t block_width, bool skip_signalling = false, std::uint32_t signal_granularity = 1>
inline void _calculate_sdpa_reduce_max_row_8x32_(std::uint32_t src_index, std::uint32_t dst_index, bool prev_max = false)
{
    static_assert(format == DataFormat::Float16_b, "SFPU reduce max col only supports Float16_b format");

    _calculate_sdpa_reduce_row_8x32_<PoolType::MAX, ReduceDim::REDUCE_ROW, format, block_width, skip_signalling, signal_granularity>(src_index);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, dst_index + get_dest_buffer_base());
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    // Load Prev Max
    if (prev_max)
    {
        TTI_SFPLOAD(p_sfpu::LREG1, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 0);
        reduce_lregs_instr<PoolType::MAX, p_sfpu::LREG0, p_sfpu::LREG1>();
        TTI_SFPLOAD(p_sfpu::LREG3, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 4);
        reduce_lregs_instr<PoolType::MAX, p_sfpu::LREG2, p_sfpu::LREG3>();
        // Restore so that prev remains cached
        TTI_SFPLOAD(p_sfpu::LREG1, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 0);
        TTI_SFPLOAD(p_sfpu::LREG3, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 4);
    }
    TTI_SFPNOP; // WH: the last SWAP / ADD result settles before the store
    TTI_SFPSTORE(p_sfpu::LREG0, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 0);
    TTI_SFPSTORE(p_sfpu::LREG2, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 4);
    if constexpr (!skip_signalling)
    {
        t6_semaphore_get<p_stall::WAIT_SFPU>(semaphore::FPU_SFPU);
    }
    sdpa_reduce_row::upper_addr_mod_bank(false);
}

template <DataFormat format, std::uint32_t block_width, bool skip_signalling = false>
inline void _calculate_sdpa_reduce_sum_row_8x32_(std::uint32_t src_index, std::uint32_t dst_index, bool prev_sum = false)
{
    static_assert(format == DataFormat::Float16_b, "SFPU reduce max col only supports Float16_b format");

    _calculate_sdpa_reduce_row_8x32_<PoolType::SUM, ReduceDim::REDUCE_ROW, format, block_width, skip_signalling>(src_index);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, dst_index + get_dest_buffer_base());
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    // Load Prev Sum
    if (prev_sum)
    {
        TTI_SFPLOAD(p_sfpu::LREG1, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 0);
        reduce_lregs_instr<PoolType::SUM, p_sfpu::LREG0, p_sfpu::LREG1>();
        TTI_SFPLOAD(p_sfpu::LREG3, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 4);
        reduce_lregs_instr<PoolType::SUM, p_sfpu::LREG2, p_sfpu::LREG3>();
    }
    TTI_SFPNOP; // WH: the last SWAP / ADD result settles before the store
    TTI_SFPSTORE(p_sfpu::LREG0, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 0);
    TTI_SFPSTORE(p_sfpu::LREG2, 0, sdpa_reduce_row::ZERO_ADDR_MOD, 4);
    if constexpr (!skip_signalling)
    {
        t6_semaphore_get<p_stall::WAIT_SFPU>(semaphore::FPU_SFPU);
    }
    sdpa_reduce_row::upper_addr_mod_bank(false);
}

} // namespace sfpu
} // namespace ckernel

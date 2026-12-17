// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_pack.h"

// Block pack forms only the tests run (replayed fast forms, W init); production packs through llk_pack_block.h.
template <bool zero_output, std::uint32_t addr_mod, std::uint32_t last>
TT_ALWAYS_INLINE void pack_block_fast_pacr_()
{
    constexpr std::uint32_t ZERO_OUTPUT_FLAG = zero_output ? p_pacr::P_ZERO_OUTPUT_ENABLED : p_pacr::P_ZERO_OUTPUT_DISABLED;
    TTI_PACR(
        p_pacr::CFG_CTXT_0,
        p_pacr::NO_ROW_PAD_ZERO,
        p_pacr::DST_ACCESS_NORMAL_MODE,
        addr_mod,
        p_pacr::ADDR_CNT_CTXT_0,
        ZERO_OUTPUT_FLAG,
        p_pacr::ALL_INTF_ACTIVE,
        0,
        0,
        0,
        0,
        last);
}

// Fast block packs for four-face 16-row outputs: records one closed tile (16 PACRs, the W step).
// Call after the default pack init and after any program that replaces the pack MOP or the replay buffer.
template <bool zero_output = false>
inline void _llk_pack_block_fast_init_()
{
    // The default init leaves the replay buffer alone, so a re-init before every block records the tile only once.
    if (pack_fast_replay_valid)
    {
        return;
    }
    load_replay_buf(
        0,
        17,
        []
        {
            for (int face = 0; face < 3; face++)
            {
                pack_block_fast_pacr_<zero_output, ADDR_MOD_0, 0>();
                pack_block_fast_pacr_<zero_output, ADDR_MOD_0, 0>();
                pack_block_fast_pacr_<zero_output, ADDR_MOD_0, 0>();
                pack_block_fast_pacr_<zero_output, ADDR_MOD_2, 0>();
            }
            pack_block_fast_pacr_<zero_output, ADDR_MOD_0, 0>();
            pack_block_fast_pacr_<zero_output, ADDR_MOD_0, 0>();
            pack_block_fast_pacr_<zero_output, ADDR_MOD_0, 0>();
            pack_block_fast_pacr_<zero_output, ADDR_MOD_1, 1>();
            TTI_INCADCZW(p_setadc::PAC, 1, 0, 1, 0);
        });
    pack_fast_replay_valid = true;
}

// _llk_pack_block_ with the destination written by bytes (needs _llk_pack_block_fast_init_).
template <DstSync Dst, bool is_fp32_dest_acc_en>
inline void _llk_pack_block_fast_(const std::uint32_t start_tile_index, const std::uint32_t address, const std::uint32_t num_tiles)
{
    LLK_ASSERT(num_tiles >= 1, "num_tiles must be at least 1");
    LLK_ASSERT(
        ((start_tile_index + num_tiles) <= get_dest_max_tiles<Dst, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
        "The block exceeds the destination register sync region");

    program_packer_destination_t<false>(address);

    set_dst_write_addr(start_tile_index);

    // Template 1 MOP: non-zero bits 19:10 override the programmed outer loop count for this run only.
    const std::uint32_t outer_loop_len = TILE_NUM_FACES * num_tiles;
    ckernel::ckernel_template::run_outer(TT_OP_MOP(1, outer_loop_len >> 6, (outer_loop_len & 0x3F) << 10));
    // No Z reset: the last PACR's ADDR_MOD clears the source Z and nothing in this program moves the L1 side counters.
}

// _llk_pack_block_closed_ for four-face 16-row tiles, each replayed from the buffer (needs _llk_pack_block_fast_init_).
template <DstSync Dst, bool is_fp32_dest_acc_en>
inline void _llk_pack_block_closed_fast_(
    const std::uint32_t start_tile_index, const std::uint32_t address, const std::uint32_t num_tiles, const std::uint32_t tile_stride)
{
    LLK_ASSERT(num_tiles >= 1, "num_tiles must be at least 1");
    LLK_ASSERT(
        ((start_tile_index + num_tiles) <= get_dest_max_tiles<Dst, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
        "The block exceeds the destination register sync region");
    LLK_ASSERT((tile_stride & 0xF) == 0 && tile_stride < 0x10000, "tile_stride must be a multiple of 16 below 64 KB");

    program_packer_destination_t<false>(address);

    if (tile_stride != pack_ch1_w_stride())
    {
        // A running pack reads the stride, so the previous pack drains before it changes (as in llk_pack.h).
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
        cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_1_Wstride_RMW>(tile_stride);
        pack_ch1_w_stride_set(tile_stride);
    }

    set_dst_write_addr(start_tile_index);

    for (std::uint32_t tile = 0; tile < num_tiles; tile++)
    {
        TTI_REPLAY(0, 17, 0, 0);
    }

    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b1101);
}

// W offset block packs: program the output once, then move each call with the channel-1 W counter (SETADC); the
// L1_Dest_addr write this saves waits for the packer to drain, 10 to 30 cycles in a call of a few tiles.
inline void _llk_pack_block_w_init_(const std::uint32_t address, const std::uint32_t tile_stride)
{
    LLK_ASSERT((tile_stride & 0xF) == 0 && tile_stride < 0x10000, "tile_stride must be a multiple of 16 below 64 KB");
    program_packer_destination_t<false>(address);
    // A running pack reads the stride, so the previous pack drains before it changes (as in llk_pack.h).
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_1_Wstride_RMW>(tile_stride);
    pack_ch1_w_stride_set(tile_stride);
}

// Whether W offset blocks up to tile tiles_end of page_words pages stay inside the reach of one programmed base.
constexpr bool _llk_pack_block_w_reach_(const std::uint32_t tiles_end, const std::uint32_t page_words)
{
    return tiles_end * page_words <= PACK_W_REACH_WORDS;
}

// _llk_pack_block_closed_fast_ with the output out_tile tiles from the _llk_pack_block_w_init_ base.
template <DstSync Dst, bool is_fp32_dest_acc_en>
inline void _llk_pack_block_closed_w_(const std::uint32_t start_tile_index, const std::uint32_t out_tile, const std::uint32_t num_tiles)
{
    LLK_ASSERT(num_tiles >= 1, "num_tiles must be at least 1");
    LLK_ASSERT(
        ((start_tile_index + num_tiles) <= get_dest_max_tiles<Dst, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
        "The block exceeds the destination register sync region");

    set_dst_write_addr(start_tile_index);
    TT_SETADC(p_setadc::PAC, p_setadc::CH_1, p_setadc::SET_W, out_tile);

    for (std::uint32_t tile = 0; tile < num_tiles; tile++)
    {
        TTI_REPLAY(0, 17, 0, 0);
    }

    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b1101);
}

// The destination words of _llk_pack_block_closed_, issued ahead of the math wait of a full-sync block.
template <bool rmw_dest = false, bool w_invalidate = true>
inline void _llk_pack_block_closed_pre_(const std::uint32_t start_tile_index, const std::uint32_t address)
{
    // The pack head's order: the byte-wise write before SETADC, the word write after it.
    if constexpr (rmw_dest)
    {
        program_packer_destination_t<false, w_invalidate>(address);
        set_dst_write_addr(start_tile_index);
    }
    else
    {
        set_dst_write_addr(start_tile_index);
        program_packer_destination_t<true, w_invalidate>(address);
    }
}

// The pack of _llk_pack_block_closed_ once its destination words are set.
inline void _llk_pack_block_closed_run_(const std::uint32_t num_tiles, const std::uint32_t tile_stride, const std::uint32_t num_faces)
{
    // The output address adds the packer W counter of channel 1 times this stride; no other pack program moves it.
    // Rewriting an unchanged stride cost the call up to 8 cycles.
    if (tile_stride != pack_ch1_w_stride())
    {
        // A running pack reads the stride, so the previous pack drains before it changes (as in llk_pack.h).
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
        cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_1_Wstride_RMW>(tile_stride);
        pack_ch1_w_stride_set(tile_stride);
    }

    for (std::uint32_t tile = 0; tile < num_tiles; tile++)
    {
        ckernel::ckernel_template::run_outer(TT_OP_MOP(1, 0, num_faces << 10));
        TTI_INCADCZW(p_setadc::PAC, 1, 0, 1, 0);
    }

    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b1101);
}

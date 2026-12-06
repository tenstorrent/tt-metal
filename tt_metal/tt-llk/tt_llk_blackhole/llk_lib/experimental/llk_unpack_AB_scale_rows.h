// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cunpack_common.h"
#include "llk_unpack_common.h"

using namespace ckernel;
using namespace ckernel::unpacker;

// Unpacks for an elementwise multiply by per-row scales: SrcB gathers one scale word from each of a block of raw L1
// rows (unpacker 1 reads the rows row_bytes apart and writes them srcb_y_stride bytes apart in SrcB), and SrcA holds
// the values the scales multiply. Two paths use it:
// - Scratch path: _llk_unpack_B_row_gather_init_ (16 rows, 64-byte SrcB stride), _llk_unpack_AB_scale_rows_init_,
//   then _llk_unpack_AB_scale_rows_block4_ per four SrcA tiles; _llk_unpack_B_row_gather_uninit_ restores SrcB.
// - One-pass path: _llk_unpack_B_row_gather_init_ (32 rows, 512-byte SrcB stride), the stock fast-tilize init, then
//   _llk_unpack_AB_scale_rows_one_pass_init_ and _llk_unpack_AB_scale_rows_one_pass_block_ per 4-tile scale block.
// Call these from the UNPACK thread.

namespace ckernel
{

// Unpacker 1 reads one word per raw L1 row: scale_rows rows per config context, row_bytes apart in L1, written
// srcb_y_stride bytes apart in SrcB. Leaves unpacker 1's transpose off. Call after reconfiguring SrcB's formats.
template <std::uint32_t scale_rows, std::uint32_t srcb_y_stride>
inline void _llk_unpack_B_row_gather_init_(const std::uint32_t row_bytes)
{
    cfg_reg_rmw_tensix<THCON_SEC1_REG2_Haloize_mode_RMW>(0);
    wait_for_next_context(2);
    tensix_sync();
    volatile std::uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32, 16, 0xffff0000u>(row_bytes / 4u);
    cfg[THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1] = scale_rows | (1u << 16);
    cfg[THCON_SEC1_REG5_Tile_x_dim_cntx0_ADDR32]   = (row_bytes / 4u) | ((row_bytes / 4u) << 16);
    cfg_reg_rmw_tensix<UNP1_ADDR_CTRL_XY_REG_1_Ystride_ADDR32, UNP1_ADDR_CTRL_XY_REG_0_Ystride_SHAMT, UNP1_ADDR_CTRL_XY_REG_1_Ystride_MASK>(srcb_y_stride);
}

// Restores unpacker 1's stock tile geometry after _llk_unpack_B_row_gather_init_: counters reset on both unpackers,
// a 32-byte SrcB Y stride, four faces of 16 rows and a 16-row X end. Call after reconfiguring SrcB's formats.
inline void _llk_unpack_B_row_gather_uninit_()
{
    TTI_SETADCXY(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    wait_for_next_context(2);
    tensix_sync();
    volatile std::uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    cfg_reg_rmw_tensix<UNP1_ADDR_CTRL_XY_REG_1_Ystride_ADDR32, UNP1_ADDR_CTRL_XY_REG_0_Ystride_SHAMT, UNP1_ADDR_CTRL_XY_REG_1_Ystride_MASK>(32u);
    cfg[THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1] = 1u | (4u << 16);
    cfg[THCON_SEC1_REG5_Tile_x_dim_cntx0_ADDR32]   = 256u | (256u << 16);
    config_unpacker_x_end<p_setadc::UNP_B>(16u);
}

// Scratch path: SrcA unpacks faces independently with transpose off and a 16-row X end; the MOP gathers sixteen
// strided scale rows into SrcB, publishing SrcB only on the last row. Call after reconfiguring SrcA's formats or shape.
inline void _llk_unpack_AB_scale_rows_init_()
{
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    config_unpacker_x_end<p_setadc::UNP_A>(16u);
    // Gather sixteen strided scale rows with one MOP, publishing SrcB
    // only on the last row. A faces are still unpacked independently.
    ckernel_unpack_template scale_mop(
        false,
        false,
        TT_OP_UNPACR(p_srcs::SrcB, 0b01000100, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1),
        TT_OP_NOP,
        TT_OP_NOP,
        TT_OP_NOP,
        TT_OP_UNPACR(p_srcs::SrcB, 0b01000100, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1),
        TT_OP_NOP,
        TT_OP_NOP);
    scale_mop.program();
    TT_MOP_CFG(0);
}

// Scratch path: four SrcA tiles of 16-bit values from abase (tile t of the block at abase + (block * 4 + t) * 128) and,
// per half tile, the 16 scale rows of the block from rbase + 512 bytes, half * 16 rows on. SrcB is gathered once per
// half, on the first tile; X selects the block's scale word. row_bytes: the raw rows' pitch.
inline void _llk_unpack_AB_scale_rows_block4_(const std::uint32_t abase, const std::uint32_t rbase, const std::uint32_t block, const std::uint32_t row_bytes)
{
    volatile std::uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    for (std::uint32_t half = 0; half < 2u; ++half)
    {
        const std::uint32_t baddr = rbase + (512u + half * 16u * row_bytes) / 16u;
        for (std::uint32_t tile = 0; tile < 4u; ++tile)
        {
            // One address setup per tile and half: the two faces of this half lie one after the other in
            // L1, so the first UNPACR steps the source Z counter by one face (as llk_unpack_A does for a
            // whole tile) and the second one reads the next face.
            const std::uint32_t aaddr = abase + (block * 4u + tile) * 128u + half * 64u;
            wait_for_next_context(2);
            _llk_unpack_configure_addresses_(aaddr, baddr, cfg);
            semaphore_post(semaphore::UNPACK_SYNC);
            TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
            TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b0011);
            TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
            TTI_UNPACR(p_srcs::SrcA, 0b1 /*Z inc*/, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            if (tile == 0u)
            {
                TTI_SETADCXY(p_setadc::UNP_B, 0, 0, 0, 0, 0b1111);
                TT_SETADCXX(p_setadc::UNP_B, block, block);
                TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b1111);
                TT_MOP(0, 15, 0x8000);
            }
            TTI_UNPACR(p_srcs::SrcA, 0b0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            t6_semaphore_get(semaphore::UNPACK_SYNC);
            switch_config_context(unp_cfg_context);
        }
    }
}

// One-pass path, after _llk_unpack_fast_tilize_init_: SrcA advances 128 bytes per Z step, and the MOP reads, per
// iteration, one latent row into SrcA (CH0_Z: next L1 row, CH1_Z: next 8 SrcA rows) then its scale into SrcB (CH0_Y:
// next L1 row, CH1_Y: next 8-row SrcB group), COL-broadcast from the group's first row; the masked eighth iteration
// publishes both.
inline void _llk_unpack_AB_scale_rows_one_pass_init_()
{
    cfg_reg_rmw_tensix<UNP0_ADDR_CTRL_ZW_REG_1_Zstride_RMW>(128u);
    // Per iteration: A reads one latent row of the block (CH0_Z: next L1 row, CH1_Z: next 8 SrcA rows), then B its
    // scale (CH0_Y: next L1 row, CH1_Y: next 8-row SrcB group). The masked eighth iteration publishes both.
    constexpr std::uint32_t a_mode     = 0b00'01'00'01;
    constexpr std::uint32_t b_mode     = 0b01'00'01'00;
    constexpr std::uint32_t srcb_bcast = 1u;
    ckernel_unpack_template mop(
        true,
        false,
        TT_OP_UNPACR_COMMON(p_srcs::SrcA, a_mode, 0),
        TT_OP_NOP,
        TT_OP_NOP,
        TT_OP_NOP,
        TT_OP_UNPACR_COMMON(p_srcs::SrcA, a_mode, 1),
        TT_OP_UNPACR(p_srcs::SrcB, b_mode, 0, 0, 0, 1, 0, srcb_bcast, 0, 0, 0, 0, 1),
        TT_OP_UNPACR(p_srcs::SrcB, b_mode, 0, 0, 0, 1, 1, srcb_bcast, 0, 0, 0, 0, 1));
    mop.program();
}

// One-pass path: one 4-tile scale block. address_a: the block's latent bytes of the first row; address_b: the first
// row's scale words, the block's word selected by X. Runs the MOP once per SrcB bank.
inline void _llk_unpack_AB_scale_rows_one_pass_block_(const std::uint32_t address_a, const std::uint32_t address_b, const std::uint32_t block)
{
    volatile std::uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(address_a, address_b, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b0011);
    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(p_setadc::UNP_B, 0, 0, 0, 0, 0b1111);
    TT_SETADCXX(p_setadc::UNP_B, block, block);
    TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b1111);
    TT_MOP_CFG(0);
    for (std::uint32_t bank = 0; bank < 4u; ++bank)
    {
        // Each SrcB bank's scales start at its row 0, as the math's SrcB counter does after each dvalid.
        TTI_SETADCXY(p_setadc::UNP_B, 0, 0, 0, 0, 0b1000);
        TT_MOP(0, 7, 0x80);
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}

} // namespace ckernel

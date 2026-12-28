// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_pack_common.h"

using namespace ckernel;
using namespace ckernel::packer;

/*************************************************************************
 * LLK PACK BLOCK CONTIGUOUS
 *
 * Packs multiple tiny tiles from sparse DEST (Tile32x32 slot convention)
 * to dense L1 (contiguous output) in a single MOP run.
 *
 * MOP structure (one outer iteration per tile):
 *   OUTER    = num_tiles (runtime-patchable via mop_cfg[0])
 *   INNER    = 1
 *   START_OP = PACR of the whole tile (one face per packer, Last=1)
 *   LOOP_OP0 = INCADCZW(W++) to advance to next Tile32x32 slot
 *   LOOP_OP1 = ADDDMAREG(OUTPUT_ADDR += tile size) to advance the L1 destination
 *   END_OP0  = REG2FLOP(L1_Dest_addr = OUTPUT_ADDR)
 *   END_OP1  = PACR flush, so the next PACR starts at the new L1 destination
 *
 * Each Wormhole packer keeps its own output stream, so every tile is closed with Last=1 and the
 * L1 destination is moved by the tile size. BFP output takes the same path.
 *
 * Precondition: _llk_pack_init_ must have been called to establish the normal
 * pack ADDR_MOD_1/2 and the per-packer L1 offsets. This function only replaces the MOP.
 *************************************************************************/

// Program the MOP for block-contiguous packing.
template <bool zero_output = false, bool bfp_output = false>
inline void _llk_pack_block_contiguous_mop_config_([[maybe_unused]] const std::uint32_t face_r_dim = FACE_R_DIM, const std::uint32_t num_faces = 4)
{
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    constexpr std::uint32_t ZERO_OUTPUT_FLAG = zero_output ? p_pacr::P_ZERO_OUTPUT_ENABLED : p_pacr::P_ZERO_OUTPUT_DISABLED;
    constexpr std::uint32_t MEGAROW          = 1;

    // OUTER = 1 is a placeholder, overwritten by mop_cfg[0] in _llk_pack_block_contiguous_
    ckernel::ckernel_template tmp(
        1,
        1,
        TT_OP_INCADCZW(p_setadc::PAC, 0, 0, 1, 0),
        TT_OP_ADDDMAREG(p_adddmareg::REG_PLUS_REG, p_gpr_pack::OUTPUT_ADDR, p_gpr_pack::OUTPUT_ADDR, p_gpr_pack::OUTPUT_ADDR_OFFSET));

    tmp.set_start_op(TT_OP_PACR(ADDR_MOD_1, ZERO_OUTPUT_FLAG, PACK_SEL(num_faces), 0, MEGAROW, 0, 1));
    tmp.set_end_ops(
        TT_OP_REG2FLOP(1, 0, 0, 0, THCON_SEC0_REG1_L1_Dest_addr_ADDR32 - THCON_CFGREG_BASE_ADDR32, p_gpr_pack::OUTPUT_ADDR),
        TT_OP_PACR(ADDR_MOD_2, 0, 0xf, 0, 0, 1, 0)); // pack flush

    tmp.program();
}

// Execute the block-contiguous pack.
// tile_index: starting tile in DEST (sets W counter)
// address: L1 destination address for the contiguous output block
// num_tiles: number of tiles to pack (runtime parameter)
// tile_size: L1 size of one output tile in 16 B units, the stride between tiles
template <DstSync Dst, bool is_fp32_dest_acc_en, bool bfp_output>
inline void _llk_pack_block_contiguous_(
    const std::uint32_t tile_index, const std::uint32_t address, const std::uint32_t num_tiles, const std::uint32_t tile_size)
{
    LLK_ASSERT(num_tiles == 1 || tile_size != 0, "Block pack needs the per-tile L1 size");

    set_dst_write_addr(tile_index);

    TT_SETDMAREG(p_setdmareg::PAYLOAD_IMMEDIATE, tile_size, p_setdmareg::MODE_IMMEDIATE, LO_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
    // Keep bit 31 in OUTPUT_ADDR: the MOP adds tile_size to it, and packers 1-3 add packer 0's address only with it set.
    program_packer_destination(address, false /* restore */);

    // Patch outer loop count to num_tiles before running the MOP.
    volatile std::uint32_t* mop_cfg = reinterpret_cast<volatile std::uint32_t*>(TENSIX_MOP_CFG_BASE);
    ckernel::mop_sync();
    mop_cfg[0] = num_tiles;
    TTI_MOP(1, 0, 0);
}

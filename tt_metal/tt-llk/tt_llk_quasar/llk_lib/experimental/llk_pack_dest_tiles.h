// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_buf_desc.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "llk_defs.h"
#include "llk_dest_tile_chain.h"
#include "llk_pack.h"
#include "tensor_shape.h"

/*************************************************************************
 * LLK PACK, DEST TILE BY TILE (the pack thread's side of the Dest tile chain)
 *************************************************************************/

// The pack thread's side of the Dest tile chain (llk_dest_tile_chain.h). A Dest tile is packed as soon as the thread
// that computes it has handed it over (a unit of ACC_DONE), whatever the other tiles of its section are doing, and is
// handed on (a unit of TILE_FREE) once the packer has read all of it: the next start value may then be written into
// it while the packer works on the tiles behind it.
//
// The packer reads a tile's Dest rows over the whole of its pack, and its reads are not ordered against a later Dest
// write. A tile is therefore handed on only when its pack has ended, which is when the packer accepts the pack behind
// it: the next tile's (_llk_pack_dest_tile_), or, where no tile follows soon, a pack of one row into a scratch row of
// L1, whose only use is that the packer has accepted it (_llk_pack_dest_tiles_done_). Neither waits for the tile to
// be written in L1.
//
// The tiles are named by their place in the whole Dest register, so the thread writes no configuration between two
// sections, and nothing clears a packed section: every row of a tile gets its start value from the thread that takes
// the TILE_FREE unit.

/**
 * @brief Sets the pack thread up to pack Dest tile by tile: TILE_FREE at zero units, the packer's Dest offset at the
 * register's start, so that a tile index names a tile of the whole register, and the packer's second buffer
 * descriptor on the scratch row of @ref _llk_pack_dest_tiles_done_.
 *
 * @tparam PACK_SEL: Packer to configure, values = <p_pacr::PACK0>
 * @param format: The packs' data format in L1.
 * @param scratch_l1_addr_16B: The address in L1, in units of 16 bytes, of a row of 16 datums that the packer may
 *        write at any time and nothing reads.
 * @note Call it once, in place of @ref _llk_pack_dest_init_, after the packer's hardware configuration and
 *       @ref _llk_pack_init_ with num_tiles = 1. The thread that hands tiles over initializes ACC_DONE.
 */
template <std::uint32_t PACK_SEL>
inline void _llk_pack_dest_tiles_init_(const DataFormat format, const std::uint32_t scratch_l1_addr_16B)
{
    static_assert(PACK_SEL == ckernel::p_pacr::PACK0, "packer 0 packs Dest");
    _llk_dest_tile_chain_init_<ckernel::dest_tile_chain::TILE_FREE>();
    ckernel::trisc::_reset_dest_register_offset_();
    ckernel::trisc::_set_packer_dest_registers_<PACK_SEL, ckernel::DstSync::SyncFull>();
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0_ALT>(
        ckernel::make_tensor_shape(1 /*face_r_dim*/, ckernel::MAX_FACE_C_DIM, 1 /*num_faces_r_dim*/, 1 /*num_faces_c_dim*/),
        scratch_l1_addr_16B,
        static_cast<std::uint32_t>(format));
}

/**
 * @brief Packs one Dest tile to L1 once it has been handed over, and hands on the tile packed before it.
 *
 * Takes a unit of ACC_DONE (the tile may be read), packs the tile, and with free_previous posts a unit of TILE_FREE
 * for the tile of the call before: the packer has accepted this tile's pack, so that tile's has ended. With take
 * false no unit is taken: the tile was handed over with the tile of the call before, by one unit for a run of tiles
 * (llk_dest_tile_chain.h); the packer reads it a whole pack behind that tile.
 *
 * @param dest_tile_idx: The tile's index in the whole Dest register, values = 0 - 15 with a 16-bit Dest
 * @param l1_tile_idx: The tile index into the L1 output buffer that the packer packs into.
 * @param tensor_shape: The tile's shape. Only 32x32 tiles are supported.
 * @param free_previous: A tile packed by an earlier call has not been handed on yet. False for the first tile, and
 *        for the tile behind a call of @ref _llk_pack_dest_tiles_done_.
 * @param take: The tile has a unit of ACC_DONE of its own, or is the first of a run of tiles with one unit. False for
 *        the other tiles of such a run.
 * @note Call @ref _llk_pack_dest_tiles_init_ first. The calls take the ACC_DONE units in the order the tiles are
 *       handed over, and the TILE_FREE units come in the order of the calls. Hand on a tile that no tile follows soon
 *       with @ref _llk_pack_dest_tiles_done_.
 */
inline void _llk_pack_dest_tile_(
    const std::uint32_t dest_tile_idx,
    const std::uint32_t l1_tile_idx,
    const ckernel::TensorShape& tensor_shape,
    const bool free_previous,
    const bool take = true)
{
    LLK_ASSERT(tensor_shape == ckernel::DEFAULT_TENSOR_SHAPE, "the Dest tile chain packs only 32x32 tiles");
    if (take)
    {
        // (the get alone: one clock of the sync unit, which a thread that posts a run of units leaves free only once)
        _llk_dest_tile_chain_get_<ckernel::dest_tile_chain::ACC_DONE>();
    }
    _llk_pack_(dest_tile_idx, l1_tile_idx, tensor_shape);
    if (free_previous)
    {
        _llk_dest_tile_chain_post_<ckernel::dest_tile_chain::TILE_FREE>();
    }
}

/**
 * @brief Hands on the last Dest tile packed where no tile's pack follows it soon: packs one row into the scratch row
 * and posts the tile's unit of TILE_FREE behind that pack, which the packer accepts when the tile's pack has ended.
 *
 * The row packed is the first Dest row, whatever it holds: nothing reads the scratch row.
 *
 * @note Call it behind the last @ref _llk_pack_dest_tile_ of the operation, and wherever the tile behind is not
 *       handed over for a while (e.g. the last tile of a section whose successor is still being computed); pass
 *       free_previous = false to the next @ref _llk_pack_dest_tile_. It costs the packer the pack of one row.
 */
inline void _llk_pack_dest_tiles_done_()
{
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_pacr::PACK0, 0 /*Value*/);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_pacr::PACK0, 0 /*Value*/);
    TTI_PACR0_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 0 /*Src_Tile_Idx_Inc*/, ckernel::trisc::BFD_ID_PACK0_ALT, 0 /*ClrDatValid*/);
    _llk_dest_tile_chain_post_<ckernel::dest_tile_chain::TILE_FREE>();
}

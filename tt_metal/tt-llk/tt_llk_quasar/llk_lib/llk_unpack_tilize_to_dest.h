// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_common.h"
#include "cunpack_common.h"
#include "llk_assert.h"
#include "llk_sync.h"
#include "llk_unpack_common.h"
#include "tensor_shape.h"

using namespace ckernel;
using namespace ckernel::trisc;

/**
 * @file llk_unpack_tilize_to_dest.h
 * @brief Unpack-tilize of full 32x32 tiles straight into the math DEST register (UNP_DEST).
 *
 * Like llk_unpack_tilize.h, but writes to DEST instead of SrcA or SrcB. With semaphore synchronization, the
 * unpacker borrows a section from MATH or PACK. See @ref _llk_unpack_unary_operand_to_dest_init_ for the handshake.
 * UNP_DEST uses UNPACKER0's config and counters, so this path programs the UNP_A registers.
 */

/**
 * @brief Instruction that unpack-tilizes one tile into DEST and steps the source and DEST Z counters by one tile.
 *
 * The MOP loop body and the first tiles of @ref _llk_unpack_tilize_to_dest_partial_ both use it.
 *
 * @param buf_desc_id: Buffer descriptor id, the fixed per-engine BFD id (ckernel_buf_desc.h)
 */
inline std::uint32_t _llk_unpack_tilize_to_dest_tile_instrn_(const std::uint32_t buf_desc_id)
{
    return TT_OP_UNPACR_TILIZE(
        0 /*Reserved*/,
        0 /*Cntr_Reset_mask*/,
        1 /*Dst_Z_Cntr_inc*/,
        1 /*Src_Z_Cntr_inc*/,
        p_unpacr::UNP_DEST,
        buf_desc_id,
        0 /*SetDatValid*/);
}

/**
 * @brief Instruction that unpack-tilizes the last tile of a run into DEST and resets the source and DEST Z counters.
 *
 * The MOP's last-iteration instruction and the last tile of @ref _llk_unpack_tilize_to_dest_partial_ both use it.
 *
 * @param buf_desc_id: Buffer descriptor id, the fixed per-engine BFD id (ckernel_buf_desc.h)
 */
inline std::uint32_t _llk_unpack_tilize_to_dest_last_tile_instrn_(const std::uint32_t buf_desc_id)
{
    return TT_OP_UNPACR_TILIZE(
        0 /*Reserved*/,
        1 /*Cntr_Reset_mask*/,
        0 /*Dst_Z_Cntr_inc*/,
        0 /*Src_Z_Cntr_inc*/,
        p_unpacr::UNP_DEST,
        buf_desc_id,
        0 /*SetDatValid*/);
}

/**
 * @brief MOP for unpack-tilize into DEST: one UNPACR_TILIZE per tile, num_tiles tiles per run.
 *
 * The source Z counter steps one tile in L1 and the DEST Z counter one tile in DEST (DST_Z_STRIDE, see
 * @ref _llk_unpack_tilize_to_dest_init_), so a run lands its tiles at consecutive DEST tile indices. The last tile's
 * instruction resets the counters instead; every run sets them explicitly first.
 *
 * @param buf_desc_id: Buffer descriptor id, the fixed per-engine BFD id (ckernel_buf_desc.h)
 * @param num_tiles: Tiles per MOP run
 */
inline void _llk_unpack_tilize_to_dest_mop_config_(const std::uint32_t buf_desc_id, const std::uint32_t num_tiles)
{
    LLK_ASSERT(num_tiles <= MOP_LOOP_LEN_MAX, "num_tiles exceeds the MOP loop length");

    constexpr std::uint32_t MOP_OUTER_LOOP = 1;
    const std::uint32_t MOP_INNER_LOOP     = num_tiles;

    ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, _llk_unpack_tilize_to_dest_tile_instrn_(buf_desc_id));
    temp.set_last_outer_loop_instr(_llk_unpack_tilize_to_dest_last_tile_instrn_(buf_desc_id));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Initializes the unpacker to unpack-tilize full 32x32 tiles straight into DEST.
 *
 * Programs the UNPACKER0 tilize strides and the MOP for block_ct_dim tiles. DST_Z_STRIDE is set so each DEST Z step
 * advances by one tile. This init leaves the DEST bank tracking unchanged, so it can run inside a tile loop.
 * Call @ref _llk_unpack_dest_init_ once per program to reset the bank tracking.
 *
 * @param buf_desc_id: Buffer descriptor id, the fixed per-engine BFD id (ckernel_buf_desc.h)
 * @param full_ct_dim: Tiles in a row of the row-major input tensor
 * @param block_ct_dim: Tiles per @ref _llk_unpack_tilize_to_dest_ run, one MOP run. At most full_ct_dim and the DEST section
 *        capacity. A row that block_ct_dim does not divide ends with a shorter run, @ref _llk_unpack_tilize_to_dest_partial_.
 * @param tensor_shape: Tile shape. Only 32x32 tiles are supported.
 * @note Both threads must call _llk_tile_regs_borrow_ before the runs and _llk_tile_regs_return_ afterward.
 *       The lender provides the bank base. Do not advance the unpack bank on return.
 */
inline void _llk_unpack_tilize_to_dest_init_(
    const std::uint32_t buf_desc_id, const std::uint32_t full_ct_dim, const std::uint32_t block_ct_dim, const TensorShape& tensor_shape)
{
    // The tiny tile strided reduce init leaves these set, clear them so this unpack writes every row.
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_NO_WRITE_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0);
    LLK_ASSERT(tensor_shape.total_num_faces() == NUM_FACES && tensor_shape.face_r_dim == FACE_R_DIM, "unpack-tilize to DEST supports 32x32 tiles only");
    LLK_ASSERT(block_ct_dim >= 1 && block_ct_dim <= full_ct_dim, "block_ct_dim must be 1 .. full_ct_dim");

    ckernel::unpack::unpack_tilize_cfg_u unpk_cfg = {};
    unpk_cfg.f.src_z_stride                       = tensor_shape.num_faces_c_dim;                             // one tile in L1, in faces
    unpk_cfg.f.dst_z_stride                       = tensor_shape.total_num_faces() * tensor_shape.face_r_dim; // one tile in DEST, in rows
    unpk_cfg.f.stride_val_source                  = 0;
    unpk_cfg.f.stride_offset_0                    = full_ct_dim * tensor_shape.num_faces_c_dim; // next row within the same tile

    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0); // UNP_DEST does not support transpose
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    cfg[THCON_UNPACKER0_REG1_UNPACK_TILIZE_SRC_Z_STRIDE_ADDR32] = unpk_cfg.val[0];
    cfg[THCON_UNPACKER0_REG2_UNPACK_STRIDE_OFFSET_0_ADDR32]     = unpk_cfg.val[2];

    _llk_unpack_tilize_to_dest_mop_config_(buf_desc_id, block_ct_dim);
}

/**
 * @brief Sets the L1 offset of the current row of tiles: the Z counter walks tiles across a row, not between rows.
 *
 * Drains UNPACK0 first, since the previous row's UNPACR_TILIZE may still be reading this CFG word.
 *
 * @param tensor_shape: Tile shape
 * @param l1_base_idx: Offset of the current row of tiles, in tile-width rows of the L1 buffer
 * @note Call once per row of tiles, before the @ref _llk_unpack_tilize_to_dest_ calls that tilize that row.
 */
inline void _llk_unpack_tilize_to_dest_set_src_offset_(const TensorShape& tensor_shape, const std::uint32_t l1_base_idx)
{
    _llk_stall_cfg_on_<p_stall::UNPACK0>();
    cfg_rmw(THCON_UNPACKER0_REG0_TILIZE_SRC_ADDR_OFFSET_RMW, l1_base_idx * tensor_shape.num_faces_c_dim);
}

/**
 * @brief Points the L1 and DEST counters at the first tile of a run.
 *
 * @param l1_tile_idx: Column index of the first tile within the row set by @ref _llk_unpack_tilize_to_dest_set_src_offset_
 * @param dst_tile_idx: DEST tile index of the first tile, relative to the section base
 */
inline void _llk_unpack_tilize_to_dest_set_counters_(const std::uint32_t l1_tile_idx, const std::uint32_t dst_tile_idx)
{
    // Only 11 bits of the value reach the unpacker under FACE_SEL; anything larger aliases back to an earlier tile.
    LLK_ASSERT(l1_tile_idx < FACE_SEL_IDX_LIMIT, "l1_tile_idx exceeds the 11 bits the src face index can carry");

    // UNPACR_TILIZE addresses DEST through the Z (face) counter, one tile per step, so the DEST bank is folded into that
    // index: the SEC base registers do not move the unpacker (see _llk_unpack_dest_bank_tile_offset_). The tile counter
    // is zeroed in case a preceding op left it auto-incremented.
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_unpacr::UNP_A, l1_tile_idx);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_unpacr::UNP_A, _llk_unpack_dest_bank_tile_offset_() + dst_tile_idx);
}

/**
 * @brief Unpack-tilizes block_ct_dim tiles of the current row into DEST tiles [dst_tile_idx, dst_tile_idx +
 *        block_ct_dim) of the current section. No synchronization: bracket with the section handshake.
 *
 * @param l1_tile_idx: Column index of the first tile within the row set by @ref _llk_unpack_tilize_to_dest_set_src_offset_
 * @param dst_tile_idx: DEST tile index of the first tile, relative to the section base. dst_tile_idx + block_ct_dim must
 *        not exceed the section capacity (@ref get_dest_max_tiles). Pack reads the tiles back from the same indices.
 * @note Call @ref _llk_unpack_tilize_to_dest_init_ before this function.
 * @note Leaves the UNP_A source and DEST face index at 0 on return. The run addresses L1 and DEST through them and
 *       the MOP steps the DEST one per tile, while the tile placers of the other unpack families set only TILE_SEL,
 *       so a leftover would shift their first tile, in this program or the next one on the core (tt-metal #62275).
 */
inline void _llk_unpack_tilize_to_dest_(const std::uint32_t l1_tile_idx, const std::uint32_t dst_tile_idx)
{
    _llk_unpack_tilize_to_dest_set_counters_(l1_tile_idx, dst_tile_idx);
    ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    // Clear the face index the run addressed through (see the @note above).
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_unpacr::UNP_A, 0 /*Value*/);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_unpacr::UNP_A, 0 /*Value*/);
}

/**
 * @brief Unpack-tilizes num_tiles tiles of the current row, fewer than the init's block_ct_dim, into DEST tiles
 *        [dst_tile_idx, dst_tile_idx + num_tiles) of the current section.
 *
 * Issues the num_tiles UNPACR_TILIZE instructions directly instead of running the MOP: the same instruction as the
 * MOP's loop body for the first num_tiles - 1 tiles and its counter-reset form for the last. The MOP stays programmed
 * for block_ct_dim, so no reprogram (and no wait for the MOP to drain) is needed before or after, and a later
 * @ref _llk_unpack_tilize_to_dest_ finds the MOP as the init left it. Use it for the last, shorter run of a row that
 * block_ct_dim does not divide.
 *
 * @param buf_desc_id: Buffer descriptor id passed to @ref _llk_unpack_tilize_to_dest_init_
 * @param l1_tile_idx: Column index of the first tile within the row set by @ref _llk_unpack_tilize_to_dest_set_src_offset_
 * @param dst_tile_idx: DEST tile index of the first tile, relative to the section base. dst_tile_idx + num_tiles must
 *        not exceed the section capacity (@ref get_dest_max_tiles).
 * @param num_tiles: Tiles to unpack, at least 1 and less than the init's block_ct_dim
 * @note Same synchronization and counter rules as @ref _llk_unpack_tilize_to_dest_.
 */
inline void _llk_unpack_tilize_to_dest_partial_(
    const std::uint32_t buf_desc_id, const std::uint32_t l1_tile_idx, const std::uint32_t dst_tile_idx, const std::uint32_t num_tiles)
{
    LLK_ASSERT(num_tiles >= 1, "num_tiles must be at least 1");
    _llk_unpack_tilize_to_dest_set_counters_(l1_tile_idx, dst_tile_idx);
    for (std::uint32_t i = 1; i < num_tiles; i++)
    {
        TT_INSN(_llk_unpack_tilize_to_dest_tile_instrn_(buf_desc_id));
    }
    // The last tile resets the counters, as the last MOP iteration does.
    TT_INSN(_llk_unpack_tilize_to_dest_last_tile_instrn_(buf_desc_id));
    // Clear the face index the run addressed through (see @ref _llk_unpack_tilize_to_dest_).
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_unpacr::UNP_A, 0 /*Value*/);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_unpacr::UNP_A, 0 /*Value*/);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_common.h"
#include "llk_unpack_common.h"
#include "tensor_shape.h"

using namespace ckernel;
using namespace ckernel::trisc;

/**
 * @brief DEST rows one tile of tensor_shape spans: the per-tile stride math and pack use for the shape.
 *
 * A 4-face tile spans 64 rows. A tiny tile is laid out one face per 8-row slot at least, so 1x32..8x32 span 16 rows,
 * 16x32 32, as DstTileShape sizes them (get_dest_tile_size_log2); 16x16 spans 16 and 32x16 32.
 *
 * @param tensor_shape: Tile shape
 */
constexpr std::uint32_t _llk_unpack_to_dest_tile_rows_(const TensorShape& tensor_shape)
{
    return tensor_shape.total_num_faces() * tensor_shape.face_r_dim * tiny_face_stride(tensor_shape);
}

/**
 * @brief UNP_DEST tile counter value for DEST tile dst_tile_idx of the current bank.
 *
 * In units of the buffer descriptor's tile: a 4-face tile is one descriptor tile of 64 rows, a tiny tile is described
 * one face per descriptor tile of face_r_dim rows, so the index is scaled the way the pack side scales its source index
 * (@ref _llk_pack_). The DEST bank is part of the index: the SEC base registers do not move UNPACR_DEST.
 *
 * @param tensor_shape: Tile shape
 * @param dst_tile_idx: DEST tile index, relative to the current section base
 */
inline std::uint32_t _llk_unpack_to_dest_dst_tile_counter_(const TensorShape& tensor_shape, const std::uint32_t dst_tile_idx)
{
    if (tensor_shape.total_num_faces() == NUM_FACES)
    {
        return _llk_unpack_dest_bank_tile_offset_() + dst_tile_idx;
    }
    const std::uint32_t tiles_per_tile = tensor_shape.total_num_faces() * tiny_face_stride(tensor_shape);
    return (_get_dest_buffer_base_() >> rows_log2(tensor_shape.face_r_dim)) + dst_tile_idx * tiles_per_tile;
}

/**
 * @brief UNP_A source tile counter value for L1 tile l1_tile_idx: a tiny tile is one descriptor tile per face.
 *
 * @param tensor_shape: Tile shape
 * @param l1_tile_idx: Index into the L1 buffer of the tile
 */
constexpr std::uint32_t _llk_unpack_to_dest_src_tile_counter_(const TensorShape& tensor_shape, const std::uint32_t l1_tile_idx)
{
    return tensor_shape.total_num_faces() == NUM_FACES ? l1_tile_idx : l1_tile_idx * tensor_shape.total_num_faces();
}

/**
 * @brief MOP configuration for unpacking num_tiles tiles of a single operand directly into the math DEST register (UNP_DEST).
 *
 * One UNPACR_DEST per descriptor tile: one per run for a 4-face tile, one per face for a tiny tile. One MOP run unpacks
 * num_tiles tiles, contiguous in L1 and in DEST. Both the L1 and
 * DEST tile counters auto-increment, the DEST one by tiny_face_stride so faces shorter than 8 rows take 8-row slots,
 * the layout the pack side reads (@ref _llk_pack_mop_config_); back-to-back runs land consecutive tiles at consecutive
 * DEST positions. The caller handles synchronization. This MOP does not set dvalid.
 *
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is stored in the buffer descriptor table;
 *        the fixed per-engine BFD id (ckernel_buf_desc.h)
 * @param tensor_shape: Tile shape the descriptor was programmed with
 * @param num_tiles: Tiles unpacked per MOP run; the tiles must be contiguous in L1
 */
template <bool SET_DVALID = false>
inline void _llk_unpack_unary_operand_to_dest_mop_config_(
    const std::uint32_t buf_desc_id, const TensorShape& tensor_shape, const std::uint32_t num_tiles = 1)
{
    const std::uint32_t MOP_OUTER_LOOP = num_tiles;
    const std::uint32_t MOP_INNER_LOOP = tensor_shape.total_num_faces() == NUM_FACES ? 1 : tensor_shape.total_num_faces();

    const std::uint32_t unpack_tile_instrn =
        TT_OP_UNPACR_DEST_TILE_INC(tiny_face_stride(tensor_shape) /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 0 /*SetDatValid*/);

    ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, unpack_tile_instrn);
    if constexpr (SET_DVALID)
    {
        const std::uint32_t unpack_last_instrn =
            TT_OP_UNPACR_DEST_TILE_INC(tiny_face_stride(tensor_shape) /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 1 /*SetDatValid*/);
        temp.set_last_outer_loop_instr(unpack_last_instrn);
    }
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Initializes the unpacker to unpack a single operand directly into a borrowed DEST section.
 *
 * Like @ref _llk_unpack_unary_operand_init_, but writes to DEST instead of SrcA or SrcB. This path has its own MOP,
 * configured by @ref _llk_unpack_unary_operand_to_dest_mop_config_. Use either the borrowing handshake or the Dest
 * dvalid handshake to synchronize access to DEST, as described below.
 *
 * This init programs only the transpose config and the MOP. It leaves the DEST bank tracking unchanged, so it can
 * run inside a tile loop. Call @ref _llk_unpack_dest_init_ once per program to reset the bank tracking.
 *
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is stored in the buffer descriptor table;
 *        the fixed per-engine BFD id (ckernel_buf_desc.h)
 * @param tensor_shape: Tile shape the descriptor was programmed with (Continuous L1 access); defaults to 32x32. Tiny
 *        tiles land at the DEST layout the pack side reads (@ref _llk_unpack_to_dest_tile_rows_); pass the same shape
 *        to the tile / block calls.
 * @param num_tiles: Tiles unpacked per MOP run (default 1). A value above 1 requires contiguous L1 tiles and is for
 *        callers that run the MOP directly: @ref _llk_unpack_unary_operand_to_dest_tile_ then unpacks num_tiles tiles
 *        into consecutive DEST tiles, and @ref _llk_unpack_unary_operand_to_dest_block_ needs num_tiles == 1.
 * @note Transpose is forced off for both unpacker engines: UNP_DEST does not support it.
 * @note With semaphores, MATH or PACK lends its section through _llk_tile_regs_borrow_<FROM, UNPACK>.
 *       Both threads must call borrow before the tile or block operations and _llk_tile_regs_return_ afterward.
 *       The lender provides the exact base, so unpack does not switch banks on its own. The lender keeps ownership
 *       through MATH_PACK and advances its bank through the normal commit or release call after the loan ends.
 * @note Standalone tests can use the Dest dvalid handshake instead. Call @ref _llk_unpack_dest_init_ once and keep
 *       the software bank offset at zero. Do not call @ref _llk_unpack_dest_section_advance_, since Dest dvalid
 *       switches the bank in hardware. Finish each section with @ref _llk_unpack_dest_dvalid_section_done_.
 */
template <bool SET_DVALID = false>
inline void _llk_unpack_unary_operand_to_dest_init_(
    const std::uint32_t buf_desc_id, const TensorShape& tensor_shape = DEFAULT_TENSOR_SHAPE, const std::uint32_t num_tiles = 1)
{
    // The tiny tile strided reduce init leaves these set, clear them so this unpack writes every row.
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_NO_WRITE_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0 /*TRANSPOSE_EN forced false for UNP_DEST*/);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    _llk_unpack_unary_operand_to_dest_mop_config_<SET_DVALID>(buf_desc_id, tensor_shape, num_tiles);
}

/**
 * @brief Unpacks the tile(s) of the programmed MOP directly into the math DEST register starting at dst_tile_idx of
 *        the current section: one tile after an init with num_tiles == 1, otherwise num_tiles contiguous tiles. No synchronization.
 *
 * Any number of these calls, each at its own dst_tile_idx, form one section when bracketed by the section handshake
 * (per-section sequence at @ref _llk_unpack_unary_operand_to_dest_init_).
 *
 * @param l1_tile_idx: Index into the L1 buffer of the tile
 * @param dst_tile_idx: DEST tile index, relative to the current section base. Must be below the section's tile capacity
 *        for the sync mode, DEST width and tile shape (@ref get_dest_max_tiles, @ref _llk_unpack_to_dest_tile_rows_).
 *        The pack thread reads the tile back from the same index.
 * @param tensor_shape: Tile shape passed to @ref _llk_unpack_unary_operand_to_dest_init_; defaults to 32x32
 * @note Call @ref _llk_unpack_unary_operand_to_dest_init_ before this function.
 */
inline void _llk_unpack_unary_operand_to_dest_tile_(
    const std::uint32_t l1_tile_idx, const std::uint32_t dst_tile_idx, const TensorShape& tensor_shape = DEFAULT_TENSOR_SHAPE)
{
    // UNP_DEST is driven off the UNP_A bank's counters, in descriptor tiles (see the counter helpers above).
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, _llk_unpack_to_dest_src_tile_counter_(tensor_shape, l1_tile_idx));
    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, _llk_unpack_to_dest_dst_tile_counter_(tensor_shape, dst_tile_idx));
    ckernel_template::run_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Unpacks num_tiles tiles of a single operand, l1_tile_stride L1 tiles apart, directly into DEST tiles
 *        [dst_tile_idx, dst_tile_idx + num_tiles) of the current section. No synchronization.
 *
 * Same as num_tiles calls of @ref _llk_unpack_unary_operand_to_dest_tile_ at L1 indices l1_tile_stride apart and
 * consecutive DEST indices: the DEST counter is set once and auto-increments per MOP run, the L1 counter is set per
 * tile. Bracket with the section handshake like the tile call.
 *
 * @param l1_tile_idx: Index into the L1 buffer of the first tile of the block
 * @param dst_tile_idx: DEST tile index of the first tile, relative to the current section base. The pack thread reads
 *        the tiles back from the same indices.
 * @param num_tiles: Tiles in the block. dst_tile_idx + num_tiles must not exceed the section's tile capacity for the
 *        sync mode, DEST width and tile shape (@ref get_dest_max_tiles, @ref _llk_unpack_to_dest_tile_rows_).
 * @param l1_tile_stride: L1 tiles between consecutive tiles of the block: 1 for a contiguous block, the DFB stride when
 *        the buffer interleaves the entries of several threads (tt-metal #56194).
 * @param tensor_shape: Tile shape passed to @ref _llk_unpack_unary_operand_to_dest_init_; defaults to 32x32
 * @note Call @ref _llk_unpack_unary_operand_to_dest_init_ with num_tiles == 1 before this function: it runs the MOP once
 *       per tile, so a multi-tile MOP would write past the block and ignore l1_tile_stride.
 */
template <bool SET_DVALID = false, std::uint8_t BUF_DESC_ID = ckernel::trisc::BFD_ID_UNP0>
inline void _llk_unpack_unary_operand_to_dest_block_(
    const std::uint32_t l1_tile_idx,
    const std::uint32_t dst_tile_idx,
    const std::uint32_t num_tiles,
    const std::uint32_t l1_tile_stride = 1,
    const TensorShape& tensor_shape    = DEFAULT_TENSOR_SHAPE)
{
    // UNP_DEST is driven off the UNP_A bank's counters, in descriptor tiles (see the counter helpers above). The DEST
    // counter auto-increments one tile per run; the L1 counter is set per tile, since consecutive tiles of a strided
    // buffer are l1_tile_stride entries apart.
    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, _llk_unpack_to_dest_dst_tile_counter_(tensor_shape, dst_tile_idx));
    for (std::uint32_t i = 0; i < num_tiles; i++)
    {
        TT_SET_SRC_TILE_FACE_ROW_IDX(
            p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, _llk_unpack_to_dest_src_tile_counter_(tensor_shape, l1_tile_idx + i * l1_tile_stride));
        if constexpr (SET_DVALID)
        {
            if (i + 1 == num_tiles && tensor_shape.total_num_faces() == NUM_FACES)
            {
                TTI_UNPACR_DEST_TILE_INC(1 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, BUF_DESC_ID, 1 /*SetDatValid*/);
                continue;
            }
        }
        ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    }
    if constexpr (SET_DVALID)
    {
        if (tensor_shape.total_num_faces() != NUM_FACES)
        {
            _llk_unpack_dest_dvalid_section_done_<DstSync::SyncHalf>();
        }
    }
}

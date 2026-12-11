// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_common.h"
#include "cunpack_common.h"
#include "llk_assert.h"
#include "llk_unpack_common.h"
#include "llk_unpack_tilize.h"
#include "tensor_shape.h"

using namespace ckernel;

/*************************************************************************
 * LLK UNPACK MATMUL, INPUT 0 TILIZED FROM ROW-MAJOR L1
 *************************************************************************/

// A matmul whose input 0 is row-major in L1. UNP_B tilizes each input 0 tile straight into SrcB with UNPACR_TILIZE,
// so input 0 needs no tilize pass through DEST and the packer. UNP_A unpacks input 1 tiles into SrcA, as the tiled
// matmul does.
//
// Input 0 positions are L1 offsets from the start of its buffer descriptor, in rows one tile wide (32 datums), the unit
// of _llk_unpack_tilize_set_src_offset_. The row pitch is separate from the tile width, so a tile can start at any row
// of a source whose rows are wider than one tile, or that holds several tiles side by side.
//
// Two ways to run it:
//  - Block: one input 0 tile and ct_dim consecutive input 1 tiles a MOP run, the order of the tiled matmul block with
//    rt_dim = 1. See _llk_unpack_matmul_tilize_in0_mop_config_ and _llk_unpack_matmul_tilize_in0_block_.
//  - Single loads, in any order the math consumes them: _llk_unpack_matmul_tilize_in0_load_in0_,
//    _llk_unpack_matmul_tilize_in0_load_in1_ and the Z-counter walk _llk_unpack_matmul_tilize_in0_load_in0_z_.
//    The math side is _llk_math_matmul_reuse_tile_, which releases one source register a product, so each operand is
//    loaded only when it changes.

/**
 * @brief Configures UNP_B to tilize input 0 from row-major L1 into SrcB and UNP_A to unpack input 1 tiles into SrcA.
 *
 * Disables transpose on both unpackers, clears UNP_B's tile, face and row counters and writes UNP_B's UNPACK_TILIZE
 * strides. Formats come from the unpacker hardware configuration and are not changed here.
 *
 * @param tensor_shape: Input 0 tile shape. Only 32x32 tiles are supported.
 * @param row_pitch_faces: L1 distance between consecutive rows of input 0, in face rows (16 datums), values = 1 - 65535.
 *        A row-major source n tiles wide has a pitch of n * tensor_shape.num_faces_c_dim.
 * @param z_stride_faces: L1 step of UNP_B's source Z counter, in face rows (16 datums), values = 0 - 65535.
 *        tensor_shape.num_faces_c_dim steps to the next tile column; 32 rows' pitch steps to the tile below.
 * @note Program the buffer descriptors of both inputs before the first unpack.
 * @note On the math thread, pair with @ref _llk_math_matmul_init_ (block) or @ref _llk_math_matmul_reuse_init_ (single
 *       loads).
 */
inline void _llk_unpack_matmul_tilize_in0_init_(const TensorShape& tensor_shape, const std::uint32_t row_pitch_faces, const std::uint32_t z_stride_faces)
{
    LLK_ASSERT(!_llk_unpack_tilize_is_strided_(tensor_shape), "matmul input 0 tilize supports only 32x32 tiles");
    LLK_ASSERT(row_pitch_faces >= 1 && row_pitch_faces <= 0xFFFF, "row pitch exceeds the STRIDE_OFFSET_0 field");
    LLK_ASSERT(z_stride_faces <= 0xFFFF, "Z stride exceeds the TILIZE_SRC_Z_STRIDE field");

    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0 /*Value*/);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0 /*Value*/);

    // Whole-word writes, which also clear STRIDE_NO_WRITE left set by a strided reduce.
    ckernel::unpack::unpack_tilize_cfg_u unpk_cfg               = {};
    unpk_cfg.f.src_z_stride                                     = z_stride_faces;
    unpk_cfg.f.dst_z_stride                                     = 1; // a tile column in SrcB, in faces
    unpk_cfg.f.stride_val_source                                = 0; // row k reads from start + k * STRIDE_OFFSET_0
    unpk_cfg.f.stride_offset_0                                  = row_pitch_faces;
    cfg[THCON_UNPACKER1_REG1_UNPACK_TILIZE_SRC_Z_STRIDE_ADDR32] = unpk_cfg.val[0];
    cfg[THCON_UNPACKER1_REG2_UNPACK_STRIDE_OFFSET_0_ADDR32]     = unpk_cfg.val[2];
}

/**
 * @brief Programs the MOP for one K step of a [1, ct_dim] block: one input 0 tile, then ct_dim consecutive input 1
 * tiles.
 *
 * @param in0_buf_desc_id: Buffer descriptor of input 0 (UNP_B), values = 0 - 16
 * @param in1_buf_desc_id: Buffer descriptor of input 1 (UNP_A), values = 0 - 16
 * @param ct_dim: Input 1 tiles a run, values = 1 - MOP_LOOP_LEN_MAX
 * @note Call @ref _llk_unpack_matmul_tilize_in0_init_ first; @ref _llk_unpack_matmul_tilize_in0_block_ runs the MOP.
 */
inline void _llk_unpack_matmul_tilize_in0_mop_config_(const std::uint32_t in0_buf_desc_id, const std::uint32_t in1_buf_desc_id, const std::uint32_t ct_dim)
{
    LLK_ASSERT(ct_dim >= 1 && ct_dim <= MOP_LOOP_LEN_MAX, "ct_dim exceeds the MOP loop length");

    ckernel_template temp(1 /*outer*/, ct_dim, TT_OP_UNPACR0_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, in1_buf_desc_id, 1 /*SetDatValid*/));
    temp.set_start_op(TT_OP_UNPACR_TILIZE(
        0 /*Reserved*/, 1 /*Cntr_Reset_mask*/, 0 /*Dst_Z_Cntr_inc*/, 0 /*Src_Z_Cntr_inc*/, p_unpacr::UNP_B, in0_buf_desc_id, 1 /*SetDatValid*/));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Unpacks one K step of a [1, ct_dim] block: the input 0 tile at in0_row into SrcB, then input 1 tiles
 * in1_tile, in1_tile + 1, ... into SrcA.
 *
 * @param tensor_shape: Input 0 tile shape.
 * @param in0_row: L1 offset of the input 0 tile, in rows one tile wide from the buffer descriptor's base.
 * @param in1_tile: Index of the first input 1 tile from the buffer descriptor's base.
 * @note Call @ref _llk_unpack_matmul_tilize_in0_mop_config_ first.
 */
inline void _llk_unpack_matmul_tilize_in0_block_(const TensorShape& tensor_shape, const std::uint32_t in0_row, const std::uint32_t in1_tile)
{
    _llk_unpack_tilize_set_src_offset_<p_unpacr::UNP_B>(tensor_shape, in0_row);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0 /*Value*/);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0 /*Value*/);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0 /*Value*/);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, in1_tile);
    ckernel_template::run_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Tilizes the input 0 tile at in0_row into SrcB.
 *
 * Leaves UNP_B's counters cleared, so loads can follow each other in any order.
 *
 * @param tensor_shape: Input 0 tile shape.
 * @param in0_buf_desc_id: Buffer descriptor of input 0 (UNP_B), values = 0 - 16
 * @param in0_row: L1 offset of the tile, in rows one tile wide from the buffer descriptor's base.
 * @note Call @ref _llk_unpack_matmul_tilize_in0_init_ first. Each load sets SrcB's dvalid for one product of
 *       @ref _llk_math_matmul_reuse_tile_.
 */
inline void _llk_unpack_matmul_tilize_in0_load_in0_(const TensorShape& tensor_shape, const std::uint32_t in0_buf_desc_id, const std::uint32_t in0_row)
{
    _llk_unpack_tilize_set_src_offset_<p_unpacr::UNP_B>(tensor_shape, in0_row);
    TT_UNPACR_TILIZE(0 /*Reserved*/, 1 /*Cntr_Reset_mask*/, 0 /*Dst_Z_Cntr_inc*/, 0 /*Src_Z_Cntr_inc*/, p_unpacr::UNP_B, in0_buf_desc_id, 1 /*SetDatValid*/);
}

/**
 * @brief Tilizes the input 0 tile at UNP_B's source Z counter into SrcB, then steps the counter to the next tile or
 * back to the row set last.
 *
 * Walks the tiles z_stride_faces apart from one source offset (see @ref _llk_unpack_matmul_tilize_in0_init_), for a
 * walk that would otherwise write the offset register before every load.
 *
 * @param in0_buf_desc_id: Buffer descriptor of input 0 (UNP_B), values = 0 - 16
 * @param rewind: True to reset the counter after the load, so the next load reads the row set last. False to step it by
 *        one Z stride.
 * @note Set the walk's first row with @ref _llk_unpack_tilize_set_src_offset_ while the counter is at zero: after
 *       @ref _llk_unpack_matmul_tilize_in0_init_, @ref _llk_unpack_matmul_tilize_in0_load_in0_ or a rewinding load.
 */
inline void _llk_unpack_matmul_tilize_in0_load_in0_z_(const std::uint32_t in0_buf_desc_id, const bool rewind)
{
    if (rewind)
    {
        TT_UNPACR_TILIZE(
            0 /*Reserved*/, 1 /*Cntr_Reset_mask*/, 0 /*Dst_Z_Cntr_inc*/, 0 /*Src_Z_Cntr_inc*/, p_unpacr::UNP_B, in0_buf_desc_id, 1 /*SetDatValid*/);
    }
    else
    {
        TT_UNPACR_TILIZE(
            0 /*Reserved*/, 0 /*Cntr_Reset_mask*/, 0 /*Dst_Z_Cntr_inc*/, 1 /*Src_Z_Cntr_inc*/, p_unpacr::UNP_B, in0_buf_desc_id, 1 /*SetDatValid*/);
    }
}

/**
 * @brief Unpacks input 1 tile in1_tile into SrcA.
 *
 * @param in1_buf_desc_id: Buffer descriptor of input 1 (UNP_A), values = 0 - 16
 * @param in1_tile: Index of the tile from the buffer descriptor's base.
 * @note Call @ref _llk_unpack_matmul_tilize_in0_init_ first. Each load sets SrcA's dvalid for one product of
 *       @ref _llk_math_matmul_reuse_tile_.
 */
inline void _llk_unpack_matmul_tilize_in0_load_in1_(const std::uint32_t in1_buf_desc_id, const std::uint32_t in1_tile)
{
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0 /*Value*/);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, in1_tile);
    TT_UNPACR0_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 0 /*Src_Tile_Idx_Inc*/, in1_buf_desc_id, 1 /*SetDatValid*/);
}

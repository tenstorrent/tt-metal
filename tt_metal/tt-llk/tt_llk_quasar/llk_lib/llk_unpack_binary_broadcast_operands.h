// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_unpack_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_unpack.h"
using namespace ckernel;

/**
 * @brief Builds the MOP for unpacking binary operands with broadcast (SrcA and SrcB), tile by tile.
 *
 * Every broadcast mode packs only its unique source faces/rows into a single SrcB bank (1 SrcB dvalid
 * per tile, paired with 1 SrcA dvalid per tile). When @p use_row_unpack is set, ROW and SCALAR modes use
 * UNPACR1_ROW so SrcB reads only the broadcast row(s) rather than full 16-row faces. MX and integer SrcB
 * formats keep the full-face unpack (use_row_unpack = false).
 *
 * @tparam BROADCAST_TYPE: Broadcast mode, values = <ROW/COL/SCALAR>
 * @param buf_desc_id_0: BFD index for SrcA operand
 * @param buf_desc_id_1: BFD index for broadcast SrcB operand
 * @param tensor_shape: Shared tile shape
 * @param num_tiles: Number of tiles unpacked per MOP run
 * @param use_row_unpack: Use single-row UNPACR1_ROW for SrcB (false selects full-face unpack, the safe default)
 */
template <BroadcastType BROADCAST_TYPE>
inline void _llk_unpack_binary_broadcast_operands_mop_config_(
    const std::uint32_t buf_desc_id_0,
    const std::uint32_t buf_desc_id_1,
    const TensorShape& tensor_shape,
    const std::uint32_t num_tiles,
    const bool use_row_unpack = false)
{
    static_assert((BROADCAST_TYPE != BroadcastType::NONE), "Broadcast type cannot be NONE for this operation");

    const std::uint32_t num_faces          = tensor_shape.total_num_faces();
    const std::uint32_t MOP_OUTER_LOOP     = num_tiles;
    constexpr std::uint32_t MOP_INNER_LOOP = 1;
    const bool per_face_l1                 = num_faces != 1u && num_faces != NUM_FACES;

    if (per_face_l1)
    {
        const std::uint32_t dest_stride = tiny_face_stride(tensor_shape);
        const bool two_unique_srcb_faces =
            (BROADCAST_TYPE == BroadcastType::ROW && tensor_shape.num_faces_c_dim > 1u) ||
            (BROADCAST_TYPE == BroadcastType::COL && tensor_shape.num_faces_r_dim > 1u);
        const bool explicit_1row_2face = (tensor_shape.face_r_dim == 1u && num_faces == 2u && use_row_unpack);

        const std::uint32_t srcb_replay_len        = two_unique_srcb_faces ? (explicit_1row_2face ? 2u : 3u) : 0u;
        const std::uint32_t srca_row_idx_reset     = explicit_1row_2face ? 0u : 1u;
        const std::uint32_t srca_replay_len        = srca_row_idx_reset + num_faces;
        const std::uint32_t srca_replay_start      = srcb_replay_len;

        if (two_unique_srcb_faces)
        {
            load_replay_buf(
                0u,
                srcb_replay_len,
                false /*exec_while_loading*/,
                0 /*set_mutex*/,
                0 /*last*/,
                [=]
                {
                    if (explicit_1row_2face)
                    {
                        TT_UNPACR1_ROW(0, 0, 0, 0, 0, 1, buf_desc_id_1, 0 /*Set Dvalid*/);
                        TT_UNPACR1_ROW(padded_face_rows(tensor_shape) /*Dst_Row*/, 0 /*Src_Row*/, 0 /*Dst_Face*/, 0 /*Src_Face*/, 0, 1 /*Src_Tile_Inc*/, buf_desc_id_1, 1 /*Set Dvalid*/);
                        return;
                    }
                    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, 0);
                    if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
                    {
                        if (use_row_unpack && tensor_shape.face_r_dim == MAX_FACE_R_DIM)
                        {
                            // Tile/face offset increment fields are log-encoded; the raw value is only valid for a unit stride.
                            LLK_ASSERT(dest_stride == 1u, "UNPACR1_ROW dest offset increment assumes unit tiny-face stride");
                            TT_UNPACR1_ROW(0, 0, 0, 0, dest_stride, 1, buf_desc_id_1, 0 /*Set Dvalid*/);
                            TT_UNPACR1_ROW(0, 0, 0, 0, 0, 1, buf_desc_id_1, 1 /*Set Dvalid*/);
                            return;
                        }
                    }
                    TT_UNPACR1_TILE_INC(dest_stride /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id_1, 0 /*Set Dvalid*/);
                    TT_UNPACR1_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id_1, 1 /*Set Dvalid*/);
                });
        }

        load_replay_buf(
            srca_replay_start,
            srca_replay_len,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            [=]
            {
                if (explicit_1row_2face)
                {
                    TT_UNPACR0_ROW(0, 0, 0, 0, 0, 1, buf_desc_id_0, 0 /*Set Dvalid*/);
                    TT_UNPACR0_ROW(padded_face_rows(tensor_shape) /*Dst_Row*/, 0 /*Src_Row*/, 0 /*Dst_Face*/, 0 /*Src_Face*/, 0, 1 /*Src_Tile_Inc*/, buf_desc_id_0, 1 /*Set Dvalid*/);
                    return;
                }
                TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
                for (std::uint32_t face = 0; face < num_faces; ++face)
                {
                    const bool last_face = face + 1u == num_faces;
                    TT_UNPACR0_TILE_INC(last_face ? 0u : dest_stride, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id_0, last_face ? 1u : 0u /*Set Dvalid*/);
                }
            });

        std::uint32_t srcb_instrn;
        if (two_unique_srcb_faces)
        {
            srcb_instrn = TT_OP_REPLAY(0, srcb_replay_len, 0, 0, 0, 0);
        }
        else if (use_row_unpack && BROADCAST_TYPE != BroadcastType::COL && tensor_shape.face_r_dim > 1u)
        {
            // Src tile offset increment is log-encoded; the raw num_faces is only valid for 2 faces (+2).
            LLK_ASSERT(num_faces == 2u, "UNPACR1_ROW src offset increment assumes two faces");
            srcb_instrn = TT_OP_UNPACR1_ROW(0, 0, 0, 0, 0, num_faces, buf_desc_id_1, 1 /*Set Dvalid*/);
        }
        else
        {
            srcb_instrn = TT_OP_UNPACR1_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, num_faces /*Src_Tile_Idx_Inc*/, buf_desc_id_1, 1 /*Set Dvalid*/);
        }

        ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, srcb_instrn);
        temp.set_start_op(TT_OP_REPLAY(srca_replay_start, srca_replay_len, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    const std::uint32_t unpack_srca_tile_inc = TT_OP_UNPACR0_TILE_INC(0, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id_0, 1 /*Set Dvalid*/);

    if (num_faces == 1u)
    {
        const std::uint32_t unpack_srcb = (use_row_unpack && BROADCAST_TYPE != BroadcastType::COL && tensor_shape.face_r_dim > 1u)
            ? TT_OP_UNPACR1_ROW(0, 0, 0, 0, 0, 1 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id_1, 1 /*Set Dvalid*/)
            : TT_OP_UNPACR1_TILE_INC(0, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id_1, 1 /*Set Dvalid*/);
        ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, unpack_srca_tile_inc, unpack_srcb);
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    // Full 32x32 tile (4 faces)
    if constexpr (BROADCAST_TYPE == BroadcastType::SCALAR)
    {
        const std::uint32_t unpack_srcb = use_row_unpack
            ? TT_OP_UNPACR1_ROW(0 /*Dst_Row*/, 0 /*Src_Row*/, 0 /*Dst_Face*/, 0 /*Src_Face*/, 0, 1 /*Src_Tile_Inc*/, buf_desc_id_1, 1 /*Set Dvalid*/)
            : TT_OP_UNPACR1_FACE(0 /*Dst_Face*/, 0 /*Src_Face*/, 0, 1 /*Src_Tile_Inc*/, buf_desc_id_1, 1 /*Set Dvalid*/);
        ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, unpack_srca_tile_inc, unpack_srcb);
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }
    else if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
    {
        load_replay_buf(
            0u,
            2u,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            [buf_desc_id_1, use_row_unpack]
            {
                if (use_row_unpack)
                {
                    TT_UNPACR1_ROW(0 /*Dst_Row*/, 0 /*Src_Row*/, 0 /*Dst_Face*/, 0 /*Src_Face*/, 0, 0, buf_desc_id_1, 0 /*Set Dvalid*/);
                    TT_UNPACR1_ROW(0 /*Dst_Row*/, 0 /*Src_Row*/, 1 /*Dst_Face*/, 1 /*Src_Face*/, 0, 1, buf_desc_id_1, 1 /*Set Dvalid*/);
                }
                else
                {
                    TT_UNPACR1_FACE(0 /*Dst_Face*/, 0 /*Src_Face*/, 0, 0, buf_desc_id_1, 0 /*Set Dvalid*/);
                    TT_UNPACR1_FACE(1 /*Dst_Face*/, 1 /*Src_Face*/, 0, 1, buf_desc_id_1, 1 /*Set Dvalid*/);
                }
            });

        ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, unpack_srca_tile_inc, TT_OP_REPLAY(0, 2, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else // COL
    {
        load_replay_buf(
            0u,
            2u,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            [buf_desc_id_1]
            {
                TT_UNPACR1_FACE(0 /*Dst_Face*/, 0 /*Src_Face*/, 0, 0, buf_desc_id_1, 0 /*Set Dvalid*/);
                TT_UNPACR1_FACE(1 /*Dst_Face*/, 2 /*Src_Face*/, 0, 1, buf_desc_id_1, 1 /*Set Dvalid*/);
            });

        ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, unpack_srca_tile_inc, TT_OP_REPLAY(0, 2, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
}

/**
 * @brief Initializes unpackers 0 and 1 for binary broadcast (single-bank SrcA + SrcB per tile).
 *
 * @tparam BROADCAST_TYPE: Broadcast mode, values = <ROW/COL/SCALAR>
 * @param buf_desc_id_0: BFD index for SrcA operand
 * @param buf_desc_id_1: BFD index for broadcast SrcB operand
 * @param tensor_shape: Shared tile shape
 * @param num_tiles: Number of tiles unpacked per call (default NUM_TILES)
 * @param src_b_format: L1 DataFormat of SrcB operand (enables single-row UNPACR1_ROW for non-MX formats;
 *        defaults to DataFormat::Invalid which safely falls back to full-face unpack)
 * @note Pair with @ref _llk_math_eltwise_binary_broadcast_init_ on TRISC1; re-run init on format or shape change.
 * @note MX and integer (including 4-bit) SrcB formats use the full-face unpack; other formats use UNPACR1_ROW.
 */
template <BroadcastType BROADCAST_TYPE>
inline void _llk_unpack_binary_broadcast_operands_init_(
    const std::uint32_t buf_desc_id_0,
    const std::uint32_t buf_desc_id_1,
    const TensorShape& tensor_shape,
    const std::uint32_t num_tiles  = NUM_TILES,
    const DataFormat src_b_format  = DataFormat::Invalid)
{
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_NO_WRITE_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0);
    LLK_ASSERT(
        tensor_shape.total_num_faces() != NUM_FACES || tensor_shape.face_r_dim == MAX_FACE_R_DIM,
        "Binary broadcast unpack four-face tiles require 16-row faces");
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_binary_broadcast_operands_init_", tensor_shape);
    LLK_ASSERT(
        BROADCAST_TYPE == BroadcastType::SCALAR || tensor_shape.num_faces_r_dim != 2u || tensor_shape.num_faces_c_dim != 1u,
        "32x16 (two faces stacked in rows) ROW/COL broadcast is unsupported: it fails golden checks and is not in the test sweep");
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_A, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0);

    // Integer SrcB (including 4-bit, which widens to 8-bit) keeps the full-face unpack path, like MX.
    const bool is_int_srcb = (src_b_format == DataFormat::Int4 || src_b_format == DataFormat::UInt4 ||
                              src_b_format == DataFormat::Int8 || src_b_format == DataFormat::UInt8 ||
                              src_b_format == DataFormat::Int16 || src_b_format == DataFormat::UInt16 ||
                              src_b_format == DataFormat::Int32);
    const bool use_row_unpack = (src_b_format != DataFormat::Invalid) && !is_mx_format(src_b_format) && !is_int_srcb;

    _llk_unpack_binary_broadcast_operands_mop_config_<BROADCAST_TYPE>(buf_desc_id_0, buf_desc_id_1, tensor_shape, num_tiles, use_row_unpack);
}

/**
 * @brief Unpacks binary broadcast operands from L1 into SrcA and SrcB.
 *
 * @param start_l1_tile_idx_0: Starting L1 tile index for SrcA
 * @param start_l1_tile_idx_1: Starting L1 tile index for SrcB
 * @param tensor_shape: Tile shape matching @ref _llk_unpack_binary_broadcast_operands_init_
 * @note Call @ref _llk_unpack_binary_broadcast_operands_init_ first: it programs the MOP and zeroes the UNP_A/UNP_B destination counters this function relies on.
 */
inline void _llk_unpack_binary_broadcast_operands_(
    const std::uint32_t start_l1_tile_idx_0, const std::uint32_t start_l1_tile_idx_1, const TensorShape& tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    const std::uint32_t hw_tiles_per_sw_tile = tensor_shape.total_num_faces() == NUM_FACES ? 1u : tensor_shape.total_num_faces();
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, start_l1_tile_idx_0 * hw_tiles_per_sw_tile);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, start_l1_tile_idx_1 * hw_tiles_per_sw_tile);

    // Runs MOP
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
}

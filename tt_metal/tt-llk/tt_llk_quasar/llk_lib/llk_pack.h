// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_pack_common.h"
#include "tensor_shape.h"

using namespace ckernel;

// Per-launch MOP outer loop count override: outer[5:0] goes in bits [14:9] of zmask_lo8_or_loop_count (above the
// 9-bit inner count), outer[9:6] in loop_count.
constexpr std::uint32_t PACK_MOP_MAX_OUTER_LOOP      = 1023;
constexpr std::uint32_t PACK_MOP_OUTER_LOOP_LO_BITS  = 6;
constexpr std::uint32_t PACK_MOP_OUTER_LOOP_LO_MASK  = 0x3F;
constexpr std::uint32_t PACK_MOP_OUTER_LOOP_LO_SHIFT = 9;

namespace ckernel::trisc
{
// Pre-encoded TT_OP_PACR0_TILE_INC for single-tile fast path (0 when num_tiles != 1 or unsupported face count).
// Per pack TRISC (tt-llk#1678): ENV_LLK_INFRA uses a plain static, the metal build a thread_local.
#ifdef ENV_LLK_INFRA
static std::uint32_t pack0_direct_op = 0;
#else
inline thread_local std::uint32_t pack0_direct_op = 0;
#endif
} // namespace ckernel::trisc

/**
 * @brief Builds the MOP for packing contiguous tiles from the math destination register via Packer 0.
 *
 * Packer 1 (SrcS / PACR1) is not supported here: it requires autoloop programming; use
 * _llk_pack_srcs_config_ / _llk_pack_srcs_ in llk_srcs.h instead.
 *
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 *        stored in the buffer descriptor table; the fixed per-engine BFD id (ckernel_buf_desc.h)
 * @param num_tiles: Number of tiles to pack at a time.
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 */
inline void _llk_pack_mop_config_(const std::uint8_t buf_desc_id, const std::uint32_t num_tiles, const TensorShape& tensor_shape)
{
    const std::uint32_t MOP_OUTER_LOOP = num_tiles;
    const std::uint32_t MOP_INNER_LOOP =
        (static_cast<std::uint32_t>(tensor_shape.total_num_faces()) == NUM_FACES) ? 1 : static_cast<std::uint32_t>(tensor_shape.total_num_faces());

    const std::uint32_t src_tile_idx_inc = tensor_shape.total_num_faces() < NUM_FACES ? tiny_face_stride(tensor_shape) : 1;
    const std::uint32_t pack_instrn =
        TT_OP_PACR0_TILE_INC(1 /*Dst_Tile_Idx_Inc*/, src_tile_idx_inc /*Src_Tile_Idx_Inc*/, buf_desc_id, 0 /*ClrDatValid*/);

    ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, pack_instrn);
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Initializes the packer for packing contiguous tiles via Packer 0.
 *
 * Programs the pack MOP.
 *
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 *        stored in the buffer descriptor table; the fixed per-engine BFD id (ckernel_buf_desc.h)
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 * @param num_tiles: Number of tiles to pack at a time.
 * @note @ref _llk_pack_ is the matching execute call on this thread.
 */
inline void _llk_pack_init_(const std::uint8_t buf_desc_id, const TensorShape& tensor_shape, const std::uint32_t num_tiles = NUM_TILES)
{
    // Clear all sub-counters (TILE, FACE, ROW) to wipe residual state a prior op
    // (e.g. strided pack_untilize) may have left behind.
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);

    const std::uint32_t total_faces = static_cast<std::uint32_t>(tensor_shape.total_num_faces());
    const bool is_full              = (total_faces == NUM_FACES);
    if (num_tiles == 1 && (is_full || total_faces == 1 || total_faces == 2))
    {
        const std::uint32_t src_inc     = is_full ? 1 : tiny_face_stride(tensor_shape);
        ckernel::trisc::pack0_direct_op = TT_OP_PACR0_TILE_INC(1 /*Dst_Tile_Idx_Inc*/, src_inc /*Src_Tile_Idx_Inc*/, buf_desc_id, 0 /*ClrDatValid*/);
    }
    else
    {
        ckernel::trisc::pack0_direct_op = 0;
    }

    _llk_pack_mop_config_(buf_desc_id, num_tiles, tensor_shape);
}

/**
 * @brief Packs out tiles from the math destination register to L1 via Packer 0.
 *
 * @param start_math_dest_tile_idx: The tile index into the math destination register that the packer starts packing from.
 * @param start_l1_tile_idx: The tile index into the L1 output buffer that the packer starts packing into.
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 * @param num_tiles: Per-launch tile count override (1..1023), or 0 to use the count programmed by init.
 * @note Call @ref _llk_pack_init_ with matching template args before this function.
 */
inline void _llk_pack_(
    const std::uint32_t start_math_dest_tile_idx, const std::uint32_t start_l1_tile_idx, const TensorShape& tensor_shape, const std::uint32_t num_tiles = 0)
{
    LLK_ASSERT(num_tiles <= PACK_MOP_MAX_OUTER_LOOP, "Pack tile count must fit the 10-bit MOP outer loop count");

    const std::uint32_t total_faces  = static_cast<std::uint32_t>(tensor_shape.total_num_faces());
    const bool is_full               = (total_faces == NUM_FACES);
    std::uint32_t math_dest_tile_idx = start_math_dest_tile_idx;
    std::uint32_t l1_tile_idx        = start_l1_tile_idx;

    if (!is_full) // using tiny-tiles
    {
        // For face_r_dim >= 8, dest is dense with tiles. For face_r_dim < 8, dest is sparse and tiles are placed every 8 rows.
        // HW defined tiny-tile is registered with 1 face. To map to SW defined tile with different faces, the indices must be multiplied to get the correct
        // offset.
        math_dest_tile_idx = start_math_dest_tile_idx * total_faces * tiny_face_stride(tensor_shape);
        l1_tile_idx        = start_l1_tile_idx * total_faces;
    }

    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, math_dest_tile_idx);
    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, l1_tile_idx);

    // Direct single-tile fast path: emit pre-encoded PACR0_TILE_INC without MOP launch overhead.
    if (num_tiles == 0)
    {
        const std::uint32_t direct_op = ckernel::trisc::pack0_direct_op;
        if (direct_op != 0)
        {
            TT_INSN(direct_op);
            if (!is_full && total_faces == 2)
            {
                TT_INSN(direct_op);
            }
            return;
        }
    }

    if (num_tiles == 0)
    {
        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    }
    else
    {
        TT_MOP(1 /*mop_type*/, 0 /*done*/, num_tiles >> PACK_MOP_OUTER_LOOP_LO_BITS, (num_tiles & PACK_MOP_OUTER_LOOP_LO_MASK) << PACK_MOP_OUTER_LOOP_LO_SHIFT);
    }
}

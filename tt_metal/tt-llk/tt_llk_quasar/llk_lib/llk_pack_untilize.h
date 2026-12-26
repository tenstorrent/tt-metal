// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_common.h"
#include "cpack_common.h"
#include "llk_assert.h"
#include "llk_pack_common.h"
#include "tensor_shape.h"

using namespace ckernel;

namespace llk_pack_untilize_detail
{
#ifdef ENV_LLK_INFRA
static bool strided_mop_leaves_src_zero       = false;
static bool strided_mop_uses_abs_src          = false;
static std::uint32_t strided_last_src_row_idx = 0;
#else
inline thread_local bool strided_mop_leaves_src_zero       = false;
inline thread_local bool strided_mop_uses_abs_src          = false;
inline thread_local std::uint32_t strided_last_src_row_idx = 0;
#endif
}

/**
 * @brief Sets the L1 destination offset for 32x32 blocks whose L1 tile index exceeds the 11-bit Dst Z counter range.
 *
 * The Dst Z counter carries only 11 bits (@ref ckernel::trisc::FACE_SEL_IDX_LIMIT), so larger L1 tile offsets go
 * through this register. The offset is in units of 16 datums (one face row), so it is the number of face rows in a
 * row of tiles.
 *
 * @param tensor_shape: Tile shape info: num faces, face row/col dim, etc.
 * @param l1_base_idx: L1 offset of the first tile of the current block, in tile widths (see @ref _llk_pack_untilize_).
 * @note @ref _llk_pack_untilize_ calls this only for the large-offset fallback, before the MOP that writes the block,
 *       and restores the register to 0 after that MOP.
 */
inline void _llk_pack_untilize_set_dst_offset_(const TensorShape& tensor_shape, const std::uint32_t l1_base_idx)
{
    const std::uint32_t dst_addr_offset_face_rows = l1_base_idx * tensor_shape.num_faces_c_dim;
    LLK_ASSERT(dst_addr_offset_face_rows <= THCON_PACKER0_REG0_UNTILIZE_DST_ADDR_OFFSET_MASK, "L1 offset exceeds the untilize dst address offset field");

    cfg_rmw(THCON_PACKER0_REG0_UNTILIZE_DST_ADDR_OFFSET_RMW, dst_addr_offset_face_rows);
}

/**
 * @brief Builds the MOP for pack untilize of contiguous tiles; works only with Packer 0.
 *
 * One MOP run packs num_tiles tiles while untilizing: a block row of BLOCK_CT_DIM tiles (default), or, for the multi-row
 * BLOCK_CT_DIM == 1 case, one tile per tile row.
 *
 * @tparam BLOCK_CT_DIM: c_dim of tiles in each block (<= MOP_LOOP_LEN_MAX).
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 *        stored in the buffer descriptor table, values = 16 - 31
 * @param num_tiles: Tiles packed per MOP run (default BLOCK_CT_DIM, <= MOP_LOOP_LEN_MAX).
 */
template <std::uint32_t BLOCK_CT_DIM>
inline void _llk_pack_untilize_mop_config_(
    const std::uint8_t buf_desc_id, const std::uint32_t num_tiles = BLOCK_CT_DIM, const bool clr_dvalid = false, const bool split_last_tile = false)
{
    constexpr std::uint32_t MOP_OUTER_LOOP = 1;
    const std::uint32_t MOP_INNER_LOOP     = split_last_tile ? (num_tiles - 1u) : num_tiles;

    std::uint32_t pack_instrn = TT_OP_PACR_UNTILIZE(0, 0, 1 /*inc Dst (L1) ctr*/, 1 /*inc Src ctr*/, 0 /*Packer 0 Sel*/, buf_desc_id, 0);
    ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, pack_instrn);
    if (!split_last_tile)
    {
        std::uint32_t reset_src_and_dst_reg_instrn =
            TT_OP_PACR_UNTILIZE(0, 3 /*Cntr_Reset_Mask*/, 0 /*inc Dst (L1) ctr*/, 0 /*inc Src ctr*/, 0, buf_desc_id, clr_dvalid ? 1u : 0u /*Clr Dvalid*/);
        temp.set_last_outer_loop_instr(reset_src_and_dst_reg_instrn);
    }
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Builds the MOP for pack of a row of tiles, using strided reads to untilize.
 *
 * @tparam FULL_CT_DIM: Number of tiles per block in c_dim * number of blocks = full c_dim size of the tensor.
 * @tparam BLOCK_CT_DIM: c_dim of tiles in each block (<= MOP_LOOP_LEN_MAX).
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 *        stored in the buffer descriptor table, values = 16 - 31
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc.
 * @param block_rt_dim_mop: Tile rows one MOP run packs (default 1). Above 1 needs BLOCK_CT_DIM == 1 or a strided tile shape, see
 *        @ref _llk_pack_untilize_mop_rt_dim_.
 */
template <std::uint32_t FULL_CT_DIM, std::uint32_t BLOCK_CT_DIM>
inline void _llk_pack_untilize_strided_mop_config_(
    const std::uint8_t buf_desc_id,
    const TensorShape& tensor_shape,
    const std::uint32_t block_rt_dim_mop = 1,
    const bool clr_dvalid = false)
{
    using ckernel::pack::PACR_STRIDE_ROWS;
    const std::uint32_t face_dest_rows      = padded_face_rows(tensor_shape);
    const std::uint32_t tile_dest_rows      = padded_tile_rows(tensor_shape);
    const std::uint32_t num_row_groups      = (tensor_shape.face_r_dim + PACR_STRIDE_ROWS - 1) / PACR_STRIDE_ROWS;
    const std::uint32_t l1_row_stride       = tensor_shape.num_faces_c_dim * FULL_CT_DIM;
    const std::uint32_t block_face_columns  = BLOCK_CT_DIM * tensor_shape.num_faces_c_dim;
    const std::uint32_t next_tile_dest_rows = tile_dest_rows - (tensor_shape.num_faces_c_dim - 1) * face_dest_rows;
    LLK_ASSERT(
        tensor_shape.num_faces_r_dim == 1 || (tensor_shape.num_faces_c_dim == 1 && num_row_groups * PACR_STRIDE_ROWS == face_dest_rows),
        "Strided pack untilize steps into the second face row only when it follows the first in Dest");
    const std::uint32_t num_outer_loops = tensor_shape.num_faces_r_dim * num_row_groups;
    llk_pack_untilize_detail::strided_mop_uses_abs_src    = false;
    llk_pack_untilize_detail::strided_mop_leaves_src_zero = true;

    // Packs one 4-row group of a face, then steps L1 by 2^l1_inc_log2 face columns and Dest by dest_rows_to_next_face
    // (0 resets the Src row counter instead of stepping it).
    const auto pack_face_rows = [buf_desc_id](const std::uint32_t dest_rows_to_next_face, const std::uint32_t l1_inc_log2 = 0, const std::uint32_t clr_dv = 0)
    {
        return TT_OP_PACR_STRIDE(
            dest_rows_to_next_face / PACR_STRIDE_ROWS /*Src_Row_Idx_or_Inc_Mul4*/,
            1 /*Src_Row_Idx_Inc*/,
            l1_inc_log2 /*L1_Tile_Idx_or_Tile_Idx_Inc: 0->+1, 1->+2, ..., 7->+128*/,
            1 /*Tile_Idx_Inc*/,
            0 /*L1_16datums_Row_Index*/,
            buf_desc_id,
            0 /*PackerSel*/,
            clr_dv /*ClrDatValid*/);
    };

    constexpr std::uint32_t MAX_PACR_STRIDE_L1_INC = 128;
    // Widest block that uses the tile-major MOP; wider blocks keep row-major L1 writes to avoid strided bank contention.
    constexpr std::uint32_t MAX_TILE_MAJOR_CT_DIM = 4;
    const std::uint32_t group_l1_step              = PACR_STRIDE_ROWS * l1_row_stride;
    const std::uint32_t reset_row_idx              = pack_face_rows(0 /*dest_rows_to_next_face*/);
    const bool group_l1_step_pow2 = (group_l1_step <= MAX_PACR_STRIDE_L1_INC) && ((group_l1_step & (group_l1_step - 1)) == 0);
    // With one tile per block and one face column (16x16, 32x16), consecutive faces and consecutive tile rows in Dest
    // are both contiguous (+4 rows per group, +4 * FULL_CT_DIM in L1).
    const std::uint32_t total_single_col_groups =
        (BLOCK_CT_DIM == 1 && tensor_shape.num_faces_c_dim == 1) ? (block_rt_dim_mop * num_outer_loops) : num_outer_loops;

    // Multi-row strided MOP for 2-face-column single-group tiles (1x32, 2x32, 4x32):
    // every face steps Dest by +8 rows directly into the next face/tile/row.
    if (block_rt_dim_mop > 1 && tensor_shape.num_faces_c_dim == 2 && num_outer_loops == 1 && (BLOCK_CT_DIM == 1 || FULL_CT_DIM == BLOCK_CT_DIM))
    {
        const std::uint32_t tile_row_l1_step = tensor_shape.face_r_dim * l1_row_stride;
        const std::uint32_t row_l1_gap       = tile_row_l1_step - block_face_columns;
        if (row_l1_gap == 0)
        {
            // Fully contiguous across both columns and rows (e.g. 1x32 with FULL_CT_DIM == BLOCK_CT_DIM): zero end ops.
            ckernel_template temp(block_rt_dim_mop, BLOCK_CT_DIM, pack_face_rows(face_dest_rows, 0), pack_face_rows(next_tile_dest_rows, 0));
            temp.set_last_outer_loop_instr(pack_face_rows(0 /*reset Src row idx*/, 0, clr_dvalid ? 1u : 0u));
            temp.program_bank0_sw_cntl(instrn_buffer);
            return;
        }
        ckernel_template temp(block_rt_dim_mop, BLOCK_CT_DIM, pack_face_rows(face_dest_rows, 0), pack_face_rows(next_tile_dest_rows, 0));
        temp.set_last_outer_loop_instr(pack_face_rows(0 /*reset Src row idx*/, 0, clr_dvalid ? 1u : 0u));
        temp.set_end_op(TT_OP_INC_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, row_l1_gap));
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    // Single-column fold: one tile per block and one face column, one PACR_STRIDE per row group steps L1 and Dest.
    if (BLOCK_CT_DIM == 1 && tensor_shape.num_faces_c_dim == 1 && total_single_col_groups > 1 && group_l1_step_pow2)
    {
        const std::uint32_t l1_inc_log2 = static_cast<std::uint32_t>(__builtin_ctz(group_l1_step));
        ckernel_template temp(total_single_col_groups, 1, pack_face_rows(PACR_STRIDE_ROWS, l1_inc_log2));
        temp.set_last_outer_loop_instr(pack_face_rows(0 /*reset Src row idx*/, 0, clr_dvalid ? 1u : 0u));
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    // Production-safe single-section 16x16 optimizations (Tile_Idx_Inc=1 works for any l1_tile_idx/DFB offset;
    // gated on clr_dvalid so dest_idx is guaranteed 0 across the entire Dest bank).
    const std::uint32_t tile_rows_mul4 = tile_dest_rows / PACR_STRIDE_ROWS;
    if (clr_dvalid && block_rt_dim_mop == 2 && FULL_CT_DIM == 2 && BLOCK_CT_DIM == 2 && tensor_shape.num_faces_c_dim == 1 &&
        num_outer_loops == 4 && tile_rows_mul4 * 4u <= 64u)
    {
        const auto pack_abs_src = [buf_desc_id](const std::uint32_t abs_dest_mul4, const std::uint32_t l1_inc_log2, const std::uint32_t clr_dv = 0)
        {
            return TT_OP_PACR_STRIDE(abs_dest_mul4, 0 /*abs Src*/, l1_inc_log2, 1 /*Tile_Idx_Inc*/, 0, buf_desc_id, 0, clr_dv);
        };
        const std::uint32_t l1_inc_log2 = static_cast<std::uint32_t>(__builtin_ctz(group_l1_step)); // +8
        const std::uint32_t neg_rewind  = (ckernel::trisc::TILE_SEL_IDX_LIMIT - (8u * group_l1_step - 1u)) & (ckernel::trisc::TILE_SEL_IDX_LIMIT - 1);
        load_replay_buf(0, 16u, false, 0, 0, [&] {
            for (std::uint32_t r = 0; r < 2u; ++r)
            {
                for (std::uint32_t g = 0; g < 4u; ++g)
                {
                    TT_INSN(pack_abs_src((r * 2u) * tile_rows_mul4 + g, l1_inc_log2, 0u));
                }
            }
            for (std::uint32_t r = 0; r < 2u; ++r)
            {
                for (std::uint32_t g = 0; g < 4u; ++g)
                {
                    const bool is_last = (r == 1u && g == 3u);
                    TT_INSN(pack_abs_src((r * 2u + 1u) * tile_rows_mul4 + g, l1_inc_log2, is_last ? 1u : 0u));
                }
            }
        });
        llk_pack_untilize_detail::strided_mop_uses_abs_src = true;
        ckernel_template temp(
            1,
            1,
            TT_OP_REPLAY(0, 8u, 0, 0, 0, 0),
            TT_OP_INC_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, neg_rewind));
        temp.set_end_op(TT_OP_REPLAY(8u, 8u, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    // Multi-row tile-major replay MOP for 1-face-column blocks (16x16/32x16 2x2 etc., FULL_CT_DIM == BLOCK_CT_DIM):
    // Record one tile row (col 0..BLOCK_CT_DIM-1 with L1 rewind between cols, final col ending at +1 = start of next tile row!)
    // in replay buffer; MOP runs (block_rt_dim_mop - 1) full rows + last row ending with Src reset + optional ClrDatValid!
    if (block_rt_dim_mop > 1 && FULL_CT_DIM == BLOCK_CT_DIM && tensor_shape.num_faces_c_dim == 1 && BLOCK_CT_DIM > 1 && BLOCK_CT_DIM <= 4 &&
        num_outer_loops > 1 && group_l1_step_pow2 && (BLOCK_CT_DIM * num_outer_loops + BLOCK_CT_DIM - 2 <= 16u))
    {
        const std::uint32_t l1_inc_log2 = static_cast<std::uint32_t>(__builtin_ctz(group_l1_step));
        const std::uint32_t l1_rewind   = (num_outer_loops - 1) * group_l1_step;
        const std::uint32_t neg_rewind  = (ckernel::trisc::TILE_SEL_IDX_LIMIT - l1_rewind) & (ckernel::trisc::TILE_SEL_IDX_LIMIT - 1);
        // Record all instructions of one tile row except its final PACR_STRIDE into the replay buffer, then emit that
        // final PACR_STRIDE as MOP op1 so set_last_outer_loop_instr can swap in Src reset and optional ClrDatValid.
        const std::uint32_t prefix_len = BLOCK_CT_DIM * num_outer_loops + (BLOCK_CT_DIM - 1) - 1;
        load_replay_buf(0, prefix_len, false, 0, 0, [&] {
            for (std::uint32_t col = 0; col < BLOCK_CT_DIM; ++col)
            {
                const std::uint32_t g_end = (col + 1 == BLOCK_CT_DIM) ? (num_outer_loops - 1) : num_outer_loops;
                for (std::uint32_t g = 0; g < g_end; ++g)
                {
                    if (g + 1 < num_outer_loops)
                    {
                        TT_INSN(pack_face_rows(PACR_STRIDE_ROWS, l1_inc_log2));
                    }
                    else
                    {
                        // Last group of a non-final col: step L1 +1 then rewind to row 0 of next col
                        TT_INSN(pack_face_rows(PACR_STRIDE_ROWS, 0));
                        TT_INC_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, neg_rewind);
                    }
                }
            }
        });
        const std::uint32_t replay_insn = TT_OP_REPLAY(0, prefix_len, 0, 0, 0, 0);
        ckernel_template temp(block_rt_dim_mop, 1, replay_insn, pack_face_rows(PACR_STRIDE_ROWS, 0));
        temp.set_last_outer_loop_instr(pack_face_rows(0 /*reset Src row idx*/, 0, clr_dvalid ? 1u : 0u));
        if (group_l1_step > BLOCK_CT_DIM)
        {
            temp.set_end_op(TT_OP_INC_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, group_l1_step - BLOCK_CT_DIM));
        }
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    // Tile-major strided MOP for 1-face-column multi-column blocks (16x16, 32x16 with 1 < BLOCK_CT_DIM <= MAX_TILE_MAJOR_CT_DIM):
    // stepping +4 rows across all groups of a tile lands directly on the next tile in Dest (no INC_SRC), needing only
    // 1 INC_DST rewind per tile instead of 2 end_ops per row group. Only taken when the block spans the full row
    // (FULL_CT_DIM == BLOCK_CT_DIM), the geometry covered by tests; split column blocks keep the row-group-major MOP.
    // Known cost: Int8 output 1x4 blocks are slower on this MOP; the init has no output format input to gate on.
    if (tensor_shape.num_faces_c_dim == 1 && BLOCK_CT_DIM > 1 && BLOCK_CT_DIM <= MAX_TILE_MAJOR_CT_DIM && FULL_CT_DIM == BLOCK_CT_DIM &&
        num_outer_loops > 1 && group_l1_step_pow2 && (BLOCK_CT_DIM <= num_outer_loops))
    {
        const std::uint32_t l1_inc_log2  = static_cast<std::uint32_t>(__builtin_ctz(group_l1_step));
        const std::uint32_t l1_rewind    = (num_outer_loops - 1) * group_l1_step;
        const std::uint32_t neg_rewind   = (ckernel::trisc::TILE_SEL_IDX_LIMIT - l1_rewind) & (ckernel::trisc::TILE_SEL_IDX_LIMIT - 1);
        const std::uint32_t tile_rep_len = num_outer_loops + 1;
        const std::uint32_t last_rep_len = num_outer_loops;
        if (tile_rep_len + last_rep_len <= 16u)
        {
            const std::uint32_t step_op     = pack_face_rows(PACR_STRIDE_ROWS, l1_inc_log2);
            const std::uint32_t last_grp_op = pack_face_rows(PACR_STRIDE_ROWS, 0 /*l1 +1 to next col*/);
            const std::uint32_t final_op    = pack_face_rows(0 /*reset Src row idx*/, 0, clr_dvalid ? 1u : 0u);
            const std::uint32_t rewind_op   = TT_OP_INC_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, neg_rewind);
            load_replay_buf(0, tile_rep_len + last_rep_len, false, 0, 0, [&] {
                for (std::uint32_t g = 0; g + 1 < num_outer_loops; ++g) { TT_INSN(step_op); }
                TT_INSN(last_grp_op);
                TT_INSN(rewind_op);
                for (std::uint32_t g = 0; g + 1 < num_outer_loops; ++g) { TT_INSN(step_op); }
                TT_INSN(final_op);
            });
            ckernel_template temp(BLOCK_CT_DIM, 1, TT_OP_REPLAY(0, tile_rep_len, 0, 0, 0, 0));
            temp.set_last_outer_loop_instr(TT_OP_REPLAY(tile_rep_len, last_rep_len, 0, 0, 0, 0));
            temp.program_bank0_sw_cntl(instrn_buffer);
            return;
        }
        ckernel_template temp(BLOCK_CT_DIM, num_outer_loops, pack_face_rows(PACR_STRIDE_ROWS, l1_inc_log2));
        temp.set_last_inner_loop_instr(pack_face_rows(PACR_STRIDE_ROWS, 0 /*l1 +1 to next col*/));
        temp.set_last_outer_loop_instr(pack_face_rows(0 /*reset Src row idx*/, 0, clr_dvalid ? 1u : 0u));
        temp.set_end_op(TT_OP_INC_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, neg_rewind));
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    // With two face columns the second face of a tile is followed by the first face of the next tile.
    // The last PACR of every row group resets the Src row index (increment 0), so no start op is needed.
    ckernel_template temp = (tensor_shape.num_faces_c_dim == 1)
                                ? ckernel_template(total_single_col_groups, BLOCK_CT_DIM, pack_face_rows(next_tile_dest_rows))
                                : ckernel_template(num_outer_loops, BLOCK_CT_DIM, pack_face_rows(face_dest_rows), pack_face_rows(next_tile_dest_rows));
    temp.set_last_inner_loop_instr(reset_row_idx);
    temp.set_last_outer_loop_instr(pack_face_rows(0 /*dest_rows_to_next_face*/, 0, clr_dvalid ? 1u : 0u));
    if (total_single_col_groups > 1)
    {
        llk_pack_untilize_detail::strided_mop_leaves_src_zero = false;
        temp.set_end_ops(
            TT_OP_INC_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, group_l1_step - block_face_columns),
            TT_OP_INC_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, PACR_STRIDE_ROWS));
    }

    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Returns whether pack untilize uses strided pack (PACR_STRIDE): for every tile shape but 32x32.
 *
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc.
 * @note When this returns true, program the buffer descriptor passed to @ref _llk_pack_untilize_init_ with L1AccessMode::Strided.
 */
constexpr bool _llk_pack_untilize_is_strided_(const TensorShape& tensor_shape)
{
    return tensor_shape.total_num_faces() != NUM_FACES;
}

// Largest value of the 16-bit dst_z_stride field in pack_untilize_stride_cfg_u.
constexpr std::uint32_t DST_Z_STRIDE_MAX = 0xFFFFu;

/**
 * @brief Returns how many tile rows a single pack_untilize MOP invocation can pack for the given geometry.
 *
 * Returns rows_per_section (> 1) when the tile shape's Dest and L1 strides admit a single multi-row MOP within
 * MOP_LOOP_LEN_MAX: for BLOCK_CT_DIM == 1, and for BLOCK_CT_DIM > 1 only on strided shapes with FULL_CT_DIM == BLOCK_CT_DIM
 * (2-face-column 1x32/2x32/4x32 blocks, and 1-face-column tile-major replay that fits <= 16 replay slots).
 * Otherwise returns 1 (caller loops over rows inside the Dest section).
 */
template <std::uint32_t FULL_CT_DIM, std::uint32_t BLOCK_CT_DIM>
constexpr std::uint32_t _llk_pack_untilize_mop_rt_dim_(const TensorShape& tensor_shape, const std::uint32_t rows_per_section)
{
    if (rows_per_section <= 1)
    {
        return 1;
    }
    const std::uint32_t num_row_groups = (tensor_shape.face_r_dim + ckernel::pack::PACR_STRIDE_ROWS - 1) / ckernel::pack::PACR_STRIDE_ROWS;
    if constexpr (BLOCK_CT_DIM != 1)
    {
        if (!_llk_pack_untilize_is_strided_(tensor_shape))
        {
            return 1;
        }
        const std::uint32_t num_row_groups = (tensor_shape.face_r_dim + ckernel::pack::PACR_STRIDE_ROWS - 1) / ckernel::pack::PACR_STRIDE_ROWS;
        if (FULL_CT_DIM == BLOCK_CT_DIM && tensor_shape.num_faces_c_dim == 2 && tensor_shape.num_faces_r_dim == 1 && num_row_groups == 1)
        {
            return (rows_per_section <= MOP_LOOP_LEN_MAX) ? rows_per_section : 1;
        }
        // 1-face-col multi-row tile-major replay (16x16/32x16 2x2 etc., 1 row fits <= 16 replay slots)
        const std::uint32_t groups_per_tile = tensor_shape.num_faces_r_dim * num_row_groups;
        const std::uint32_t group_l1_step   = ckernel::pack::PACR_STRIDE_ROWS * FULL_CT_DIM;
        const bool step_pow2                = (group_l1_step <= 128u) && ((group_l1_step & (group_l1_step - 1)) == 0);
        if (FULL_CT_DIM == BLOCK_CT_DIM && tensor_shape.num_faces_c_dim == 1 && BLOCK_CT_DIM <= 4 && groups_per_tile > 1 && step_pow2 &&
            (BLOCK_CT_DIM * groups_per_tile + BLOCK_CT_DIM - 2 <= 16u))
        {
            return (rows_per_section <= MOP_LOOP_LEN_MAX) ? rows_per_section : 1;
        }
        return 1;
    }
    if (!_llk_pack_untilize_is_strided_(tensor_shape))
    {
        const std::uint32_t row_dst_z_stride = tensor_shape.total_num_faces() * tensor_shape.face_r_dim * FULL_CT_DIM;
        return (rows_per_section <= MOP_LOOP_LEN_MAX && row_dst_z_stride <= DST_Z_STRIDE_MAX) ? rows_per_section : 1;
    }
    if (tensor_shape.num_faces_c_dim == 1)
    {
        const std::uint32_t total_groups = rows_per_section * tensor_shape.num_faces_r_dim * num_row_groups;
        return (total_groups <= MOP_LOOP_LEN_MAX) ? rows_per_section : 1;
    }
    if (tensor_shape.num_faces_r_dim == 1 && num_row_groups == 1)
    {
        return (rows_per_section <= MOP_LOOP_LEN_MAX) ? rows_per_section : 1;
    }
    return 1;
}

/**
 * @brief Initializes the packer for pack untilize.
 *
 * Sets up the cfg registers with tile and tensor shape parameters which inform how TT_OP_PACR_UNTILIZE (32x32 tiles)
 * or TT_OP_PACR_STRIDE (every other tile shape) reads the data, then programs the MOP.
 *
 * @tparam FULL_CT_DIM: Number of tiles per block in c_dim * number of blocks = full c_dim size of the tensor.
 * @tparam BLOCK_CT_DIM: c_dim of tiles in each block (<= MOP_LOOP_LEN_MAX); the block must also fit in the Dest space being packed.
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 *        stored in the buffer descriptor table, values = 16 - 31
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc.
 * @param block_rt_dim_mop: Tile rows one MOP run packs (default 1); from @ref _llk_pack_untilize_mop_rt_dim_. Above 1 needs
 *        BLOCK_CT_DIM == 1 or a strided tile shape. On 32x32 it sets dst_z_stride = 64 * FULL_CT_DIM and the MOP loop count.
 * @note Pass the same block_rt_dim_mop to every @ref _llk_pack_untilize_ call after this init (and a matching template
 *       pair): the MOP and Dst Z stride programmed here are specific to it.
 * @note Program buf_desc_id with L1AccessMode::Strided when @ref _llk_pack_untilize_is_strided_ is true.
 * @note The dst register is produced by the datacopy trio: on the unpack thread pair with @ref _llk_unpack_unary_operand_init_ (T0) and on the math thread with
 *       @ref _llk_math_eltwise_unary_datacopy_init_ (T1, A2D).
 * @note @ref _llk_pack_untilize_ is the matching execute call on this thread.
 */
template <std::uint32_t FULL_CT_DIM, std::uint32_t BLOCK_CT_DIM>
inline void _llk_pack_untilize_init_(
    const std::uint8_t buf_desc_id,
    const TensorShape& tensor_shape,
    const std::uint32_t block_rt_dim_mop = 1,
    const bool clr_dvalid = false,
    const bool split_last_tile = false)
{
    static_assert(FULL_CT_DIM % BLOCK_CT_DIM == 0, "FULL_CT_DIM must be divisible by BLOCK_CT_DIM");
    static_assert(BLOCK_CT_DIM <= MOP_LOOP_LEN_MAX, "BLOCK_CT_DIM exceeds the MOP inner loop length");
    LLK_ASSERT(validate_tensor_shape_tile_dependent_ops_(tensor_shape), "Unsupported tile shape for pack untilize");
    LLK_ASSERT(tensor_shape.total_num_faces() > 1 || tensor_shape.face_r_dim == FACE_R_DIM, "Pack untilize of 1-face tiles needs 16-row faces");
    LLK_ASSERT(block_rt_dim_mop >= 1, "block_rt_dim_mop must be at least 1");
    LLK_ASSERT(
        block_rt_dim_mop == 1 || BLOCK_CT_DIM == 1 || _llk_pack_untilize_is_strided_(tensor_shape),
        "Multi-row pack untilize MOP needs BLOCK_CT_DIM == 1 or a strided tile shape");
    LLK_ASSERT(
        (block_rt_dim_mop == 1 || block_rt_dim_mop == _llk_pack_untilize_mop_rt_dim_<FULL_CT_DIM, BLOCK_CT_DIM>(tensor_shape, block_rt_dim_mop)),
        "Unsupported multi-row pack untilize MOP geometry");

    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    llk_pack_untilize_detail::strided_last_src_row_idx = 0;
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);

    if (!_llk_pack_untilize_is_strided_(tensor_shape))
    {
        LLK_ASSERT(BLOCK_CT_DIM <= ckernel::DEST_NUM_TILES_FP16, "32x32 untilize block must fit in the Dst Z counter headroom of one bank");
        ckernel::pack::pack_untilize_stride_cfg_u pk_cfg = {};
        bool multirow_col1                               = false;
        if constexpr (BLOCK_CT_DIM == 1)
        {
            multirow_col1 = block_rt_dim_mop > 1;
        }

        pk_cfg.f.src_z_stride = tensor_shape.total_num_faces() * tensor_shape.face_r_dim; // inc MATH DEST REG ptr by 64 16-datum rows
        // With BLOCK_CT_DIM == 1 and multi-row MOP, each Dst Z step advances directly to the next tile row in L1.
        pk_cfg.f.dst_z_stride = multirow_col1 ? (tensor_shape.total_num_faces() * tensor_shape.face_r_dim * FULL_CT_DIM) : tensor_shape.num_faces_c_dim;
        pk_cfg.f.stride_offset_0 = tensor_shape.num_faces_c_dim * FULL_CT_DIM; // stride each row by 2*C_DIM 16-datum rows

        cfg[THCON_PACKER0_REG1_PACK_UNTILIZE_SRC_Z_STRIDE_ADDR32] = pk_cfg.val[0];
        cfg[THCON_PACKER0_REG1_PACK_STRIDE_OFFSET_0_ADDR32]       = pk_cfg.val[1];
        // Keep UNTILIZE_DST_ADDR_OFFSET at 0 so calls within the 11-bit Dst Z counter range avoid per-call cfg writes.
        cfg_rmw(THCON_PACKER0_REG0_UNTILIZE_DST_ADDR_OFFSET_RMW, 0);

        const std::uint32_t mop_tiles = multirow_col1 ? block_rt_dim_mop : BLOCK_CT_DIM;
        const bool use_split          = split_last_tile && (mop_tiles > 1);
        _llk_pack_untilize_mop_config_<BLOCK_CT_DIM>(buf_desc_id, mop_tiles, clr_dvalid, use_split);
        return;
    }

    ckernel::pack::pack_untilize_stride_cfg_u stride_cfg = {};
    stride_cfg.f.stride_offset_0                         = tensor_shape.num_faces_c_dim * FULL_CT_DIM; // one tensor row, in 16-datum units
    cfg[THCON_PACKER0_REG1_PACK_STRIDE_OFFSET_0_ADDR32]  = stride_cfg.val[1];

    // Rows of a 4-row group past face_r_dim belong to the next face: mask them and skip their L1 writes.
    constexpr std::uint32_t row_group_mask = (1u << ckernel::pack::PACR_STRIDE_ROWS) - 1;
    const std::uint32_t row_mask           = (row_group_mask << tensor_shape.face_r_dim) & row_group_mask;
    // Program all four stride control fields in THCON_PACKER0_REG3 together with one masked write, leaving the other fields (RELU_MODE) untouched.
    // The shifts below are relative to VAL_SOURCE, so it must share the word with the other three fields and sit at the lowest bit.
    static_assert(
        THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_ADDR32 == THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_ADDR32 &&
            THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_ADDR32 == THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_ADDR32 &&
            THCON_PACKER0_REG3_PACK_STRIDE_COL_MASK_ADDR32 == THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_ADDR32,
        "PACK_STRIDE control fields must share one cfg word");
    static_assert(
        THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_SHAMT < THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_SHAMT &&
            THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_SHAMT < THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_SHAMT &&
            THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_SHAMT < THCON_PACKER0_REG3_PACK_STRIDE_COL_MASK_SHAMT,
        "PACK_STRIDE_VAL_SOURCE must be the lowest PACK_STRIDE control field");
    constexpr std::uint32_t PACK_STRIDE_CTRL_MASK = THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_MASK | THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_MASK |
                                                    THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_MASK | THCON_PACKER0_REG3_PACK_STRIDE_COL_MASK_MASK;
    const std::uint32_t stride_ctrl_val =
        ((row_mask != 0 ? 1u : 0u) << (THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_SHAMT - THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_SHAMT)) |
        (row_mask << (THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_SHAMT - THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_SHAMT));
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_ADDR32, THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_SHAMT, PACK_STRIDE_CTRL_MASK, stride_ctrl_val);

    _llk_pack_untilize_strided_mop_config_<FULL_CT_DIM, BLOCK_CT_DIM>(buf_desc_id, tensor_shape, block_rt_dim_mop, clr_dvalid);
}

/**
 * @brief Packs out tiles and untilizes them; always uses Packer 0 for untilize.
 *
 * @tparam FULL_CT_DIM: Full c_dim of the tensor in tiles; must match @ref _llk_pack_untilize_init_.
 * @tparam BLOCK_CT_DIM: c_dim of tiles in each block; must match @ref _llk_pack_untilize_init_ (default 1, which takes the
 *         single-row path).
 * @param dest_idx: Index into the DEST register for a tile.
 * @param l1_tile_idx: L1 offset of the first tile of the block, in tile widths: for tile row y and tile column x,
 *        y * num_faces_r_dim * face_r_dim * FULL_CT_DIM + x.
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc.
 * @param block_rt_dim_mop: Tile rows this call packs (default 1); must equal the value passed to
 *        @ref _llk_pack_untilize_init_. Above 1 needs BLOCK_CT_DIM == 1, and l1_tile_idx must then sit on a tile row start.
 * @note Call @ref _llk_pack_untilize_init_ with the same tensor_shape before this function.
 * @note The strided path keeps TILE_SEL on the index instructions: it issues PACR_STRIDE, not PACR_UNTILIZE (which is unsupported
 *       in Dest Strided Read Mode), so the ISA rule that Untilize/Tilize use the Face Idx as Z counter does not apply.
 * @note The strided path takes dest_idx relative to the current dest bank and adds no dest_register_offset term, unlike the
 *       PACR_UNTILIZE path: PACR_STRIDE reads Dest relative to THCON_PACKER0_REG0_SRC_ADDR_OFFSET, which
 *       @ref _llk_pack_dest_semaphore_section_done_ moves per SyncHalf bank, while PACR_UNTILIZE ignores it. The ISA does
 *       not document this; tests/python_tests/quasar/test_pack_untilize_semaphore_sync_quasar.py establishes it for
 *       1x32, 2x32 and 8x32 tiles.
 */
template <std::uint32_t FULL_CT_DIM = 1, std::uint32_t BLOCK_CT_DIM = 0, std::uint8_t BUF_DESC_ID = ckernel::trisc::BFD_ID_PACK0>
inline void _llk_pack_untilize_(
    const std::uint32_t dest_idx,
    const std::uint32_t l1_tile_idx,
    const TensorShape& tensor_shape,
    const std::uint32_t block_rt_dim_mop = 1,
    const bool split_last_tile = false,
    const bool clr_dvalid = false)
{
    LLK_ASSERT(block_rt_dim_mop >= 1, "block_rt_dim_mop must be at least 1");
    LLK_ASSERT(
        block_rt_dim_mop == 1 || BLOCK_CT_DIM == 1 || _llk_pack_untilize_is_strided_(tensor_shape),
        "Multi-row pack untilize MOP needs BLOCK_CT_DIM == 1 or a strided tile shape");
    if (!_llk_pack_untilize_is_strided_(tensor_shape))
    {
        // With semaphore math <-> pack sync and DstSync::Half, dest_register_offset flips at every Dest bank switch, so dest_idx
        // is offset by the number of tiles in one bank when bank 1 is current. With DstSync::Full, or with dvalid sync (which packs
        // relative to the current bank), dest_register_offset is always 0 and no offset is added.
        const std::uint32_t dest_bank1_offset_idx =
            (dest_register_offset == ckernel::trisc::DEST_REGISTER_HALF_SIZE) ? ckernel::DEST_NUM_TILES_FP16_HALF : ckernel::DEST_NUM_TILES_FP16_HALF >> 1;
        const std::uint32_t src_tile_idx = ((dest_register_offset == 0) ? 0 : dest_bank1_offset_idx) + dest_idx;
        // Init and the last PACR_UNTILIZE of every MOP run reset both Src and Dst Z counters to 0.
        if (src_tile_idx != 0)
        {
            TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_pacr::PACK0, src_tile_idx);
        }

        // PACR_UNTILIZE steps L1 by Dst_Z_Cntr * dst_z_stride.
        // Single-row MOP uses dst_z_stride = num_faces_c_dim (1 unit = 1 tile width); multi-row BLOCK_CT_DIM==1 MOP
        // uses dst_z_stride = 64 * FULL_CT_DIM (1 unit = 32 * FULL_CT_DIM tile widths = 1 full tile row).
        constexpr std::uint32_t MAX_DIRECT_L1_TILE_IDX = ckernel::trisc::FACE_SEL_IDX_LIMIT - ckernel::DEST_NUM_TILES_FP16;
        if (l1_tile_idx == 0)
        {
            ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
            if (split_last_tile)
            {
                if (clr_dvalid)
                {
                    TTI_PACR_UNTILIZE(0, 3 /*Cntr_Reset_Mask*/, 0, 0, 0, BUF_DESC_ID, 1 /*Clr Dvalid*/);
                }
                else
                {
                    TTI_PACR_UNTILIZE(0, 3 /*Cntr_Reset_Mask*/, 0, 0, 0, BUF_DESC_ID, 0 /*Clr Dvalid*/);
                }
            }
            return;
        }
        bool multirow_col1 = false;
        if constexpr (BLOCK_CT_DIM == 1)
        {
            multirow_col1 = block_rt_dim_mop > 1;
        }
        if (multirow_col1)
        {
            const std::uint32_t row_tile_stride = tensor_shape.num_faces_r_dim * tensor_shape.face_r_dim * FULL_CT_DIM;
            const std::uint32_t dst_z_idx       = l1_tile_idx / row_tile_stride;
            LLK_ASSERT(
                (l1_tile_idx % row_tile_stride == 0) && (dst_z_idx <= MAX_DIRECT_L1_TILE_IDX), "Multi-row pack untilize needs l1_tile_idx on a tile row start within the Dst Z range");
            if (__builtin_expect((l1_tile_idx % row_tile_stride == 0) && (dst_z_idx <= MAX_DIRECT_L1_TILE_IDX), 1))
            {
                TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_pacr::PACK0, dst_z_idx);
                ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
            if (split_last_tile)
            {
                if (clr_dvalid)
                {
                    TTI_PACR_UNTILIZE(0, 3 /*Cntr_Reset_Mask*/, 0, 0, 0, BUF_DESC_ID, 1 /*Clr Dvalid*/);
                }
                else
                {
                    TTI_PACR_UNTILIZE(0, 3 /*Cntr_Reset_Mask*/, 0, 0, 0, BUF_DESC_ID, 0 /*Clr Dvalid*/);
                }
            }
                return;
            }
        }
        else if (__builtin_expect(l1_tile_idx <= MAX_DIRECT_L1_TILE_IDX, 1))
        {
            TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_pacr::PACK0, l1_tile_idx);
            ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
            if (split_last_tile)
            {
                if (clr_dvalid)
                {
                    TTI_PACR_UNTILIZE(0, 3 /*Cntr_Reset_Mask*/, 0, 0, 0, BUF_DESC_ID, 1 /*Clr Dvalid*/);
                }
                else
                {
                    TTI_PACR_UNTILIZE(0, 3 /*Cntr_Reset_Mask*/, 0, 0, 0, BUF_DESC_ID, 0 /*Clr Dvalid*/);
                }
            }
            return;
        }
        // Drain in-flight packs before changing the untilize dst offset, and again before restoring it to 0.
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::NOTHING, p_stall::NOTHING, p_stall::PACK);
        _llk_pack_untilize_set_dst_offset_(tensor_shape, l1_tile_idx);
        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
            if (split_last_tile)
            {
                if (clr_dvalid)
                {
                    TTI_PACR_UNTILIZE(0, 3 /*Cntr_Reset_Mask*/, 0, 0, 0, BUF_DESC_ID, 1 /*Clr Dvalid*/);
                }
                else
                {
                    TTI_PACR_UNTILIZE(0, 3 /*Cntr_Reset_Mask*/, 0, 0, 0, BUF_DESC_ID, 0 /*Clr Dvalid*/);
                }
            }
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::NOTHING, p_stall::NOTHING, p_stall::PACK);
        cfg_rmw(THCON_PACKER0_REG0_UNTILIZE_DST_ADDR_OFFSET_RMW, 0);
        return;
    }

    const std::uint32_t l1_row_idx   = l1_tile_idx * tensor_shape.num_faces_c_dim;
    const std::uint32_t dest_row_idx = dest_idx * padded_tile_rows(tensor_shape);
    LLK_ASSERT(l1_row_idx < ckernel::trisc::TILE_SEL_IDX_LIMIT, "L1 row index exceeds the 18-bit SET_DST_TILE_FACE_ROW_IDX value field");
    LLK_ASSERT(dest_row_idx < ckernel::trisc::TILE_SEL_IDX_LIMIT, "Dest row index exceeds the 18-bit SET_SRC_TILE_FACE_ROW_IDX value field");
    LLK_ASSERT(!llk_pack_untilize_detail::strided_mop_uses_abs_src || dest_row_idx == 0, "Absolute-Src strided MOP requires dest_idx == 0");
    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, l1_row_idx);
    if (!llk_pack_untilize_detail::strided_mop_leaves_src_zero || dest_row_idx != 0 || llk_pack_untilize_detail::strided_last_src_row_idx != 0)
    {
        TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, dest_row_idx);
        llk_pack_untilize_detail::strided_last_src_row_idx = dest_row_idx;
    }
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);

}

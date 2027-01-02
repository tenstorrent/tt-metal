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
 * Packs out tile by tile while untilizing.
 *
 * Workaround for a packer hardware bug (tt-metal issue #58567): MX exponent writes advance a packer request counter by half
 * its period per tile, and nothing else resets it. After an odd number of MX tiles the next pack starts mid period and takes
 * a stale L1 address or stride, or never completes. An MX block with an odd c_dim therefore packs its last tile twice, which
 * rewrites the same bytes and keeps the count even.
 *
 * @tparam BLOCK_CT_DIM: c_dim of tiles in each block (<= MOP_LOOP_LEN_MAX).
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 *        stored in the buffer descriptor table, values = 16 - 31
 * @param pack_dst_format: L1 output data format, the one programmed in buf_desc_id.
 */
template <std::uint32_t BLOCK_CT_DIM>
inline void _llk_pack_untilize_mop_config_(const std::uint8_t buf_desc_id, const DataFormat pack_dst_format)
{
    constexpr std::uint32_t MOP_OUTER_LOOP = 1;
    constexpr std::uint32_t MOP_INNER_LOOP = BLOCK_CT_DIM;

    std::uint32_t pack_instrn = TT_OP_PACR_UNTILIZE(0, 0, 1 /*inc Dst (L1) ctr*/, 1 /*inc Src ctr*/, 0 /*Packer 0 Sel*/, buf_desc_id, 0);
    // reset_src_and_dst_reg_instrn will reset Src (DEST reg) and Dst (L1) counters when the DEST reg bank is flipped aka at the last tile of the
    // block
    std::uint32_t reset_src_and_dst_reg_instrn =
        TT_OP_PACR_UNTILIZE(0, 3 /*Cntr_Reset_Mask*/, 0 /*inc Dst (L1) ctr*/, 0 /*inc Src ctr*/, 0, buf_desc_id, 0 /*Clr Dvalid*/);
    ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, pack_instrn);
    temp.set_last_outer_loop_instr(reset_src_and_dst_reg_instrn);
    if constexpr (BLOCK_CT_DIM % 2 != 0)
    {
        if (is_mx_format(pack_dst_format))
        {
            // Workaround for #58567: hold both counters on the last tile so that the end op packs it again.
            temp.set_last_outer_loop_instr(TT_OP_PACR_UNTILIZE(0, 0, 0 /*inc Dst (L1) ctr*/, 0 /*inc Src ctr*/, 0 /*Packer 0 Sel*/, buf_desc_id, 0));
            temp.set_end_op(reset_src_and_dst_reg_instrn);
        }
    }

    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Returns the number of 16-datum face columns each tile contributes to an output row in L1.
 *
 * @tparam NARROW_ROW: True when only the first face column of each tile is packed (see @ref _llk_pack_untilize_init_).
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc.
 */
template <bool NARROW_ROW>
constexpr std::uint32_t _llk_pack_untilize_l1_face_columns_(const TensorShape& tensor_shape)
{
    return NARROW_ROW ? 1 : tensor_shape.num_faces_c_dim;
}

/**
 * @brief Returns the number of PACR_STRIDE_ROWS-row groups the strided MOP packs per face.
 *
 * The strided MOP end ops move Dest by this many groups per face row, so @ref _llk_pack_untilize_ uses the same count to
 * skip the faces a narrow row does not pack.
 *
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc.
 */
constexpr std::uint32_t _llk_pack_untilize_num_row_groups_(const TensorShape& tensor_shape)
{
    return (tensor_shape.face_r_dim + ckernel::pack::PACR_STRIDE_ROWS - 1) / ckernel::pack::PACR_STRIDE_ROWS;
}

/**
 * @brief Builds the MOP for pack of a row of tiles, using strided reads to untilize.
 *
 * @tparam FULL_CT_DIM: Number of tiles per block in c_dim * number of blocks = full c_dim size of the tensor.
 * @tparam BLOCK_CT_DIM: c_dim of tiles in each block (<= MOP_LOOP_LEN_MAX).
 * @tparam NARROW_ROW: True to pack only the first face column of each tile. The MOP then covers one face row, and
 *         @ref _llk_pack_untilize_ runs it once per face row, because the next face row is not the next Dest row.
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 *        stored in the buffer descriptor table, values = 16 - 31
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc.
 */
template <std::uint32_t FULL_CT_DIM, std::uint32_t BLOCK_CT_DIM, bool NARROW_ROW = false>
inline void _llk_pack_untilize_strided_mop_config_(const std::uint8_t buf_desc_id, const TensorShape& tensor_shape)
{
    using ckernel::pack::PACR_STRIDE_ROWS;
    const std::uint32_t face_dest_rows      = padded_face_rows(tensor_shape);
    const std::uint32_t tile_dest_rows      = padded_tile_rows(tensor_shape);
    const std::uint32_t num_row_groups      = _llk_pack_untilize_num_row_groups_(tensor_shape);
    const std::uint32_t l1_face_columns     = _llk_pack_untilize_l1_face_columns_<NARROW_ROW>(tensor_shape);
    const std::uint32_t l1_row_stride       = l1_face_columns * FULL_CT_DIM;
    const std::uint32_t block_face_columns  = BLOCK_CT_DIM * l1_face_columns;
    const std::uint32_t next_tile_dest_rows = tile_dest_rows - (l1_face_columns - 1) * face_dest_rows;
    LLK_ASSERT(
        NARROW_ROW || tensor_shape.num_faces_r_dim == 1 || (tensor_shape.num_faces_c_dim == 1 && num_row_groups * PACR_STRIDE_ROWS == face_dest_rows),
        "Strided pack untilize steps into the second face row only when it follows the first in Dest");
    LLK_ASSERT(
        next_tile_dest_rows / PACR_STRIDE_ROWS < ckernel::pack::PACR_STRIDE_ROW_INC_LIMIT,
        "Dest rows to the next tile exceed the 6-bit PACR_STRIDE row increment");
    const std::uint32_t num_outer_loops = (NARROW_ROW ? 1 : tensor_shape.num_faces_r_dim) * num_row_groups;

    // Packs one 4-row group of a face, then steps L1 by l1_step_face_columns face columns (a power of two <= 128) and Dest
    // by dest_rows_to_next_face (0 resets the Src row counter instead of stepping it).
    const auto pack_face_rows = [buf_desc_id](const std::uint32_t dest_rows_to_next_face, const std::uint32_t l1_step_face_columns = 1)
    {
        return TT_OP_PACR_STRIDE(
            dest_rows_to_next_face / PACR_STRIDE_ROWS /*Src_Row_Idx_or_Inc_Mul4*/,
            1 /*Src_Row_Idx_Inc*/,
            __builtin_ctz(l1_step_face_columns) /*L1_Tile_Idx_or_Tile_Idx_Inc: log2 of the step, 0->+1, 1->+2, ..., 7->+128*/,
            1 /*Tile_Idx_Inc*/,
            0 /*L1_16datums_Row_Index*/,
            buf_desc_id,
            0 /*PackerSel*/,
            0 /*ClrDatValid*/);
    };

    // With one tile per block and one face column (16x16, 32x16, not narrow rows, which rerun the MOP per face row and need Src and L1 left at the next face row), PACR_STRIDE can step both Dest (+4 rows) and L1
    // (+4 * FULL_CT_DIM) directly whenever the L1 row-group stride is a power of two the instruction can encode, eliminating all start and end ops.
    // The L1 step field of PACR_STRIDE is 3 bits and holds log2 of the step, so the largest step is 2^7 = 128 face columns.
    constexpr std::uint32_t MAX_PACR_STRIDE_L1_INC = 1u << 7;
    const std::uint32_t group_l1_step              = PACR_STRIDE_ROWS * l1_row_stride;
    const bool fold_group_step =
        !NARROW_ROW && (BLOCK_CT_DIM == 1) && (tensor_shape.num_faces_c_dim == 1) && (num_outer_loops > 1) &&
        (group_l1_step <= MAX_PACR_STRIDE_L1_INC) && ((group_l1_step & (group_l1_step - 1)) == 0);

    // PACR_STRIDE with no Dest step (dest_rows_to_next_face = 0) resets the Src row counter.
    const std::uint32_t reset_row_idx = pack_face_rows(0 /*dest_rows_to_next_face*/);
    // The last PACR of every row group resets the Src row index (increment 0), so no start op is needed. When folding, the
    // single PACR of each row group instead steps Dest and L1 to the next row group, and only the last row group resets.
    const std::uint32_t group_end = fold_group_step ? pack_face_rows(PACR_STRIDE_ROWS, group_l1_step) : reset_row_idx;

    // With two face columns the second face of a tile is followed by the first face of the next tile.
    ckernel_template temp = (l1_face_columns == 1)
                                ? ckernel_template(num_outer_loops, BLOCK_CT_DIM, pack_face_rows(next_tile_dest_rows))
                                : ckernel_template(num_outer_loops, BLOCK_CT_DIM, pack_face_rows(face_dest_rows), pack_face_rows(next_tile_dest_rows));
    temp.set_last_inner_loop_instr(group_end);
    temp.set_last_outer_loop_instr(reset_row_idx);
    if (!fold_group_step && num_outer_loops > 1)
    {
        temp.set_end_ops(
            TT_OP_INC_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, group_l1_step - block_face_columns),
            TT_OP_INC_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, PACR_STRIDE_ROWS));
    }

    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Returns whether pack untilize uses strided pack (PACR_STRIDE): for every tile shape but 32x32, and for narrow rows.
 *
 * @tparam NARROW_ROW: Same as in @ref _llk_pack_untilize_init_.
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc.
 * @note When this returns true, program the buffer descriptor passed to @ref _llk_pack_untilize_init_ with L1AccessMode::Strided.
 */
template <bool NARROW_ROW = false>
constexpr bool _llk_pack_untilize_is_strided_(const TensorShape& tensor_shape)
{
    // PACR_UNTILIZE always writes all four faces of a tile, so a narrow row of a 32x32 tile goes through PACR_STRIDE.
    return NARROW_ROW || tensor_shape.total_num_faces() != NUM_FACES;
}

/**
 * @brief Initializes the packer for pack untilize.
 *
 * Sets up the cfg registers with tile and tensor shape parameters which inform how TT_OP_PACR_UNTILIZE (full 32x32
 * tiles) or TT_OP_PACR_STRIDE (every other tile shape, and a narrow row of any tile) reads the data, then programs the MOP.
 *
 * @tparam FULL_CT_DIM: Number of tiles per block in c_dim * number of blocks = full c_dim size of the tensor.
 * @tparam BLOCK_CT_DIM: c_dim of tiles in each block. The block is packed from one Dest section, so its padded rows
 *         (BLOCK_CT_DIM * padded_tile_rows) must fit in it. Only the largest section (the full 16-bit Dest) is checked here,
 *         because the sync mode and Dest width are not template parameters; callers enforce their mode's limit and split
 *         wider rows into FULL_CT_DIM / BLOCK_CT_DIM blocks.
 * @tparam NARROW_ROW: True to pack only the first face column of each tile, so each tile contributes ROW_NUM_DATUMS datums
 *         to an output row and L1 rows are FULL_CT_DIM * ROW_NUM_DATUMS datums long.
 * @tparam ROW_NUM_DATUMS: Datums per tile in an output row: TILE_C_DIM, or FACE_C_DIM when NARROW_ROW is set. The packer
 *         addresses L1 in 16-datum rows and has no per-row datum count, so it cannot place rows narrower than one face.
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 *        stored in the buffer descriptor table, values = 16 - 31
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc.
 * @param pack_dst_format: L1 output data format, the one programmed in buf_desc_id. MX formats need 32x32 tiles and full rows.
 * @note Program buf_desc_id with L1AccessMode::Strided when @ref _llk_pack_untilize_is_strided_<NARROW_ROW> is true.
 * @note The dst register is produced by the datacopy trio: on the unpack thread pair with @ref _llk_unpack_unary_operand_init_ (T0) and on the math thread with
 *       @ref _llk_math_eltwise_unary_datacopy_init_ (T1, A2D).
 * @note @ref _llk_pack_untilize_ is the matching execute call on this thread.
 */
template <std::uint32_t FULL_CT_DIM, std::uint32_t BLOCK_CT_DIM, bool NARROW_ROW = false, std::uint32_t ROW_NUM_DATUMS = TILE_C_DIM>
inline void _llk_pack_untilize_init_(const std::uint8_t buf_desc_id, const TensorShape& tensor_shape, const DataFormat pack_dst_format)
{
    static_assert(FULL_CT_DIM % BLOCK_CT_DIM == 0, "FULL_CT_DIM must be divisible by BLOCK_CT_DIM");
    static_assert(NARROW_ROW || ROW_NUM_DATUMS == TILE_C_DIM, "ROW_NUM_DATUMS other than TILE_C_DIM needs NARROW_ROW");
    static_assert(!NARROW_ROW || ROW_NUM_DATUMS == FACE_C_DIM, "Narrow-row pack untilize supports only rows of FACE_C_DIM datums per tile");
    static_assert(BLOCK_CT_DIM <= MOP_LOOP_LEN_MAX, "BLOCK_CT_DIM exceeds the MOP inner loop length");
    LLK_ASSERT(
        BLOCK_CT_DIM * padded_tile_rows(tensor_shape) <= ckernel::trisc::DEST_REGISTER_FULL_SIZE,
        "BLOCK_CT_DIM exceeds the Dest capacity; split the row into FULL_CT_DIM / BLOCK_CT_DIM blocks");
    LLK_ASSERT(validate_tensor_shape_tile_dependent_ops_(tensor_shape), "Unsupported tile shape for pack untilize");
    LLK_ASSERT(tensor_shape.total_num_faces() > 1 || tensor_shape.face_r_dim == FACE_R_DIM, "Pack untilize of 1-face tiles needs 16-row faces");
    LLK_ASSERT(!_llk_pack_untilize_is_strided_<NARROW_ROW>(tensor_shape) || !is_mx_format(pack_dst_format), "PACR_STRIDE cannot pack MX output formats");

    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);

    if (!_llk_pack_untilize_is_strided_<NARROW_ROW>(tensor_shape))
    {
        LLK_ASSERT(BLOCK_CT_DIM <= ckernel::DEST_NUM_TILES_FP16, "32x32 untilize block must fit in the Dst Z counter headroom of one bank");
        ckernel::pack::pack_untilize_stride_cfg_u pk_cfg = {};

        pk_cfg.f.src_z_stride    = tensor_shape.total_num_faces() * tensor_shape.face_r_dim; // inc MATH DEST REG ptr by 64 16-datum rows
        pk_cfg.f.dst_z_stride    = tensor_shape.num_faces_c_dim;                             // inc L1 SRC ptr by 2 16-datum rows
        pk_cfg.f.stride_offset_0 = tensor_shape.num_faces_c_dim * FULL_CT_DIM;               // stride each row by 2*C_DIM 16-datum rows

        cfg[THCON_PACKER0_REG1_PACK_UNTILIZE_SRC_Z_STRIDE_ADDR32] = pk_cfg.val[0];
        cfg[THCON_PACKER0_REG1_PACK_STRIDE_OFFSET_0_ADDR32]       = pk_cfg.val[1];
        // Keep UNTILIZE_DST_ADDR_OFFSET at 0 so calls within the 11-bit Dst Z counter range avoid per-call cfg writes.
        cfg[THCON_PACKER0_REG0_UNTILIZE_DST_ADDR_OFFSET_ADDR32] = 0;

        _llk_pack_untilize_mop_config_<BLOCK_CT_DIM>(buf_desc_id, pack_dst_format);
        return;
    }

    ckernel::pack::pack_untilize_stride_cfg_u stride_cfg = {};
    stride_cfg.f.stride_offset_0 = _llk_pack_untilize_l1_face_columns_<NARROW_ROW>(tensor_shape) * FULL_CT_DIM; // one tensor row, in 16-datum units
    cfg[THCON_PACKER0_REG1_PACK_STRIDE_OFFSET_0_ADDR32]  = stride_cfg.val[1];

    // Rows of a 4-row group past face_r_dim belong to the next face: mask them and skip their L1 writes.
    constexpr std::uint32_t row_group_mask = (1u << ckernel::pack::PACR_STRIDE_ROWS) - 1;
    const std::uint32_t row_mask           = (row_group_mask << tensor_shape.face_r_dim) & row_group_mask;
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_RMW, 0); // row k goes to start + k * STRIDE_OFFSET_0
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_COL_MASK_RMW, 0);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_RMW, row_mask);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_RMW, row_mask != 0);

    _llk_pack_untilize_strided_mop_config_<FULL_CT_DIM, BLOCK_CT_DIM, NARROW_ROW>(buf_desc_id, tensor_shape);
}

/**
 * @brief Cold path of the 32x32 @ref _llk_pack_untilize_: runs the MOP with a nonzero UNTILIZE_DST_ADDR_OFFSET and restores it to 0.
 * @note Kept noinline so the hot contiguous path and the strided path stay small enough for the compiler to unroll their callers' loops.
 */
NOINLINE inline void _llk_pack_untilize_run_large_offset_(const TensorShape& tensor_shape, const std::uint32_t l1_tile_idx)
{
    _llk_pack_untilize_set_dst_offset_(tensor_shape, l1_tile_idx);
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    cfg_rmw(THCON_PACKER0_REG0_UNTILIZE_DST_ADDR_OFFSET_RMW, 0);
}

/**
 * @brief Packs out tiles and untilizes them; always uses Packer 0 for untilize.
 *
 * @tparam NARROW_ROW: Same as in @ref _llk_pack_untilize_init_.
 * @param dest_idx: Index into the DEST register for a tile.
 * @param l1_tile_idx: L1 offset of the first tile of the block, in tile widths: for tile row y and tile column x,
 *        y * num_faces_r_dim * face_r_dim * FULL_CT_DIM + x. With NARROW_ROW a tile width is one face column.
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc.
 * @note Call @ref _llk_pack_untilize_init_ with the same tensor_shape before this function.
 * @note The strided path keeps TILE_SEL on the index instructions: it issues PACR_STRIDE, not PACR_UNTILIZE (which is unsupported
 *       in Dest Strided Read Mode), so the ISA rule that Untilize/Tilize use the Face Idx as Z counter does not apply.
 * @note The strided path takes dest_idx relative to the current dest bank and adds no dest_register_offset term, unlike the
 *       PACR_UNTILIZE path: PACR_STRIDE reads Dest relative to THCON_PACKER0_REG0_SRC_ADDR_OFFSET, which
 *       @ref _llk_pack_dest_semaphore_section_done_ moves per SyncHalf bank, while PACR_UNTILIZE ignores it. The ISA does
 *       not document this; tests/python_tests/quasar/test_pack_untilize_semaphore_sync_quasar.py establishes it for
 *       1x32, 2x32 and 8x32 tiles.
 */
template <bool NARROW_ROW = false>
inline void _llk_pack_untilize_(const std::uint32_t dest_idx, const std::uint32_t l1_tile_idx, const TensorShape& tensor_shape)
{
    if (!_llk_pack_untilize_is_strided_<NARROW_ROW>(tensor_shape))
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

        // PACR_UNTILIZE steps L1 by Dst_Z_Cntr * dst_z_stride (= num_faces_c_dim). For any l1_tile_idx within the
        // 11-bit FACE_SEL counter range (leaving headroom for max BLOCK_CT_DIM <= 16 tiles in one bank), pass it
        // through SET_DST_TILE_FACE_ROW_IDX and avoid per-call UNTILIZE_DST_ADDR_OFFSET cfg writes.
        constexpr std::uint32_t MAX_DIRECT_L1_TILE_IDX = ckernel::trisc::FACE_SEL_IDX_LIMIT - ckernel::DEST_NUM_TILES_FP16;
        if (__builtin_expect(l1_tile_idx <= MAX_DIRECT_L1_TILE_IDX, 1))
        {
            if (l1_tile_idx != 0)
            {
                TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_pacr::PACK0, l1_tile_idx);
            }
            ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        }
        else
        {
            _llk_pack_untilize_run_large_offset_(tensor_shape, l1_tile_idx);
        }
        return;
    }

    const std::uint32_t l1_row_idx   = l1_tile_idx * _llk_pack_untilize_l1_face_columns_<NARROW_ROW>(tensor_shape);
    const std::uint32_t dest_row_idx = dest_idx * padded_tile_rows(tensor_shape);
    LLK_ASSERT(l1_row_idx < ckernel::trisc::TILE_SEL_IDX_LIMIT, "L1 row index exceeds the 18-bit SET_DST_TILE_FACE_ROW_IDX value field");
    LLK_ASSERT(dest_row_idx < ckernel::trisc::TILE_SEL_IDX_LIMIT, "Dest row index exceeds the 18-bit SET_SRC_TILE_FACE_ROW_IDX value field");
    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, l1_row_idx);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, dest_row_idx);
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);

    if constexpr (NARROW_ROW)
    {
        // The MOP packed one face row and left L1 at the start of the next. Dest still has to skip the face row's
        // other faces, which the narrow row does not pack (face 1 of a 32x32 tile sits between faces 0 and 2).
        const std::uint32_t skipped_dest_rows =
            tensor_shape.num_faces_c_dim * padded_face_rows(tensor_shape) - _llk_pack_untilize_num_row_groups_(tensor_shape) * ckernel::pack::PACR_STRIDE_ROWS;
        for (std::uint32_t face_r = 1; face_r < tensor_shape.num_faces_r_dim; face_r++)
        {
            TT_INC_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, skipped_dest_rows);
            ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        }
    }
}

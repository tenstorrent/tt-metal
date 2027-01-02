// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "tensor_shape.h"
#include "ckernel_template.h"
#include "cpack_common.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_io.h"
#include "llk_outputs.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "llk_pack_common_api.h"
#include "llk_pack_untilize.h"
#include "api/dataflow/dataflow_buffer.h"

/*************************************************************************
 * LLK PACK UNTILIZE
 *************************************************************************/

/**
 * @brief Returns the number of tile rows one multi-row pack_untilize MOP run packs for the output DFB's tile shape.
 */
template <std::uint32_t block_ct_dim, std::uint32_t full_ct_dim = block_ct_dim, bool narrow_row = false>
inline std::uint32_t llk_pack_untilize_mop_rt_dim(
    const std::uint32_t pack_output, const std::uint32_t rows_per_section) {
    if constexpr (narrow_row) {
        return 1;
    }
    const ckernel::TensorShape tensor_shape = get_output_tensor_shape(get_output_id(pack_output));
    return _llk_pack_untilize_mop_rt_dim_<full_ct_dim, block_ct_dim>(tensor_shape, rows_per_section);
}

/**
 * @brief Initializes the packer MOP and hardware stride registers for pack untilize based on the tensor shape and
 * tensor dimensions. Must be called before llk_pack_untilize.
 *
 * @tparam block_ct_dim  Width of a single block in tiles.
 * @tparam full_ct_dim   Total width of the tensor row in tiles (default = block_ct_dim).
 * @tparam narrow_row    True to pack only the first face column of each tile (row_num_datums datums per tile).
 * @tparam row_num_datums Datums per tile in an output row: TILE_C_DIM, or FACE_C_DIM with narrow_row.
 * @param pack_output    Output DataFlow Buffer identifier.
 * @note Use a non-MX output format for tiles other than 32x32 and for narrow rows.
 */
template <
    std::uint32_t block_ct_dim,
    std::uint32_t full_ct_dim = block_ct_dim,
    bool narrow_row = false,
    std::uint32_t row_num_datums = TILE_C_DIM>
inline void llk_pack_untilize_init(std::uint32_t pack_output, const std::uint32_t block_rt_dim_mop = 1) {
    const std::uint32_t output_id = get_output_id(pack_output);

    const ckernel::TensorShape tensor_shape = get_output_tensor_shape(output_id);

    // Strided pack untilize (every tile shape but 32x32, and narrow rows) needs a buffer descriptor that indexes L1
    // rows.
    if (_llk_pack_untilize_is_strided_<narrow_row>(tensor_shape)) {
        llk_pack_program_bfd<ckernel::trisc::L1AccessMode::Strided>(output_id);
    } else {
        llk_pack_program_bfd(output_id);
    }
    _llk_pack_untilize_init_<full_ct_dim, block_ct_dim, narrow_row, row_num_datums>(
        ckernel::trisc::BFD_ID_PACK0,
        tensor_shape,
        static_cast<DataFormat>(pack_dst_format[output_id]),
        block_rt_dim_mop);
}

/**
 * @brief Reads block_rt_dim tile-rows out of the dst register and writes them to L1 in
 *        untilized (row-major) layout. For the SyncHalf path (pack_untilize_block), call with block_rt_dim=1 and zero
 *        offsets, the loop executes once and dest_idx is 0 since each tile-row occupies the current dst bank from
 * position 0.
 *
 *        For the pre-filled dst path (pack_untilize_dest), call with block_rt_dim > 1 and the appropriate offsets
 *        dest_idx advances per row to reach tiles that were placed at non-zero positions by a prior math op.
 *
 * @tparam block_ct_dim       Width of a single block in tiles.
 * @tparam full_ct_dim        Total width of the tensor row in tiles, used to compute the
 *                            L1 row stride (default = block_ct_dim).
 * @tparam narrow_row         Same as in llk_pack_untilize_init.
 * @param block_rt_dim        Number of tile-rows to pack.
 * @param pack_output         Output DataFlow Buffer identifier.
 * @param block_c_index       Column-block index within the full row, used to offset the L1
 *                            write address when full_ct_dim > block_ct_dim (default 0).
 */
template <std::uint32_t block_ct_dim, std::uint32_t full_ct_dim = block_ct_dim, bool narrow_row = false>
inline void llk_pack_untilize(
    std::uint32_t block_rt_dim,
    std::uint32_t pack_output,
    const std::uint32_t block_c_index = 0,
    const std::uint32_t tile_dst_rt_offset = 0,
    const std::uint32_t block_rt_dim_mop = 1) {
    static_assert(full_ct_dim % block_ct_dim == 0, "full_ct_dim must be divisible by block_ct_dim");
    LLK_TDMA_GUARD_NOTE_TDMA(pack_output);  // TEN-4746: real pack (PACR) disarms this dfb
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_PACK0,
        pack_output,
        "pack_untilize pack_output DFB differs from the one llk_pack_untilize_init programmed");
    const std::uint32_t output_id = get_output_id(pack_output);

    const ckernel::TensorShape tensor_shape = get_output_tensor_shape(output_id);
    // Each tile is packed in two 16x32 halves — top faces (0+1) then bottom faces (2+3)
    // merging adjacent face-columns into a single output row. Hence we use num_faces_r_dim instead of num_faces for L1
    // strides. With narrow_row only the first face column (faces 0 and 2 of a 32x32 tile) is packed, so a tile adds
    // one face column to an output row and l1_index_per_entry divides by _llk_pack_untilize_l1_face_columns_.

    const std::uint32_t y_stride = full_ct_dim * tensor_shape.num_faces_r_dim * tensor_shape.face_r_dim;
    const LocalDFBInterface& local_dfb_interface = get_local_dfb_interface(output_id);
    LLK_DFB_ASSERT_MY_PRODUCER(local_dfb_interface, "pack_untilize");

    // Compute how many l1_index units fit in one DFB entry
    const std::uint32_t entry_size_16B = local_dfb_interface.entry_size;  // DFB entry size in 16B
    const std::uint32_t face_row_16B =                                    // Buffer Descriptor granularity in 16B
        SCALE_DATUM_SIZE(pack_dst_format[output_id], ckernel::trisc::FACE_C_DIM) >> 4;
    const std::uint32_t l1_index_per_entry =  // l1_index steps per entry
        entry_size_16B / (face_row_16B * _llk_pack_untilize_l1_face_columns_<narrow_row>(tensor_shape));
    dfb_require_page_order(local_dfb_interface);
    const std::uint32_t base_l1 =
        local_dfb_interface.tc_slots[local_dfb_interface.tc_idx].wr_entry_idx * l1_index_per_entry;

    LLK_ASSERT(
        block_rt_dim_mop >= 1 && (block_rt_dim % block_rt_dim_mop) == 0,
        "block_rt_dim must be a multiple of block_rt_dim_mop");
    for (std::uint32_t block_rt = 0; block_rt < block_rt_dim; block_rt += block_rt_dim_mop) {
        const std::uint32_t dest_idx = block_rt * block_ct_dim + tile_dst_rt_offset;
        const std::uint32_t l1_tile_idx = base_l1 + block_rt * y_stride + block_c_index * block_ct_dim;
        _llk_pack_untilize_<full_ct_dim, block_ct_dim, narrow_row>(
            dest_idx, l1_tile_idx, tensor_shape, block_rt_dim_mop);
    }
}

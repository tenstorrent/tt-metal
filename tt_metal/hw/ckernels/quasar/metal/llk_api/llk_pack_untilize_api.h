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
 * @brief Initializes the packer MOP and hardware stride registers for pack untilize based on the tensor shape and
 * tensor dimensions. Must be called before llk_pack_untilize.
 *
 * @tparam block_ct_dim  Width of a single block in tiles.
 * @tparam full_ct_dim   Total width of the tensor row in tiles (default = block_ct_dim).
 * @param pack_output    Output DataFlow Buffer identifier.
 * @note Use a non-MX output format for tiles other than 32x32.
 */
template <std::uint32_t block_ct_dim, std::uint32_t full_ct_dim = block_ct_dim>
inline void llk_pack_untilize_init(
    std::uint32_t pack_output, const std::uint32_t block_rt_dim_mop = 1, const bool clr_dvalid = false) {
    const std::uint32_t output_id = get_output_id(pack_output);

    const ckernel::TensorShape tensor_shape = get_output_tensor_shape(output_id);

    // PACR_STRIDE cannot pack MX output formats.
    LLK_ASSERT(
        !_llk_pack_untilize_is_strided_(tensor_shape) ||
            !is_mx_format(static_cast<DataFormat>(pack_dst_format[output_id])),
        "Strided pack untilize does not support MX output formats");

    // Strided pack untilize (every tile shape but 32x32) needs a buffer descriptor that indexes L1 rows.
    if (_llk_pack_untilize_is_strided_(tensor_shape)) {
        llk_pack_program_bfd<ckernel::trisc::L1AccessMode::Strided>(output_id);
    } else {
        llk_pack_program_bfd(output_id);
    }
    _llk_pack_untilize_init_<full_ct_dim, block_ct_dim>(ckernel::trisc::BFD_ID_PACK0, tensor_shape, block_rt_dim_mop, clr_dvalid);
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
 * @param block_rt_dim        Number of tile-rows to pack.
 * @param pack_output         Output DataFlow Buffer identifier.
 * @param block_c_index       Column-block index within the full row, used to offset the L1
 *                            write address when full_ct_dim > block_ct_dim (default 0).
 */
template <std::uint32_t block_ct_dim, std::uint32_t full_ct_dim = block_ct_dim>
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
    // strides

    const std::uint32_t y_stride = full_ct_dim * tensor_shape.num_faces_r_dim * tensor_shape.face_r_dim;
    const LocalDFBInterface& local_dfb_interface = get_local_dfb_interface(output_id);
    LLK_DFB_ASSERT_MY_PRODUCER(local_dfb_interface, "pack_untilize");

    // Compute how many l1_index units fit in one DFB entry
    const std::uint32_t entry_size_16B = local_dfb_interface.entry_size;  // DFB entry size in 16B
    const std::uint32_t face_row_16B =                                    // Buffer Descriptor granularity in 16B
        SCALE_DATUM_SIZE(pack_dst_format[output_id], ckernel::trisc::FACE_C_DIM) >> 4;
    const std::uint32_t l1_index_per_entry =  // l1_index steps per entry
        entry_size_16B / (face_row_16B * tensor_shape.num_faces_c_dim);
    dfb_require_page_order(local_dfb_interface);
    const std::uint32_t base_l1 =
        local_dfb_interface.tc_slots[local_dfb_interface.tc_idx].wr_entry_idx * l1_index_per_entry;

    LLK_ASSERT(block_rt_dim % block_rt_dim_mop == 0, "block_rt_dim must be divisible by block_rt_dim_mop");
    for (std::uint32_t block_rt = 0; block_rt < block_rt_dim; block_rt += block_rt_dim_mop) {
        const std::uint32_t dest_idx = block_rt * block_ct_dim + tile_dst_rt_offset;
        const std::uint32_t l1_tile_idx = base_l1 + block_rt * y_stride + block_c_index * block_ct_dim;
        _llk_pack_untilize_<full_ct_dim, block_ct_dim>(dest_idx, l1_tile_idx, tensor_shape, block_rt_dim_mop);
    }
}

/**
 * @brief Releases the current Dest section after pack untilize.
 *
 * Skips the THCON SRC_ADDR_OFFSET bank write on 32x32 tiles because PACR_UNTILIZE takes its bank offset
 * through SET_SRC_TILE_FACE_ROW_IDX; call @ref llk_pack_untilize_sync_dest_registers once after the block
 * loop so subsequent non-untilize packers observe the updated bank parity.
 */
template <bool EN_32BIT_DEST>
inline void llk_pack_untilize_dest_section_done(const std::uint32_t pack_output) {
    const ckernel::TensorShape tensor_shape = get_output_tensor_shape(get_output_id(pack_output));
    if (_llk_pack_untilize_is_strided_(tensor_shape)) {
        llk_pack_dest_section_done<EN_32BIT_DEST, true>();
    } else {
        llk_pack_dest_section_done<EN_32BIT_DEST, false>();
    }
}

/**
 * @brief Restores THCON SRC_ADDR_OFFSET to the current software Dest bank parity after a 32x32 untilize loop.
 */
inline void llk_pack_untilize_sync_dest_registers(const std::uint32_t pack_output) {
    const ckernel::TensorShape tensor_shape = get_output_tensor_shape(get_output_id(pack_output));
    if (!_llk_pack_untilize_is_strided_(tensor_shape)) {
        _set_packer_dest_registers_<p_pacr::PACK0, DST_SYNC_MODE>();
    }
}

namespace llk_pack_untilize_dvalid_detail {
inline bool pack_dvalid_active = false;
}

inline void llk_pack_untilize_pack_dvalid_enter() {
    if (!llk_pack_untilize_dvalid_detail::pack_dvalid_active) {
        TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, 0, 0, ckernel::p_stall::PACK);
        ckernel::tensix_sync();
        _llk_pack_dest_init_<ckernel::p_pacr::PACK0, DST_SYNC_MODE>();
        // Pack's 2-client dvalid wait/clear mask is identical for both {FPU, PACK} and {UNPACK, PACK}.
        ckernel::set_up_dest_dvalid_per_thread<ckernel::dest_dvalid_client::PACK>(
            {ckernel::dest_dvalid_client::FPU, ckernel::dest_dvalid_client::PACK});
        llk_pack_untilize_dvalid_detail::pack_dvalid_active = true;
    }
}

template <bool EN_32BIT_DEST>
inline void llk_pack_untilize_pack_dvalid_exit() {
    if (llk_pack_untilize_dvalid_detail::pack_dvalid_active) {
        TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, 0, 0, ckernel::p_stall::PACK);
        TTI_ZEROACC(ckernel::p_zeroacc::CLR_ALL, EN_32BIT_DEST, 0, ckernel::ADDR_MOD_0, 0);
        TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, 0, 0, ckernel::p_stall::PACK);
        ckernel::tensix_sync();
        reinterpret_cast<volatile std::uint32_t*>(TENSIX_CFG_BASE)[PACK_DEST_DVALID_CTRL_wait_mask_ADDR32] = 0;
        _llk_pack_dest_init_<ckernel::p_pacr::PACK0, DST_SYNC_MODE>();
        ckernel::trisc::t6_semaphore_post<>(ckernel::trisc::semaphore::MATH_PACK);
        ckernel::trisc::t6_semaphore_post<>(ckernel::trisc::semaphore::PACK_UNPACK);
        llk_pack_untilize_dvalid_detail::pack_dvalid_active = false;
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "experimental/llk_unpack_AB_custom_mm.h"
#include "llk_unpack_common_api.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK UNPACK AB CUSTOM_MM
 *
 * Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
 * in0 tile shape: [{1, 2, 4, 8}, 32]
 * in1 tile shape: [32, 32] or [32, 16] ([16, 32] with transpose), giving [{1, 2, 4, 8}, 32] or [{1, 2, 4, 8}, 16]
 *                 output tiles
 * rt_dim: 1
 * ct_dim: any integer from 1 to 34 (DEST capacity also bounds it, see llk_math_custom_mm_api.h)
 * kt_dim: any integer of 1 or more; above 255, the in0 CB page must be exactly the in0 tile's two faces
 * fidelity: LoFi only
 * throttle: not supported
 *
 * full_in0 (unpack half only): [32, 32] in0 tiles and any rt_dim; the math half is then llk_math_matmul with rt_dim 1
 * and k_steps = kt_dim, once an in0 tile-row, so any fidelity and throttle level.
 *
 * Uses llk_unpack_AB_custom_mm.h as the low-level implementation.
 *************************************************************************/

/**
 * @brief Configure the unpack thread for a custom_mm block matmul.
 *
 * @tparam transpose: Transpose the SrcA read, values = <true/false>
 * @tparam clear_src: Zero both SrcB banks once here, values = <true/false>. Must match the clear_src of
 *                    @ref llk_math_custom_mm_init. Must be false with full_in0.
 * @tparam full_in0: The activations are [32, 32] tiles, values = <true/false>
 * @param operand0: CB of the activations, whose face_r_dim this reads. Its data goes to SrcB.
 * @param operand1: CB of the weights (SrcA). Its unpack format selects the instruction tuning and its face count (4,
 *                  or 2 for [32, 16] tiles) the unpack size.
 * @param ct_dim: Output width in tiles, 1 to 34.
 * @note Call this before @ref llk_unpack_AB_custom_mm, and again after any other op has run, in particular one
 *       that writes SrcB.
 * @note On the math thread, pair with @ref llk_math_custom_mm_init (full_in0: @ref llk_math_matmul_init, rt_dim 1).
 */
template <bool transpose, bool clear_src, bool full_in0 = false>
inline void llk_unpack_AB_custom_mm_init(
    const std::uint32_t operand0, const std::uint32_t operand1, const std::uint32_t ct_dim = 1) {
    SAN_HOOK(unsupported());
    // Swap operands, for matmul operand0 goes to SrcB and operand1 goes to SrcA
    const std::uint32_t operandA_id = get_operand_id(operand1);
    const std::uint32_t operandB_id = get_operand_id(operand0);
    const std::uint32_t operandB_face_r_dim = get_operand_face_r_dim(operandB_id);
    const std::uint32_t operandA_unpack_dst_format = unpack_dst_format[operandA_id];
    const std::uint32_t operandA_num_faces = get_operand_num_faces(operandA_id);
    LLK_ASSERT(
        (custom_mm_legal_in1_shape<transpose>(get_operand_tensor_shape(operandA_id))),
        "custom_mm: in1 must be a [32, 32] tile, or [32, 16] ([16, 32] with transpose)");

    LLK_ASSERT(
        !full_in0 || get_operand_num_faces(operandB_id) == TILE_NUM_FACES,
        "custom_mm: full_in0 needs [32, 32] in0 tiles");

    _llk_unpack_AB_custom_mm_init_<transpose, clear_src, full_in0>(
        operandB_face_r_dim, operandA_unpack_dst_format, ct_dim, operandA_num_faces);
}

/**
 * @brief Unpack a kt_dim x ct_dim block: weight tiles from operand1 into SrcA, activation tiles from operand0 into
 *        SrcB.
 *
 * @tparam read_transposed: Walk the weight tiles column by column instead of row by row, values = <true/false>
 * @tparam full_in0: As at the init, values = <true/false>
 * @param operand0: CB of the activations; its read pointer is the SrcB base.
 * @param operand1: CB of the weights; its read pointer is the SrcA base.
 * @param tile_index_0: First activation tile, relative to operand0's read pointer.
 * @param tile_index_1: First weight tile, relative to operand1's read pointer.
 * @param kt_dim: Inner dimension in tiles, 1 or more. Above 255, operand0's page must be exactly two in0 faces.
 * @param ct_dim: Output width in tiles, 1 to 34.
 * @param rt_dim: Activation tile-rows of kt_dim tiles each; 1 unless full_in0.
 * @note Call @ref llk_unpack_AB_custom_mm_init first.
 * @note On the math thread, pair with @ref llk_math_custom_mm (full_in0: @ref llk_math_matmul a tile-row).
 */
template <bool read_transposed = false, bool full_in0 = false>
inline void llk_unpack_AB_custom_mm(
    const std::uint32_t operand0,
    const std::uint32_t operand1,
    const std::uint32_t tile_index_0,
    const std::uint32_t tile_index_1,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1) {
    SAN_HOOK(unsupported());
    // Swap operands, for matmul operand0 goes to SrcB and operand1 goes to SrcA
    const std::uint32_t operandA_id = get_operand_id(operand1);
    const std::uint32_t operandB_id = get_operand_id(operand0);
    const std::uint32_t base_address_A = get_local_cb_interface(operandA_id).fifo_rd_ptr - 1;
    const std::uint32_t base_address_B = get_local_cb_interface(operandB_id).fifo_rd_ptr - 1;
    const std::uint32_t tile_index_A = tile_index_1;
    const std::uint32_t tile_index_B = tile_index_0;
    const std::uint32_t tile_size_A = get_local_cb_interface(operandA_id).fifo_page_size;
    const std::uint32_t tile_size_B = get_local_cb_interface(operandB_id).fifo_page_size;
    // Walks after the first are placed with the in0 page size, so it must be the dense two-face in0 k-tile
    LLK_ASSERT(
        full_in0 || kt_dim <= CUSTOM_MM_MAX_KT_PER_WALK ||
            tile_size_B == (SCALE_DATUM_SIZE(
                                unpack_src_format[operandB_id], 2 * get_operand_face_r_dim(operandB_id) * FACE_C_DIM) >>
                            4),
        "custom_mm: above 255 k-tiles the in0 CB page must be exactly two in0 faces");
    _llk_unpack_AB_custom_mm_<read_transposed, full_in0>(
        base_address_A, base_address_B, tile_index_A, tile_index_B, tile_size_A, tile_size_B, kt_dim, ct_dim, rt_dim);
}

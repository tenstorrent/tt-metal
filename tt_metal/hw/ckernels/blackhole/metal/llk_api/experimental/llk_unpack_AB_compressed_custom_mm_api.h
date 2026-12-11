// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "experimental/llk_unpack_AB_compressed_custom_mm.h"
#include "llk_unpack_common_api.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK UNPACK AB CUSTOM_MM
 *
 * Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
 * in0 tile shape: [{1, 2, 4, 8}, 32]
 * in1 tile shape: [32, 32]
 * rt_dim: 1
 * ct_dim: any integer from 1 to 64, as long as the output tiles fit in DEST (see CustomMmDestLayout)
 * kt_dim: even number from 2 to 254 (inclusive)
 * fidelity: LoFi only
 * throttle: not supported
 *
 * Uses llk_unpack_AB_custom_mm.h as the low-level implementation.
 *************************************************************************/

/**
 * @brief Configure the unpack thread for a compressed custom_mm block matmul.
 *
 * @tparam transpose: Transpose the SrcA read, values = <true/false>
 * @tparam clear_src: Zero both SrcB banks once here, values = <true/false>. Must match the clear_src of
 *                    @ref llk_math_compressed_custom_mm_init.
 * @param operand0: CB of the activations, whose face_r_dim this reads. Its data goes to SrcB.
 * @param operand1: CB of the compressed weights, unused here.
 * @note Call this before @ref llk_unpack_AB_compressed_custom_mm, and again after any other op has run, in
 *       particular one that writes SrcB, SCRATCH_SEC0-2 or GPRs PERF_UNPACK_NUM_TILES_1-3.
 * @note On the math thread, pair with @ref llk_math_compressed_custom_mm_init.
 */
template <bool transpose, bool clear_src>
inline void llk_unpack_AB_compressed_custom_mm_init(const std::uint32_t operand0, const std::uint32_t operand1) {
    SAN_HOOK(unsupported());
    // Swap operands, for matmul operand0 goes to SrcB and operand1 goes to SrcA
    const std::uint32_t operandA_id = get_operand_id(operand1);
    const std::uint32_t operandB_id = get_operand_id(operand0);
    const std::uint32_t operandB_face_r_dim = get_operand_face_r_dim(operandB_id);
    // The activation tile shape comes from its CB: [{1, 2, 4, 8}, 32] (2 faces) or [32, 32] (4 faces).
    const std::uint32_t operandB_num_faces = get_operand_num_faces(operandB_id);

    // (16-byte words: a [32, 32] in0 walks its tiles by this, bf16 or block float)
    const std::uint32_t operandB_tile_size = get_local_cb_interface(operandB_id).fifo_page_size;

    _llk_unpack_AB_compressed_custom_mm_init_<transpose, clear_src>(
        operandB_face_r_dim, operandB_num_faces, operandB_tile_size);
}

/**
 * @brief Unpack rt_dim x kt_dim activation tiles into SrcB and, once per activation tile-row, a kt_dim x ct_dim block
 *        of compressed weight tiles into SrcA.
 *
 * @param operand0: CB of the activations, [rt_dim, kt_dim] tiles row-major (or k-major, see in0_k_stride), from
 *                  in0_tile_index pages past its read pointer.
 * @param operand1: CB of the compressed weights; the weight stream starts in1_tile_index pages past its read pointer.
 * @param base_address_meta: Byte address of the per-tile format metadata; see
 *                           @ref _llk_unpack_AB_compressed_custom_mm_ for the layout.
 * @param kt_dim: Inner dimension in tiles, an even number from 2 to 254.
 * @param ct_dim: Output width in tiles, 1 to 64, as long as the output tiles fit in DEST.
 * @param rt_dim: Activation tile-rows, 1 or more; each is a pass over the weight stream.
 * @param in0_tile_index: The first activation tile, in pages of operand0 past its read pointer.
 * @param in1_tile_index: The weight stream's start, in pages of operand1 past its read pointer.
 * @param in0_k_stride: [32, 32] activations only: 1 row-major; N > 1 k-major ([kt_dim][N] tiles, N >= rt_dim).
 * @note Call @ref llk_unpack_AB_compressed_custom_mm_init first.
 * @note On the math thread, pair with @ref llk_math_compressed_custom_mm.
 */
inline void llk_unpack_AB_compressed_custom_mm(
    const std::uint32_t operand0,
    const std::uint32_t operand1,
    const std::uint32_t base_address_meta,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t in0_tile_index = 0,
    const std::uint32_t in1_tile_index = 0,
    const std::uint32_t in0_k_stride = 1) {
    SAN_HOOK(unsupported());
    // Swap operands, for matmul operand0 goes to SrcB and operand1 goes to SrcA
    const std::uint32_t operandA_id = get_operand_id(operand1);
    const std::uint32_t operandB_id = get_operand_id(operand0);
    // (16-byte words, as the read pointers and page sizes are)
    const std::uint32_t tile_size_B = get_local_cb_interface(operandB_id).fifo_page_size;
    const std::uint32_t base_address_A = get_local_cb_interface(operandA_id).fifo_rd_ptr - 1 +
                                         in1_tile_index * get_local_cb_interface(operandA_id).fifo_page_size;
    const std::uint32_t base_address_B =
        get_local_cb_interface(operandB_id).fifo_rd_ptr - 1 + in0_tile_index * tile_size_B;

    if (ckernel::custom_mm_full_in0(get_operand_num_faces(operandB_id))) {
        _llk_unpack_AB_compressed_custom_mm_<true /* full_in0 */>(
            base_address_A, base_address_B, base_address_meta, kt_dim, ct_dim, rt_dim, tile_size_B, in0_k_stride);
    } else {
        _llk_unpack_AB_compressed_custom_mm_<false /* full_in0 */>(
            base_address_A, base_address_B, base_address_meta, kt_dim, ct_dim, rt_dim, tile_size_B);
    }
}

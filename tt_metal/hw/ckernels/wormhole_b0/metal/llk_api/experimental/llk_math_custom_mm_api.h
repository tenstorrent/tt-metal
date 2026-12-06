// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "experimental/llk_math_custom_mm.h"
#include "llk_math_common_api.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK MATH CUSTOM_MM
 *
 * Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
 * in0 tile shape: [{1, 2, 4, 8}, 32]
 * in1 tile shape: [32, 32] or [32, 16] ([16, 32] with transpose), giving [{1, 2, 4, 8}, 32] or [{1, 2, 4, 8}, 16]
 *                 output tiles
 * rt_dim: 1
 * ct_dim: any integer from 1 to 34, as long as the output tiles fit in the DEST sync region
 *         (custom_mm_tile_rows of the CustomMmDestLayout each)
 * kt_dim: any integer from 1 to 256 (inclusive)
 * fidelity: LoFi only
 * throttle: not supported
 *
 * Uses llk_math_custom_mm.h as the low-level implementation.
 *************************************************************************/

// clear_src matches the compute API's signature (Blackhole hands a cleared SrcB bank from unpack to math). The
// Wormhole unpack init zeroes SrcB with UNP_ZEROSRC, which sets no dvalid, so math has no bank to give back.
template <bool transpose = false, CustomMmDestLayout layout = CustomMmDestLayout::Default, bool clear_src = true>
inline void llk_math_custom_mm_init(
    const std::uint32_t operand0, const std::uint32_t operand1, const std::uint32_t ct_dim = 1) {
    SAN_HOOK(unsupported());
    // Swap operands, for matmul operand0 goes to SrcB and operand1 goes to SrcA
    const std::uint32_t operandB_id = get_operand_id(operand0);
    const std::uint32_t operandA_id = get_operand_id(operand1);
    const std::uint32_t operandB_face_r_dim = get_operand_face_r_dim(operandB_id);
    const std::uint32_t operandA_num_faces = get_operand_num_faces(operandA_id);
    LLK_ASSERT(
        (custom_mm_legal_in1_shape<transpose>(get_operand_tensor_shape(operandA_id))),
        "custom_mm: in1 must be a [32, 32] tile, or [32, 16] ([16, 32] with transpose)");

    // Wormhole: the kernel's fidelity (high fidelity with ct_dim 1, see llk_math_custom_mm.h).
    _llk_math_custom_mm_init_<transpose, layout, MATH_FIDELITY>(operandB_face_r_dim, ct_dim, operandA_num_faces);
}

// Shared by the CB-id execute below and the LLKOperand one (experimental/2_0/llk_math_custom_mm.h), which
// differ only in where operandB_face_r_dim and in1_num_faces come from.
template <CustomMmDestLayout layout = CustomMmDestLayout::Default, bool finalize = custom_mm_split_acc(layout)>
inline void llk_math_custom_mm_impl(
    const std::uint32_t operandB_face_r_dim,
    const std::uint32_t dst_index,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const std::uint32_t in1_num_faces) {
    LLK_ASSERT(
        (custom_mm_fits_dest<DST_SYNC_MODE, layout>(dst_index, ct_dim)),
        "custom_mm: dst_index + ct_dim output tiles overrun the DEST sync region");

    _llk_math_custom_mm_<layout, finalize>(operandB_face_r_dim, dst_index, kt_dim, ct_dim, in1_num_faces);
}

template <CustomMmDestLayout layout = CustomMmDestLayout::Default, bool finalize = custom_mm_split_acc(layout)>
inline void llk_math_custom_mm(
    const std::uint32_t operand0,
    const std::uint32_t operand1,
    const std::uint32_t dst_index,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim = 1) {
    SAN_HOOK(unsupported());
    // Swap operands, for matmul operand0 goes to SrcB and operand1 goes to SrcA
    const std::uint32_t operandB_id = get_operand_id(operand0);
    const std::uint32_t operandA_id = get_operand_id(operand1);
    const std::uint32_t operandB_face_r_dim = get_operand_face_r_dim(operandB_id);
    const std::uint32_t operandA_num_faces = get_operand_num_faces(operandA_id);

    llk_math_custom_mm_impl<layout, finalize>(operandB_face_r_dim, dst_index, kt_dim, ct_dim, operandA_num_faces);
}

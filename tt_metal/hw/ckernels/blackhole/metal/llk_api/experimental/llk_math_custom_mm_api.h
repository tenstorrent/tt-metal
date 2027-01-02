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
 * kt_dim: any integer of 1 or more
 * fidelity: LoFi, or HiFi2 with [32, 32] in1 and a SplitAcc layout (see llk_math_custom_mm.h). HiFi2 is reachable
 *           from this llk_api layer only (Blaze calls it directly); the compute API (api/compute/experimental/
 *           custom_mm.h and 2_0/custom_mm.h) stays LoFi until a compute kernel needs HiFi2.
 * hifi2_dest_scratch: opt-in for HiFi2 DenseSplitAcc with a 16-bit DEST (DST_ACCUM_MODE false, asserted). With
 *           ct_dim 2..8, a finalizing call at dst_index + ct_dim <= 8 runs fidelity phase 1 on DEST rows
 *           256 + 32 * dst_index .. 256 + 32 * (dst_index + ct_dim) - 1 of the acquired bank (DenseSplitAcc tiles
 *           8 + dst_index .. 8 + dst_index + ct_dim - 1) and zeroes them before and after use. The caller must not
 *           hold live tiles there during that call; custom_mm_fits_dest does not check it.
 *           HiFi2 DefaultSplitAcc with in0 faces under 8 rows and ct_dim >= 2 (no opt-in) accumulates phase 1 in rows
 *           +32..+63 of each 64-row output tile, which must be zero at the start of a call chain like the output rows.
 * throttle: not supported
 *
 * Uses llk_math_custom_mm.h as the low-level implementation.
 *************************************************************************/

template <
    bool transpose,
    CustomMmDestLayout layout,
    bool clear_src,
    MathFidelity fidelity = MathFidelity::LoFi,
    bool hifi2_dest_scratch = false>
inline void llk_math_custom_mm_init(
    const std::uint32_t operand0, const std::uint32_t operand1, const std::uint32_t ct_dim = 1) {
    SAN_HOOK(unsupported());
    static_assert(!hifi2_dest_scratch || !DST_ACCUM_MODE, "custom_mm: hifi2_dest_scratch needs a 16-bit DEST");
    // Swap operands, for matmul operand0 goes to SrcB and operand1 goes to SrcA
    const std::uint32_t operandB_id = get_operand_id(operand0);
    const std::uint32_t operandA_id = get_operand_id(operand1);
    const std::uint32_t operandB_face_r_dim = get_operand_face_r_dim(operandB_id);
    const std::uint32_t operandA_num_faces = get_operand_num_faces(operandA_id);
    LLK_ASSERT(
        (custom_mm_legal_in1_shape<transpose>(get_operand_tensor_shape(operandA_id))),
        "custom_mm: in1 must be a [32, 32] tile, or [32, 16] ([16, 32] with transpose)");

    _llk_math_custom_mm_init_<transpose, layout, clear_src, fidelity, hifi2_dest_scratch>(
        operandB_face_r_dim, ct_dim, operandA_num_faces);
}

// Shared by the CB-id execute below and the LLKOperand one (experimental/2_0/llk_math_custom_mm.h), which
// differ only in where operandB_face_r_dim and in1_num_faces come from.
template <
    CustomMmDestLayout layout = CustomMmDestLayout::Default,
    bool finalize = custom_mm_split_acc(layout),
    MathFidelity fidelity = MathFidelity::LoFi,
    bool hifi2_dest_scratch = false>
inline void llk_math_custom_mm_impl(
    const std::uint32_t operandB_face_r_dim,
    const std::uint32_t dst_index,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const std::uint32_t in1_num_faces) {
    static_assert(!hifi2_dest_scratch || !DST_ACCUM_MODE, "custom_mm: hifi2_dest_scratch needs a 16-bit DEST");
    LLK_ASSERT(
        (custom_mm_fits_dest<DST_SYNC_MODE, layout>(dst_index, ct_dim)),
        "custom_mm: dst_index + ct_dim output tiles overrun the DEST sync region");

    _llk_math_custom_mm_<layout, finalize, fidelity, hifi2_dest_scratch>(
        operandB_face_r_dim, dst_index, kt_dim, ct_dim, in1_num_faces);
}

template <
    CustomMmDestLayout layout = CustomMmDestLayout::Default,
    bool finalize = custom_mm_split_acc(layout),
    MathFidelity fidelity = MathFidelity::LoFi,
    bool hifi2_dest_scratch = false>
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

    llk_math_custom_mm_impl<layout, finalize, fidelity, hifi2_dest_scratch>(
        operandB_face_r_dim, dst_index, kt_dim, ct_dim, operandA_num_faces);
}

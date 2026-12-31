// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK eltwise binary math: same names and signatures as Blackhole's experimental/2_0/llk_math_binary.h.

#include <cstdint>

#include "experimental/2_0/llk_hw_configure.h"
#include "llk_math_eltwise_binary.h"
#include "llk_math_eltwise_binary_broadcast.h"

/**
 * @brief Init for Dest = SrcA [op] SrcB (ALU formats + MOP). ELWMUL runs at `math_fidelity`, add/sub at LoFi.
 * @tparam DESC_A, DESC_B: SrcA / SrcB operand descriptors (DESC_A.shape drives the MOP).
 * @tparam src_b_bcast_type: SrcB broadcast (NONE / COL / ROW / SCALAR), same as the unpack init.
 * @param acc_to_dest: Accumulate into Dest instead of overwriting it.
 */
template <
    ckernel::experimental::LLKMemDescriptor DESC_A,
    EltwiseBinaryType eltwise_binary_type,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    MathFidelity math_fidelity = MathFidelity::LoFi,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE,
    ckernel::experimental::LLKMemDescriptor DESC_B = DESC_A>
inline void llk_math_eltwise_binary_init(const std::uint32_t acc_to_dest = 0) {
    static_assert(
        ckernel::experimental::llk_fpu_operand_format<DESC_A.format, DST_ACCUM_MODE>() &&
            ckernel::experimental::llk_fpu_operand_format<DESC_B.format, DST_ACCUM_MODE>(),
        "binary op (Quasar): unsupported operand format; see llk_fpu_operand_format in "
        "experimental/2_0/llk_formats.h.");
    static_assert(binary_reuse_dest == EltwiseBinaryReuseDestType::NONE, "Quasar 2.0 eltwise binary: no Dest reuse.");
    namespace qd = ckernel::experimental::llk_detail;
    constexpr MathFidelity fidelity =
        eltwise_binary_type == EltwiseBinaryType::ELWMUL ? math_fidelity : MathFidelity::LoFi;
    constexpr DataFormat srca = qd::src_format(DESC_A.format, DST_ACCUM_MODE);
    constexpr DataFormat srcb = qd::src_format(DESC_B.format, DST_ACCUM_MODE);
    qd::math_alu_formats<DST_ACCUM_MODE>(srca, srcb);
    if constexpr (src_b_bcast_type == BroadcastType::NONE) {
        _llk_math_eltwise_binary_init_<eltwise_binary_type, fidelity>(srca, srcb, DESC_A.shape, acc_to_dest);
    } else {
        _llk_math_eltwise_binary_broadcast_init_<eltwise_binary_type, src_b_bcast_type, fidelity>(
            srca, srcb, DESC_A.shape, acc_to_dest);
    }
}

/**
 * @brief Dest tile `dst_index` = SrcA [op] SrcB (broadcast per the init). clear_fp32_dst_acc: unused on Quasar.
 * @tparam math_fidelity: Same value as the init; the LLK asserts on a HiFi / LoFi mismatch.
 */
template <
    ckernel::experimental::LLKMemDescriptor DESC_A,
    EltwiseBinaryType eltwise_binary_type,
    BroadcastType src_b_bcast_type,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE>
inline void llk_math_eltwise_binary(std::uint32_t dst_index, [[maybe_unused]] const bool clear_fp32_dst_acc = true) {
    static_assert(binary_reuse_dest == EltwiseBinaryReuseDestType::NONE, "Quasar 2.0 eltwise binary: no Dest reuse.");
    LLK_ASSERT(
        (dst_index <
         ckernel::trisc::
             get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, ckernel::trisc::DstTileShape::Tile32x32>()),
        "eltwise binary: Dest tile exceeds the Dest section");
    if constexpr (src_b_bcast_type == BroadcastType::NONE) {
        _llk_math_eltwise_binary_<eltwise_binary_type, math_fidelity>(dst_index, DESC_A.shape);
    } else {
        _llk_math_eltwise_binary_broadcast_(dst_index);
    }
}

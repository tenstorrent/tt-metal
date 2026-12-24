// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/experimental/generic_moe_gate.h"
#include "api/compute/experimental/2_0/llk_operand.h"
#include "sanitizer/api.h"

// LLKOperand overloads live in this opt-in header, like 2_0/custom_mm.h:
// pulling ckernel::experimental into legacy kernels can collide with the
// top-level experimental namespace used by kernel_args.h.
//
// The scores stay a CB and the bias is an LLKOperand, otherwise the contracts
// of generic_moe_gate.h apply. The bias address is in 16-byte words, using the
// same base convention as cb_read_address(). The caller owns the bias's
// readiness. The FPU add takes its face count from the scores, so the bias
// must have as many faces.

namespace ckernel {

template <DataFormat F1, TensorShape S1>
ALWI void generic_moe_gate_init(const std::uint32_t icb0, experimental::LLKOperand<F1, S1> /*bias*/) {
    SAN_HOOK(unsupported());
    PACK_MATH_CONTEXT(false /*matmul*/);
    UNPACK(({
        const auto in0_id = get_operand_id(icb0);
        LLK_ASSERT(
            get_operand_num_faces(in0_id) == S1.total_num_faces(),
            "generic_moe_gate: the bias must have as many faces as the scores");
        // The CB init's check, with the bias descriptor in place of operand B's CB.
        LLK_ASSERT_BLOCK(are_unpackers_AB_configured_correctly(
            unpack_src_format[in0_id],
            unpack_dst_format[in0_id],
            static_cast<std::uint32_t>(F1),
            static_cast<std::uint32_t>(infer_unpack_dst_format(F1, DST_ACCUM_MODE)),
            get_operand_face_r_dim(in0_id),
            S1.face_r_dim,
            get_operand_num_faces(in0_id),
            S1.total_num_faces()));
        llk_unpack_AB_init_impl<BroadcastType::NONE>(get_operand_tensor_shape(in0_id), S1, ckernel::Transpose::None);
    }));

    // Init copy add (FPU)
    MATH(({
        const auto in0_id = get_operand_id(icb0);
        _llk_math_deepseek_moe_gate_eltwise_binary_init_<
            EltwiseBinaryType::ELWADD,
            DeepseekMoeGateEltwiseBinaryMode::COPY,
            MATH_FIDELITY>(get_operand_num_faces(in0_id), false);
    }));
    // Init topk (SFPU)
    MATH((sfpu::llk_math_sfpu_generic_moe_gate_topk_init()));
}

// The template parameters before F1 are those of the CB overload in generic_moe_gate.h.
template <
    bool normalize = false,
    int num_selected_experts = 8,
    int num_total_experts = 256,
    bool zero_tail = false,
    bool full_sort = false,
    bool generate_indices = true,
    bool do_extra_scale = false,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    bool scores_include_bias = false,
    DataFormat F1,
    TensorShape S1>
ALWI void generic_moe_gate(
    const std::uint32_t icb0,
    experimental::LLKOperand<F1, S1> bias,
    std::uint32_t eps,
    std::uint32_t scale,
    std::uint32_t extra_scale = 0) {
    SAN_HOOK(unsupported());
    static_assert(num_selected_experts >= 1 && num_selected_experts <= 16);
    static_assert(
        !is_fp32_dest_acc_en && !DST_ACCUM_MODE,
        "generic_moe_gate: the SFPU top-k moves ids/scores with LO16_ONLY/HI16_ONLY (16-bit Dst rows) and needs a "
        "16-bit Dst: fp32_dest_acc_en=false and is_fp32_dest_acc_en=false");

    // Copy add (FPU)
    UNPACK(({
        const auto& in0 = get_local_cb_interface(get_operand_id(icb0));
        llk_unpack_AB_impl<BroadcastType::NONE>(in0.fifo_rd_ptr - 1, bias.l1_address, 0, 0);
    }));
    MATH(({
        const auto in0_id = get_operand_id(icb0);
        _llk_math_deepseek_moe_gate_eltwise_binary_<
            EltwiseBinaryType::ELWADD,
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            MATH_FIDELITY>(get_operand_num_faces(in0_id), 0, true);
    }));

    // Topk SFPU
    MATH((sfpu::llk_math_sfpu_generic_moe_gate_topk<
          normalize,
          num_selected_experts,
          num_total_experts,
          zero_tail,
          full_sort,
          generate_indices,
          do_extra_scale,
          scores_include_bias>(eps, scale, extra_scale)));
}

}  // namespace ckernel

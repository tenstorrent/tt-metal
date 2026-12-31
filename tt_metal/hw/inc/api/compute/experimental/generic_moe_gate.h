// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
// Blackhole and Wormhole B0: the MoE-gate FPU/SFPU LLKs are not ported to Quasar.
#if defined(TRISC_MATH) && (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE))
#include "experimental/llk_math_deepseek_moe_gate_eltwise_binary_api.h"  // fpu kernel which puts values into tile 0 of dest and values+bias into tile 2
#include "experimental/llk_sfpu/llk_math_generic_moe_gate_topk_api.h"
#endif

namespace ckernel {

#if defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)

ALWI void generic_moe_gate_init(uint32_t icb0, uint32_t icb1) {
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(icb0, icb1)));

    // Init copy add (FPU)
    MATH((llk_math_deepseek_moe_gate_eltwise_binary_init_with_operands<
          EltwiseBinaryType::ELWADD,
          DeepseekMoeGateEltwiseBinaryMode::COPY,
          MATH_FIDELITY>(icb0, icb1, false)));
    // Init topk (SFPU)
    MATH((sfpu::llk_math_sfpu_generic_moe_gate_topk_init()));
}

// generate_indices lets the SFPU fill DST[1] with the position identity [0..N-1] before sorting, which is
// what standalone GenericMoeGate needs since it uploads no index tensor. Set it false when the caller has
// pre-loaded DST[1] via copy_tile(input_indices, 0, 1) and wants that mapping to survive the sort -- the
// bit-15-flagged SRAM slots the hot/cold KimiMoeGate path relies on.
// scores_include_bias returns the biased selection scores as the payload (for
// callers such as GPT-OSS that apply softmax to those logits). The default returns
// the original scores; normalize, when enabled, operates on the chosen payload.
// is_fp32_dest_acc_en stays in its position for source compatibility; the gate requires a 16-bit Dst
// (fp32_dest_acc_en=false), and the static_assert below rejects anything else.
template <
    bool normalize = false,
    int num_selected_experts = 8,
    int num_total_experts = 256,
    bool zero_tail = false,
    bool full_sort = false,
    bool generate_indices = true,
    bool do_extra_scale = false,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    bool scores_include_bias = false>
ALWI void generic_moe_gate(uint32_t icb0, uint32_t icb1, uint32_t eps, uint32_t scale, uint32_t extra_scale = 0) {
    static_assert(num_selected_experts >= 1 && num_selected_experts <= 16);
    // The SFPU top-k pairs each 16-bit expert id and score in one LReg lane and moves them with
    // LO16_ONLY/HI16_ONLY SFPLOAD/SFPSTOREs (id from/to the indices tile, score from/to the scores tile),
    // which address Dst as 16-bit rows. With fp32 Dest accumulation the FPU copy-add writes 32-bit rows,
    // which the top-k would then read as 16-bit rows. is_fp32_dest_acc_en is kept for source compatibility
    // and is not forwarded to the top-k; reject it (and DST_ACCUM_MODE) rather than compute garbage.
    static_assert(
        !is_fp32_dest_acc_en && !DST_ACCUM_MODE,
        "generic_moe_gate: the SFPU top-k moves ids/scores with LO16_ONLY/HI16_ONLY (16-bit Dst rows) and needs a "
        "16-bit Dst: fp32_dest_acc_en=false and is_fp32_dest_acc_en=false");

    // Copy add (FPU)
    UNPACK((llk_unpack_AB(icb0, icb1, 0, 0)));
    MATH((llk_math_deepseek_moe_gate_eltwise_binary<EltwiseBinaryType::ELWADD, is_fp32_dest_acc_en, MATH_FIDELITY>(
        icb0, icb1, 0, true)));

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

#endif

}  // namespace ckernel

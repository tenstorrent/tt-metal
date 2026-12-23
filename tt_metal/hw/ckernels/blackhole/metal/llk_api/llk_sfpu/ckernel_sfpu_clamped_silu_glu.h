// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cmath_common.h"
#include "ckernel_sfpu_sigmoid.h"

// Clamped SwiGLU (DeepSeek-V4), a fused binary SFPU op:
//
//   result = silu(min(gate, limit)) * clamp(up, -limit, limit)
//
// gate and up are pinned in dst simultaneously, so the activation runs in one pass with no
// intermediate materialized to L1/DRAM. See api/compute/clamped_silu_glu.h for the kernel-facing API.
//
// The sigmoid takes its reciprocal from sfpu_reciprocal_iter, which requires vConstFloatPrgm0 to hold 2.0f,
// and its exp reads 1/ln2 from vConstFloatPrgm1. Nothing on the binary SFPU init path programs them, and a
// wrong value yields a wrong result with no fault, so clamped_silu_glu_init below is mandatory, and both
// constants must survive from the init to every calculate_clamped_silu_glu call (the contract calculate_sigmoid
// and calculate_silu already have). The kernel itself writes vConstFloatPrgm2 = limit at every call and leaves it
// there: whatever another op parked in LREG14 (sfpu_bcast_scalar_load, for one) is gone after a call.

namespace ckernel::sfpu {

// Distinct from ckernel::sfpu::calculate_swiglu (moe_gpt/device/kernels/swiglu_sfpu.h), the
// gpt-oss / MiniMax-M3 activation reached as RoutedExpertActivation::SwiGluOai: that one shifts
// the up half by +1 and scales the sigmoid argument by alpha=1.702. Here the gate half is a plain
// SiLU, which is what the name says and what a Config of that op could not express -- its `up +
// 1.0f` is hardcoded outside the Config.
//
// calculate_clamped_silu_gate / calculate_clamped in experimental/llk_sfpu/ckernel_sfpu_clamped_silu.h
// are these two halves as unary ops over dst_reg[0]; reusing them costs three passes over dst, not one.
//
// The limit is a compile-time constant of the Config, so no run-time argument carries it: the kernel
// programs it into vConstFloatPrgm2 at each call and builds -limit as a literal. V4 Pro and V4 Flash share
// one value (swiglu_limit = 10.0 in the DeepSeek-V4 HF config -- not the gpt-oss swiglu_limit,
// which is 7.0), so one config covers both; other models add a config beside this one.
struct ClampedSiluGluConfigDsV4 {
    static constexpr float limit = 10.0f;
};

template <bool is_fp32_dest_acc_en, int ITERATIONS = 8, class Config = ClampedSiluGluConfigDsV4>
inline void calculate_clamped_silu_glu(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    constexpr float limit = Config::limit;
    constexpr uint dst_tile_size = 32;  // 32 rows per tile in SFPU addressing

    // The exp's constants that fit the LRegs no row uses, loaded once per call (see _sfpu_sigmoid_core_ for the
    // forms a constant can take): one LReg is free with a 32-bit Dest, two with a 16-bit Dest. 1/ln2 is read
    // from vConstFloatPrgm1, which clamped_silu_glu_init programs.
    HoistedIf<is_fp32_dest_acc_en> neg_ln2_hi = EXP_FP32_NEG_LN2_HI;
    HoistedIf<!is_fp32_dest_acc_en> c1 = EXP_21F_C1, c2 = EXP_21F_C2;

    // The upper bound lives in vConstFloatPrgm2 for the call. It is used twice per row, and a min or max is one
    // SFPSWAP, which writes both of its operands: a bound held in an LReg would have to be reloaded before every
    // use, while a write to a constant register is dropped. The lower bound is used once per row and is loaded
    // as a literal: the other two constant registers hold the reciprocal's 2.0f and the exp's 1/ln2, so none is
    // left for it.
    // The write is here and not in the init so that the kernel does not depend on LREG14 surviving from the init
    // to the call: fused kernels run other SFPU code in between, and some of it writes LREG14 (the reason
    // calculate_silu stays clear of Prgm2). Nothing this kernel calls reads vConstFloatPrgm2. The value is still
    // in LREG14 after the call, see the note at the top of this file.
    sfpi::vConstFloatPrgm2 = limit;

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
        sfpi::vFloat up = sfpi::dst_reg[up_tile_idx * dst_tile_size];

        // The gate half clamps only the top, the up half clamps both ends. The asymmetry is
        // the model's (DeepseekV4Experts._apply_gate for the routed experts this kernel serves,
        // and DeepseekV4MLP.forward for the dense/shared one), not a saturation bound.
        gate = sfpi::min(gate, sfpi::vFloat(sfpi::vConstFloatPrgm2));

        // V4's alpha is 1, so the gate half is a plain SiLU over the clamped value.
        //
        // sigmoid(gate) = 1 / (1 + exp(-gate)): the operations of _sfpu_sigmoid_core_, written out so that the
        // two halves of clamp(up, -limit, limit) can sit where an instruction would otherwise wait a cycle for
        // the multiply-add in front of it: the lower bound between the add and the reciprocal, the upper bound
        // between the two final multiplies. The instruction behind an SFPSWAP always waits one cycle, so in
        // those two places the clamp's own wait is not an extra one. Keep that order when editing.
        sfpi::vFloat exp_neg_gate;
        if constexpr (is_fp32_dest_acc_en) {
            exp_neg_gate = _sfpu_exp_fp32_accurate_<false /*unsafe*/>(
                -gate, sfpi::vConstFloatPrgm1, neg_ln2_hi, EXP_FP32_P0, EXP_FP32_P1);
        } else {
            exp_neg_gate =
                _sfpu_exp_21f_bf16_<true /*is_fp32_dest_acc_en*/>(-gate, sfpi::vConstFloatPrgm1, EXP_21F_C0, c1, c2);
        }
        sfpi::vFloat denominator = 1.0f + exp_neg_gate;
        up = sfpi::max(up, -limit);
        sfpi::vFloat sigmoid = sfpu_reciprocal_iter<is_fp32_dest_acc_en ? 2 : 1 /*max_iter*/>(denominator);

        sfpi::vFloat result = gate * sigmoid;
        up = sfpi::min(up, sfpi::vFloat(sfpi::vConstFloatPrgm2));
        result = result * up;
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        // ADDR_MOD_6 (dest += 2, set by the hw configure) advances Dest by one row: no separate dst_reg++.
        sfpi::dst_reg[out_tile_idx * dst_tile_size].mode(ADDR_MOD_6) = result;
    }
}

inline void clamped_silu_glu_init() {
    // The exact sigmoid's own init: it owns the Prgm0 and Prgm1 requirements noted above.
    sigmoid_init</*APPROXIMATION_MODE=*/false>();
}

}  // namespace ckernel::sfpu

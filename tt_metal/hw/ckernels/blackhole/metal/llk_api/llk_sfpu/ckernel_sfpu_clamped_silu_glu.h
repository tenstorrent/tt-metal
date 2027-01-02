// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cmath_common.h"
#include "ckernel_sfpu_silu.h"

// Clamped SwiGLU (DeepSeek-V4), a fused binary SFPU op:
//
//   result = silu(min(gate, limit)) * clamp(up, -limit, limit)
//
// gate and up are pinned in dst simultaneously, so the activation runs in one pass with no
// intermediate materialized to L1/DRAM. See api/compute/clamped_silu_glu.h for the kernel-facing API.
//
// silu comes from _sfpu_silu_bf16_ and _sfpu_silu_fp32_. The bf16 arm reads vConstFloatPrgm0 = 2.0f for the
// reciprocal and vConstFloatPrgm1 = 1/ln2 for the exp. The fp32 arm reads only Prgm1. Nothing on the binary
// SFPU init path programs them, and a wrong value yields a wrong result with no fault, so clamped_silu_glu_init
// below is mandatory.
//
// silu(gate) is subnormal below gate = -91.86, but the product with up = 10 is normal down to gate = -94.18. The
// helpers return silu(gate) at a power-of-two scale and the kernel removes the scale after it multiplies by up.

namespace ckernel::sfpu {

// The 2^f polynomial of the bf16 arm: p(f) = 1 + c1 * f + c2 * f^2 + c3 * f^3 for f in [0, 1). It is the minimax fit
// with p(0) = 1 and p(f) < 2, so setexp is valid. A tiny gate gives f = 0 and p = 1.
constexpr float SILU_CUBIC_C1 = 0.695117065f;
constexpr float SILU_CUBIC_C2 = 0.227644173f;
constexpr float SILU_CUBIC_C3 = 0.0770675986f;

// Distinct from ckernel::sfpu::calculate_swiglu (moe_gpt/device/kernels/swiglu_sfpu.h), the
// gpt-oss / MiniMax-M3 activation reached as RoutedExpertActivation::SwiGluOai: that one shifts
// the up half by +1 and scales the sigmoid argument by alpha=1.702. Here the gate half is a plain
// SiLU, which is what the name says and what a Config of that op could not express -- its `up +
// 1.0f` is hardcoded outside the Config.
//
// calculate_clamped_silu_gate / calculate_clamped in experimental/llk_sfpu/ckernel_sfpu_clamped_silu.h
// are these two halves as unary ops over dst_reg[0]; reusing them costs three passes over dst, not one.
//
// The limit is compile-time so the kernel never loads it from an LReg. V4 Pro and V4 Flash share
// one value (swiglu_limit = 10.0 in the DeepSeek-V4 HF config -- not the gpt-oss swiglu_limit,
// which is 7.0), so one config covers both; other models add a config beside this one.
struct ClampedSiluGluConfigDsV4 {
    static constexpr float limit = 10.0f;
};

template <bool is_fp32_dest_acc_en, int ITERATIONS = 8, class Config = ClampedSiluGluConfigDsV4>
inline void calculate_clamped_silu_glu(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    constexpr float limit = Config::limit;
    constexpr uint dst_tile_size = 32;  // 32 rows per tile in SFPU addressing

    constexpr float unscale = is_fp32_dest_acc_en ? SILU_FP32_UNSCALE : SILU_BF16_SCALE;

    HoistedIf<!is_fp32_dest_acc_en> c1 = SILU_CUBIC_C1, c2 = SILU_CUBIC_C2, c3 = SILU_CUBIC_C3;
    HoistedIf<is_fp32_dest_acc_en> neg_ln2_hi = EXP_FP32_NEG_LN2_HI, neg_ln2_lo = EXP_FP32_NEG_LN2_LO, p1 = EXP_FP32_P1;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];

        // The gate half clamps only the top, the up half clamps both ends. The asymmetry is
        // the model's (DeepseekV4Experts._apply_gate for the routed experts this kernel serves,
        // and DeepseekV4MLP.forward for the dense/shared one), not a saturation bound.
        gate = sfpi::min(gate, limit);

        // V4's alpha is 1, so the gate half is a plain SiLU over the clamped value.
        sfpi::vFloat silu;
        if constexpr (is_fp32_dest_acc_en) {
            silu = _sfpu_silu_fp32_</*accurate_recip=*/true, /*scaled=*/true>(gate, neg_ln2_hi, neg_ln2_lo, p1);
        } else {
            silu = _sfpu_silu_bf16_</*scaled=*/true>(gate, 1.0f /*c0*/, c1, c2, c3);
        }

        sfpi::vFloat up = sfpi::dst_reg[up_tile_idx * dst_tile_size];
        up = sfpi::clamp(up, -limit, limit);

        sfpi::vFloat result = silu * up;
        result = result * unscale;
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[out_tile_idx * dst_tile_size] = result;
        sfpi::dst_reg++;
    }
}

inline void clamped_silu_glu_init() {
    // sigmoid_init programs the Prgm0 and Prgm1 constants noted above.
    sigmoid_init</*APPROXIMATION_MODE=*/false>();
}

}  // namespace ckernel::sfpu

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "cmath_common.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_sigmoid.h"

// Clamped SwiGLU (DeepSeek-V4), a fused binary SFPU op:
//
//   result = silu(min(gate, limit)) * clamp(up, -limit, limit)
//
// gate and up are pinned in dst simultaneously, so the activation runs in one pass with no
// intermediate materialized to L1/DRAM. See api/compute/clamped_silu_glu.h for the kernel-facing API.
//
// _sfpu_sigmoid_ takes its reciprocal from sfpu_reciprocal_iter, which requires vConstFloatPrgm0
// to hold 2.0f. Nothing on the binary SFPU init path programs it, and a wrong value yields a
// wrong reciprocal with no fault, so clamped_silu_glu_init below is mandatory.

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
// The limit is compile-time so the kernel never loads it from an LReg. V4 Pro and V4 Flash share
// one value (swiglu_limit = 10.0 in the DeepSeek-V4 HF config -- not the gpt-oss swiglu_limit,
// which is 7.0), so one config covers both; other models add a config beside this one.
struct ClampedSiluGluConfigDsV4 {
    static constexpr float limit = 10.0f;
};

/** @brief Clamped SwiGLU math policy (inputs: gate, up), shared by Dest and SrcS. */
template <bool IS_FP32, class Config = ClampedSiluGluConfigDsV4>
struct ClampedSiluGluMath {
    using value_type = sfpi::vFloat;

    // _sfpu_sigmoid_'s own init: it owns the Prgm0 requirement noted above.
    static void init_op() { sigmoid_init<false /*APPROXIMATION_MODE*/>(); }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat gate, sfpi::vFloat up) {
        constexpr float limit = Config::limit;

        // The gate half clamps only the top, the up half clamps both ends. The asymmetry is
        // the model's (DeepseekV4Experts._apply_gate for the routed experts this kernel serves,
        // and DeepseekV4MLP.forward for the dense/shared one), not a saturation bound.
        gate = sfpi::min(gate, limit);
        up = sfpi::clamp(up, -limit, limit);

        // V4's alpha is 1, so the gate half is a plain SiLU over the clamped value.
        sfpi::vFloat result = gate * _sfpu_sigmoid_<IS_FP32>(gate) * up;
        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        return result;
    }
};

/** @brief Math of op::ClampedSiluGlu on Dest and SrcS; a 16-bit layout rounds the result to bf16. */
template <class Config, sfpi::DataLayout LAYOUT>
struct math_for<op::ClampedSiluGlu<Config>, LAYOUT> {
    using type = ClampedSiluGluMath<LAYOUT == sfpi::DataLayout::F32, Config>;
};

template <bool is_fp32_dest_acc_en, int ITERATIONS = 8, class Config = ClampedSiluGluConfigDsV4>
inline void calculate_clamped_silu_glu(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    constexpr float limit = Config::limit;
    constexpr uint dst_tile_size = 32;  // 32 rows per tile in SFPU addressing

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
        sfpi::vFloat up = sfpi::dst_reg[up_tile_idx * dst_tile_size];

        // The gate half clamps only the top, the up half clamps both ends. The asymmetry is
        // the model's (DeepseekV4Experts._apply_gate for the routed experts this kernel serves,
        // and DeepseekV4MLP.forward for the dense/shared one), not a saturation bound.
        gate = sfpi::min(gate, limit);
        up = sfpi::clamp(up, -limit, limit);

        // V4's alpha is 1, so the gate half is a plain SiLU over the clamped value.
        sfpi::vFloat result = gate * _sfpu_sigmoid_<is_fp32_dest_acc_en>(gate) * up;
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[out_tile_idx * dst_tile_size] = result;
        sfpi::dst_reg++;
    }
}

/** @brief Dest clamped SwiGLU op type: the row loop is not unrolled. */
template <bool IS_FP32, class Config, sfpi::DataLayout LAYOUT, int ITERATIONS>
struct SfpuDestOp<ClampedSiluGluMath<IS_FP32, Config>, LAYOUT, ITERATIONS, trisc::DstTileShape::Tile32x32>
    : SfpuDestOpBase<
          SfpuDestOp<ClampedSiluGluMath<IS_FP32, Config>, LAYOUT, ITERATIONS, trisc::DstTileShape::Tile32x32>,
          2 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");
    static constexpr trisc::DstTileShape tile_shape = trisc::DstTileShape::Tile32x32;
    static void init_op() { ClampedSiluGluMath<IS_FP32, Config>::init_op(); }

    // Clamped SwiGLU over the gate and up Dest tiles into a result tile; call init() first.
    static void calculate(
        const std::uint32_t gate_tile_idx, const std::uint32_t up_tile_idx, const std::uint32_t out_tile_idx) {
        constexpr std::uint32_t dst_tile_size = 32;  // 32 rows per tile in SFPU addressing
        using Math = ClampedSiluGluMath<IS_FP32, Config>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const Operand gate{static_cast<int>(gate_tile_idx * dst_tile_size)};
        const Operand up{static_cast<int>(up_tile_idx * dst_tile_size)};
        const Operand out{static_cast<int>(out_tile_idx * dst_tile_size)};
        const auto setup = math_setup<Math>();

        // Not unrolled, unlike the shared Dest loop.
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, out, gate, up);
            sfpi::dst_reg++;
        }
    }
};

inline void clamped_silu_glu_init() {
    // _sfpu_sigmoid_'s own init: it owns the Prgm0 requirement noted above.
    sigmoid_init</*APPROXIMATION_MODE=*/false>();
}

}  // namespace ckernel::sfpu

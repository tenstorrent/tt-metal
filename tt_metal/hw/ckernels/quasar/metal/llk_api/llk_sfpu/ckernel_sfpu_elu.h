// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_expm1_cw.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel::sfpu {

inline void elu_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// The slope the generated elu kernel is fitted for, as FP32 bits; any other slope runs the stock kernel.
inline constexpr std::uint32_t elu_bf16_slope_bits = 0x3f800000u;
// Whether BF16 DEST runs the generated elu kernel as one call over the whole tile.
inline constexpr bool elu_bf16_whole_tile = false;

/** @brief ELU math: x for x >= 0, slope * (exp(x) - 1) below. IS_FP32 false rounds the result to bfloat16. */
template <bool IS_FP32>
struct EluMath {
    using value_type = sfpi::vFloat;

    // The slope, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat alpha;
    };

    // slope: the slope as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t slope) { return {Converter::as_float(slope)}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat x) {
        sfpi::vFloat result = setup.alpha * expm1_cw_clamped(x);

        v_if(x >= 0.0f) { result = x; }
        v_endif;

        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        return result;
    }
};

/** @brief Math of op::Elu on Dest and SrcS; value: the slope as an fp32 bit pattern. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Elu, LAYOUT> {
    using type = EluMath<LAYOUT == sfpi::DataLayout::F32>;
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_elu(uint slope) {
    sfpi::vFloat alpha = Converter::as_float(slope);
// unroll 2: with expm1_cw_clamped inlined the loop body is large enough that
// partial unroll outperforms both full (unroll 8) and no-unroll (~0.8us on WH)
#pragma GCC unroll 2
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat result = alpha * expm1_cw_clamped(x);

        v_if(x >= 0.0f) { result = x; }
        v_endif;

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

/** @brief Dest ELU op type: its own row loop, unrolled by 2. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<EluMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<EluMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate(const std::uint32_t slope) {
        using Math = EluMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>(slope);
// unroll 2: with expm1_cw_clamped inlined the loop body is large enough that
// partial unroll outperforms both full (unroll 8) and no-unroll (~0.8us on WH)
#pragma GCC unroll 2
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

}  // namespace ckernel::sfpu

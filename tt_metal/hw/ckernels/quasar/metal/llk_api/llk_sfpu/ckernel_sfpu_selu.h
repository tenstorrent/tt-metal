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

// selu(x) = scale * x for x>=0, scale * alpha * (exp(x)-1) for x<0
// scale ≈ 1.0507, alpha ≈ 1.6733, scale*alpha ≈ 1.7581

inline void selu_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// The compute API (selu_tile) calls this kernel once per face on this architecture.
inline constexpr bool selu_whole_tile = false;

/** @brief SELU math policy, shared by Dest and SrcS; IS_FP32 false rounds the result to bfloat16. */
template <bool IS_FP32>
struct SeluMath {
    using value_type = sfpi::vFloat;

    // scale and scale * alpha, kept in registers across the rows; scale only in the bf16 arm (see calculate_selu).
    struct Setup {
#ifdef INP_FLOAT32
        float scale_val;
#else
        sfpi::vFloat scale_val;
#endif
        sfpi::vFloat scale_alpha;
    };

    // scale / alpha: fp32 bit patterns.
    sfpi_inline static Setup setup(const std::uint32_t scale, const std::uint32_t alpha) {
        return {Converter::as_float(scale), Converter::as_float(scale) * Converter::as_float(alpha)};
    }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat x) {
        // Plain Horner: with the two setup values held in registers, the split of the FP32 polynomial runs out of
        // LRegs when they are run-time arguments.
        sfpi::vFloat result = setup.scale_alpha * expm1_cw_clamped<PolynomialEvaluator::NoSplit>(x);

        v_if(x >= 0.0f) { result = setup.scale_val * x; }
        v_endif;

        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        return result;
    }
};

/** @brief Math of op::Selu on Dest and SrcS; values: scale, alpha as fp32 bit patterns. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Selu, LAYOUT> {
    using type = SeluMath<LAYOUT == sfpi::DataLayout::F32>;
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_selu(uint32_t scale, uint32_t alpha) {
#ifdef INP_FLOAT32
    // The fp32 arm's degree-5 expm1 polynomial leaves no LReg to hold scale across the loop ("too few lregs
    // to hold live values"), so it is loaded per row where it is used.
    const float scale_val = Converter::as_float(scale);
#else
    const sfpi::vFloat scale_val = Converter::as_float(scale);
#endif
    const sfpi::vFloat scale_alpha = Converter::as_float(scale) * Converter::as_float(alpha);
// unroll 2: with expm1_cw_clamped inlined the loop body is large enough that
// partial unroll outperforms both full (unroll 8) and no-unroll (~0.8us on WH)
#pragma GCC unroll 2
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat result = scale_alpha * expm1_cw_clamped(x);

        v_if(x >= 0.0f) { result = scale_val * x; }
        v_endif

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

/** @brief Dest SELU op type: its own row loop, unrolled by 2. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<SeluMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<SeluMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate(const std::uint32_t scale, const std::uint32_t alpha) {
        using Math = SeluMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>(scale, alpha);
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

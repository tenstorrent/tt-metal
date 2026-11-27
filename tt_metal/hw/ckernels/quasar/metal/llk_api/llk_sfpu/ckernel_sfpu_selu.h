// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_expm1_cw.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

// selu(x) = scale * x for x>=0, scale * alpha * (exp(x)-1) for x<0
// scale ≈ 1.0507, alpha ≈ 1.6733, scale*alpha ≈ 1.7581

inline void selu_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/**
 * @brief SELU math policy, shared by Dest and SrcS.
 *
 * @tparam IS_FP32: 32-bit register; false rounds the result to bfloat16.
 */
template <bool IS_FP32>
struct SeluMath {
    using value_type = sfpi::vFloat;

    // scale and scale * alpha, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat scale_val;
        sfpi::vFloat scale_alpha;
    };

    // scale / alpha: fp32 bit patterns.
    sfpi_inline static Setup setup(const std::uint32_t scale, const std::uint32_t alpha) {
        return {Converter::as_float(scale), Converter::as_float(scale) * Converter::as_float(alpha)};
    }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat x) {
        sfpi::vFloat result = setup.scale_alpha * expm1_cw_clamped(x);

        v_if(x >= 0.0f) { result = setup.scale_val * x; }
        v_endif;

        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        return result;
    }
};

/**
 * @brief SELU of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param scale: scale as an fp32 bit pattern.
 * @param alpha: alpha as an fp32 bit pattern.
 */
template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    int ITERATIONS = 8,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_selu(std::uint32_t scale, std::uint32_t alpha) {
    using Math = SeluMath<is_fp32_dest_acc_en>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<Math>(scale, alpha);
// unroll 2: with expm1_cw_clamped inlined the loop body is large enough that
// partial unroll outperforms both full (unroll 8) and no-unroll (~0.8us on WH)
#pragma GCC unroll 2
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS SELU op type, run(num_tiles, scale, alpha) as fp32 bit patterns; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using SeluSrcs =
    SrcsUnary<SeluMath<SrcsLayout<LAYOUT>::is_32bit>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace ckernel::sfpu

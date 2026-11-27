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

inline void celu_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// celu(x) = x for x>=0, alpha*(exp(x/alpha)-1) for x<0

/**
 * @brief CELU math policy, shared by Dest and SrcS.
 *
 * @tparam IS_FP32: 32-bit register; false rounds the result to bfloat16.
 */
template <bool IS_FP32>
struct CeluMath {
    using value_type = sfpi::vFloat;

    // alpha and 1 / alpha, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat alpha;
        sfpi::vFloat alpha_recip;
    };

    // alpha / alpha_recip: alpha and 1 / alpha as fp32 bit patterns.
    sfpi_inline static Setup setup(const std::uint32_t alpha, const std::uint32_t alpha_recip) {
        return {Converter::as_float(alpha), Converter::as_float(alpha_recip)};
    }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat x) {
        sfpi::vFloat result = setup.alpha * expm1_cw_clamped(setup.alpha_recip * x);

        v_if(x >= 0.0f) { result = x; }
        v_endif;

        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        return result;
    }
};

/**
 * @brief CELU of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param param0: alpha as an fp32 bit pattern.
 * @param param1: 1 / alpha as an fp32 bit pattern.
 */
template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    int ITERATIONS = 8,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_celu(std::uint32_t param0, std::uint32_t param1) {
    using Math = CeluMath<is_fp32_dest_acc_en>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<Math>(param0, param1);
// unroll 2: with expm1_cw_clamped inlined the loop body is large enough that
// partial unroll outperforms both full (unroll 8) and no-unroll (~0.8us on WH)
#pragma GCC unroll 2
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS CELU op type, run(num_tiles, alpha, alpha_recip) as fp32 bit patterns; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using CeluSrcs =
    SrcsUnary<CeluMath<SrcsLayout<LAYOUT>::is_32bit>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace ckernel::sfpu

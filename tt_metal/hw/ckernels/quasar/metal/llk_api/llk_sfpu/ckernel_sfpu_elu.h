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

inline void elu_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// The slope the generated elu kernel is fitted for, as FP32 bits; any other slope runs the stock kernel.
inline constexpr std::uint32_t elu_bf16_slope_bits = 0x3f800000u;
// Whether BF16 DEST runs the generated elu kernel as one call over the whole tile.
inline constexpr bool elu_bf16_whole_tile = false;

// elu(x) = x for x>=0, slope*(exp(x)-1) for x<0

/**
 * @brief ELU math policy, shared by Dest and SrcS.
 *
 * @tparam IS_FP32: 32-bit register; false rounds the result to bfloat16.
 */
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

/**
 * @brief ELU of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param slope: the slope as an fp32 bit pattern.
 */
template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    int ITERATIONS = 8,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_elu(std::uint32_t slope) {
    using Math = EluMath<is_fp32_dest_acc_en>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<Math>(slope);
// unroll 2: with expm1_cw_clamped inlined the loop body is large enough that
// partial unroll outperforms both full (unroll 8) and no-unroll (~0.8us on WH)
#pragma GCC unroll 2
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS ELU op type, run(num_tiles, slope) with the slope as an fp32 bit pattern; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using EluSrcs =
    SrcsUnary<EluMath<SrcsLayout<LAYOUT>::is_32bit>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace ckernel::sfpu

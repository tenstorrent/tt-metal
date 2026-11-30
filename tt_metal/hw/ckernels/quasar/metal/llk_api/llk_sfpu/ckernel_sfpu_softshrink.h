// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

inline void softshrink_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/**
 * @brief Softshrink math policy, shared by Dest and SrcS.
 *
 * @note apply() is the operand form: it stores 0 to every lane, then the shrunk value to the lanes outside
 *       [-lambda, lambda].
 */
struct SoftshrinkMath {
    using value_type = sfpi::vFloat;

    // lambda, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat lambda;
    };

    // param0: lambda as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t param0) { return {Converter::as_float(param0)}; }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        // Softshrink(x) = x - λ if x > λ, x + λ if x < -λ, else 0
        sfpi::vFloat v = input.load(index);
        output.store_noinc(index, 0.0f);
        v_if(v > setup.lambda) { output.store_noinc(index, v - setup.lambda); }
        v_elseif(v < (-setup.lambda)) { output.store(index, v + setup.lambda); }
        v_endif;
    }
};

/**
 * @brief Softshrink of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param param0: lambda as an fp32 bit pattern.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_softshrink(std::uint32_t param0) {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<SoftshrinkMath>(param0);
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<SoftshrinkMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS softshrink op type, run(num_tiles, param0) with lambda as an fp32 bit pattern; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using SoftshrinkSrcs = SrcsUnary<SoftshrinkMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace ckernel::sfpu

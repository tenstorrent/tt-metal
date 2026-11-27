// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

inline void prelu_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/** @brief PReLU math policy, out = x for x >= 0, x * slope for x < 0, shared by Dest and SrcS. */
struct PreluMath {
    using value_type = sfpi::vFloat;

    // The slope, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat init;
    };

    // value: the slope as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t value) { return {Converter::as_float(value)}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat a) {
        v_if(a < 0.0f) { a = a * setup.init; }
        v_endif;
        return a;
    }
};

/**
 * @brief PReLU of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param value: the slope as an fp32 bit pattern.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_prelu(const std::uint32_t value) {
    // SFPU microcode
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<PreluMath>(value);

#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<PreluMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS PReLU op type, run(num_tiles, value) with the slope as an fp32 bit pattern; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using PreluSrcs = SrcsUnary<PreluMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel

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

/** @brief Math of op::Prelu on Dest and SrcS; value: the slope as an fp32 bit pattern. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Prelu, LAYOUT> {
    using type = PreluMath;
};

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_prelu(const uint value) {
    // SFPU microcode
    vFloat init = Converter::as_float(value);

#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat a = dst_reg[0];
        v_if(a < 0.0f) { a = a * init; }
        v_endif;
        dst_reg[0] = a;
        dst_reg++;
    }
}
}  // namespace sfpu
}  // namespace ckernel

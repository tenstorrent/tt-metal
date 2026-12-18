// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel::sfpu {

inline void softshrink_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/** @brief Softshrink math policy, shared by Dest and SrcS; apply() is the operand form: it stores 0, then the value. */
struct SoftshrinkMath {
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;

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

/** @brief Math of op::Softshrink on Dest and SrcS; value: lambda as an fp32 bit pattern. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Softshrink, LAYOUT> {
    using type = SoftshrinkMath;
};

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_softshrink(uint32_t param0) {
    // Softshrink(x) = x - λ if x > λ, x + λ if x < -λ, else 0
    // SFPU microcode
    sfpi::vFloat lambda = Converter::as_float(param0);
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = 0.0f;
        v_if(v > lambda) { sfpi::dst_reg[0] = v - lambda; }
        v_elseif(v < (-lambda)) { sfpi::dst_reg[0] = v + lambda; }
        v_endif;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu

// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Float compare with a scalar math policy, out = (x COMP value) ? 1.0 : 0.0.
template <SfpuType COMP>
struct UnaryCompFloatMath {
    static_assert(
        COMP == SfpuType::unary_eq || COMP == SfpuType::unary_ne || COMP == SfpuType::unary_gt ||
            COMP == SfpuType::unary_lt || COMP == SfpuType::unary_ge || COMP == SfpuType::unary_le,
        "UnaryCompFloatMath supports unary_eq, unary_ne, unary_gt, unary_lt, unary_ge and unary_le");
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;

    // ne, ge and le hold where the test of eq, lt and gt fails: they store 1.0 first and 0.0 under that test.
    static constexpr bool stores_one_first =
        COMP == SfpuType::unary_ne || COMP == SfpuType::unary_ge || COMP == SfpuType::unary_le;

    // The scalar, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat s;
    };

    // value: the scalar as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t value) { return {Converter::as_float(value)}; }

    // Operand form: one result is stored to every lane, then the other to the lanes the test selects.
    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        const sfpi::vFloat v = input.load(index);
        output.store_noinc(index, stores_one_first ? 1.0f : 0.0f);
        if constexpr (COMP == SfpuType::unary_eq || COMP == SfpuType::unary_ne) {
            v_if(v == setup.s) { output.store(index, stores_one_first ? 0.0f : 1.0f); }
            v_endif;
        } else if constexpr (COMP == SfpuType::unary_gt || COMP == SfpuType::unary_le) {
            v_if(v > setup.s) { output.store(index, stores_one_first ? 0.0f : 1.0f); }
            v_endif;
        } else {
            v_if(v < setup.s) { output.store(index, stores_one_first ? 0.0f : 1.0f); }
            v_endif;
        }
    }
};

/** @brief Math of op::UnaryCompFloat<COMP> on Dest and SrcS; value: the scalar as an fp32 bit pattern. */
template <SfpuType COMP, sfpi::DataLayout LAYOUT>
struct math_for<op::UnaryCompFloat<COMP>, LAYOUT> {
    using type = UnaryCompFloatMath<COMP>;
};

inline void unary_ne_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_unary_ne(uint value) {
    // SFPU microcode
    sfpi::vFloat s = Converter::as_float(value);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = 1.0f;
        v_if(v == s) { sfpi::dst_reg[0] = 0.0f; }
        v_endif;

        sfpi::dst_reg++;
    }
}

inline void unary_eq_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_unary_eq(uint value) {
    // SFPU microcode
    sfpi::vFloat s = Converter::as_float(value);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = 0.0f;
        v_if(v == s) { sfpi::dst_reg[0] = 1.0f; }
        v_endif;

        sfpi::dst_reg++;
    }
}

inline void unary_gt_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_unary_gt(uint value) {
    // SFPU microcode
    sfpi::vFloat s = Converter::as_float(value);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = 0.0f;
        v_if(v > s) { sfpi::dst_reg[0] = 1.0f; }
        v_endif;

        sfpi::dst_reg++;
    }
}

inline void unary_lt_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_unary_lt(uint value) {
    // SFPU microcode
    sfpi::vFloat s = Converter::as_float(value);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = 0.0f;
        v_if(v < s) { sfpi::dst_reg[0] = 1.0f; }
        v_endif;

        sfpi::dst_reg++;
    }
}

inline void unary_ge_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_unary_ge(uint value) {
    // SFPU microcode
    sfpi::vFloat s = Converter::as_float(value);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = 1.0f;
        v_if(v < s) { sfpi::dst_reg[0] = 0.0f; }
        v_endif;

        sfpi::dst_reg++;
    }
}

inline void unary_le_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_unary_le(uint value) {
    // SFPU microcode
    sfpi::vFloat s = Converter::as_float(value);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = 1.0f;
        v_if(v > s) { sfpi::dst_reg[0] = 0.0f; }
        v_endif;

        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel

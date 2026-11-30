// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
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
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

/**
 * @brief Float compare with a scalar math policy, out = (x COMP value) ? 1.0 : 0.0; shared by Dest and SrcS.
 *
 * @tparam COMP: One of SfpuType::unary_eq/ne/gt/lt/ge/le.
 * @note apply() is the operand form: it stores one result to every lane, then the other one to the lanes its
 *       test selects.
 */
template <SfpuType COMP>
struct UnaryCompFloatMath {
    static_assert(
        COMP == SfpuType::unary_eq || COMP == SfpuType::unary_ne || COMP == SfpuType::unary_gt ||
            COMP == SfpuType::unary_lt || COMP == SfpuType::unary_ge || COMP == SfpuType::unary_le,
        "UnaryCompFloatMath supports unary_eq, unary_ne, unary_gt, unary_lt, unary_ge and unary_le");
    using value_type = sfpi::vFloat;

    // ne, ge and le hold where the test of eq, lt and gt fails: they store 1.0 first and 0.0 under that test.
    static constexpr bool stores_one_first =
        COMP == SfpuType::unary_ne || COMP == SfpuType::unary_ge || COMP == SfpuType::unary_le;

    // The scalar, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat s;
    };

    // value: the scalar as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t value) { return {Converter::as_float(value)}; }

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

inline void unary_ne_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/**
 * @brief out = (x != value) ? 1.0 : 0.0 over a Dest span, in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param value: the scalar as an fp32 bit pattern.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_unary_ne(std::uint32_t value) {
    using Math = UnaryCompFloatMath<SfpuType::unary_ne>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<Math>(value);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

inline void unary_eq_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/**
 * @brief out = (x == value) ? 1.0 : 0.0 over a Dest span, in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param value: the scalar as an fp32 bit pattern.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_unary_eq(std::uint32_t value) {
    using Math = UnaryCompFloatMath<SfpuType::unary_eq>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<Math>(value);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

inline void unary_gt_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/**
 * @brief out = (x > value) ? 1.0 : 0.0 over a Dest span, in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param value: the scalar as an fp32 bit pattern.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_unary_gt(std::uint32_t value) {
    using Math = UnaryCompFloatMath<SfpuType::unary_gt>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<Math>(value);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

inline void unary_lt_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/**
 * @brief out = (x < value) ? 1.0 : 0.0 over a Dest span, in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param value: the scalar as an fp32 bit pattern.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_unary_lt(std::uint32_t value) {
    using Math = UnaryCompFloatMath<SfpuType::unary_lt>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<Math>(value);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

inline void unary_ge_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/**
 * @brief out = (x >= value) ? 1.0 : 0.0 over a Dest span, in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param value: the scalar as an fp32 bit pattern.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_unary_ge(std::uint32_t value) {
    using Math = UnaryCompFloatMath<SfpuType::unary_ge>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<Math>(value);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

inline void unary_le_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/**
 * @brief out = (x <= value) ? 1.0 : 0.0 over a Dest span, in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param value: the scalar as an fp32 bit pattern.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_unary_le(std::uint32_t value) {
    using Math = UnaryCompFloatMath<SfpuType::unary_le>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<Math>(value);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS float compare-with-a-scalar op type, run(num_tiles, value) with the scalar as fp32 bits; Sfpi only. */
template <SfpuType COMP, sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using UnaryCompFloatSrcs =
    SrcsUnary<UnaryCompFloatMath<COMP>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel

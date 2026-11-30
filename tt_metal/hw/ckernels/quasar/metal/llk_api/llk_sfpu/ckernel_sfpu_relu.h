// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// SFPI clamp of val to [0, threshold]; copied from the Blackhole tt-llk relu header for the
// SFPI kernels that call it (activations' hardsigmoid).
sfpi_inline sfpi::vFloat _relu_max_body_(sfpi::vFloat val, sfpi::vFloat threshold) {
    sfpi::vFloat result = val;
    v_if(result > threshold) { result = threshold; }
    v_endif;
    v_if(result < 0.0f) { result = 0.0f; }
    v_endif;
    return result;
}

/** @brief ReLU math policy, out = max(0, x) through SFPNONLINEAR's RELU mode; shared by Dest and SrcS. */
struct ReluMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in) { return sfpi::rectified_linear_unit(in); }
};

/**
 * @brief ReLU of a Dest span in place: out = max(0, x).
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <int ITERATIONS = SFPU_ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_relu_() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<ReluMath, 1 /*ITERATIONS*/>(Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS ReLU op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using ReluSrcs = SrcsUnary<ReluMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

template <typename T>
inline std::uint32_t _relu_threshold_bits_(T threshold) {
    static_assert(
        std::is_same_v<T, float> || std::is_same_v<T, std::uint32_t>, "Threshold type must be float or uint32_t");
    if constexpr (std::is_same_v<T, float>) {
        return __builtin_bit_cast(std::uint32_t, threshold);
    } else {
        return threshold;
    }
}

/** @brief Leaky ReLU math policy, out = x where the sign bit is clear, else x * slope; shared by Dest and SrcS. */
struct LeakyReluMath {
    using value_type = sfpi::vFloat;

    // The slope, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat slope;
    };

    // slope: the slope as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t slope) { return {Converter::as_float(slope)}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat in) {
        // nearby(): a plain sign-bit test (SFPSETCC), so -0.0 and a negative NaN take the multiply too.
        // The + 0.0f keeps the product in one SFPMAD (x * slope + 0).
        v_if(sfpi::nearby(sfpi::as<sfpi::vInt>(in) < 0)) { in = in * setup.slope + 0.0f; }
        v_endif;
        return in;
    }
};

/**
 * @brief Leaky ReLU of a Dest span in place: x where the sign bit is clear, x * slope elsewhere.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param slope: the slope as an fp32 bit pattern.
 */
template <int ITERATIONS = SFPU_ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_lrelu_(const std::uint32_t slope) {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<LeakyReluMath>(slope);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<LeakyReluMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS leaky ReLU op type, run(num_tiles, slope) with the slope as an fp32 bit pattern; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using LeakyReluSrcs = SrcsUnary<LeakyReluMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/** @brief ReLU-min math policy, out = max(x, threshold); shared by Dest and SrcS. */
struct ReluMinMath {
    using value_type = sfpi::vFloat;

    // The threshold, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat threshold;
    };

    // threshold: the lower bound as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t threshold) { return {Converter::as_float(threshold)}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat in) {
        v_if(setup.threshold > in) { in = setup.threshold; }
        v_endif;
        return in;
    }
};

/**
 * @brief ReLU-min of a Dest span in place: out = max(x, threshold).
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param threshold: the lower bound, a float or its fp32 bit pattern.
 */
template <
    typename VectorType,
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    typename T,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _relu_min_(T threshold) {
    static_assert(ITERATIONS == SFPU_ITERATIONS);
    static_assert(std::is_same_v<VectorType, sfpi::vFloat>, "Quasar relu_min is float-only");
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<ReluMinMath>(_relu_threshold_bits_(threshold));
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<ReluMinMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS ReLU-min op type, run(num_tiles, threshold) with the lower bound as an fp32 bit pattern; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using ReluMinSrcs = SrcsUnary<ReluMinMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/** @brief ReLU-max math policy, out = max(0, min(x, threshold)); shared by Dest and SrcS. */
struct ReluMaxMath {
    using value_type = sfpi::vFloat;

    // The threshold, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat threshold;
    };

    // threshold: the upper bound as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t threshold) { return {Converter::as_float(threshold)}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat in) {
        v_if(in > setup.threshold) { in = setup.threshold; }
        v_endif;
        return sfpi::rectified_linear_unit(in);
    }
};

/**
 * @brief ReLU-max of a Dest span in place: out = max(0, min(x, threshold)).
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param threshold: the upper bound, a float or its fp32 bit pattern.
 */
template <
    typename VectorType,
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    typename T,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _relu_max_(T threshold) {
    static_assert(ITERATIONS == SFPU_ITERATIONS);
    static_assert(std::is_same_v<VectorType, sfpi::vFloat>, "Quasar relu_max is float-only");
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<ReluMaxMath>(_relu_threshold_bits_(threshold));
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<ReluMaxMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS ReLU-max op type, run(num_tiles, threshold) with the upper bound as an fp32 bit pattern; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using ReluMaxSrcs = SrcsUnary<ReluMaxMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel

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

/** @brief Math of op::Relu on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Relu, LAYOUT> {
    using type = ReluMath;
};

// ReLU of a Dest span in place; LAYOUT Default lets the HW derive the format from the ALU config.
template <int ITERATIONS = SFPU_ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_relu_() {
    // Own loop: this header is reached (via tt-llk's ckernel_sfpu.h) before ckernel_sfpu_dest.h declares SfpuDestOp.
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<ReluMath>();
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<ReluMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

// A relu threshold, given as a float or as its fp32 bit pattern, as the bit pattern.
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

/** @brief Math of op::LeakyRelu on Dest and SrcS; value: the slope as an fp32 bit pattern. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::LeakyRelu, LAYOUT> {
    using type = LeakyReluMath;
};

// Leaky ReLU of a Dest span in place; slope is an fp32 bit pattern.
template <int ITERATIONS = SFPU_ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_lrelu_(const std::uint32_t slope) {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<LeakyReluMath>(slope);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<LeakyReluMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/**
 * @brief Leaky relu with the Blackhole calculate_lrelu signature: x for x >= 0, x * slope otherwise.
 *
 * @tparam APPROXIMATION_MODE: unused; keeps the compute API's (APPROX) template list.
 * @param slope: fp32 bit pattern of the negative slope.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_lrelu(const std::uint32_t slope) {
    _calculate_lrelu_<ITERATIONS>(slope);
}

/**
 * @brief Int32 relu clamp on two's-complement Dest: max(x, t) or max(min(x, t), 0).
 *
 * Blackhole splits each compare on the sign of the threshold because its signed compare subtracts and
 * overflows for operands 2^31 or more apart. On Quasar sfpi::max/min on vInt lower to SFPSWAP with a
 * true two's-complement compare (see ckernel_sfpu_unary_max_min.h), so the full int32 range needs no
 * split.
 *
 * @tparam IS_LOWER_BOUND: true for relu_min (max(x, t)), false for relu_max (max(min(x, t), 0)).
 * @param threshold: two's-complement int32 threshold.
 * @note No SFPNOP after SFPSWAP: SFPSWAP always stalls the next SFPU instruction.
 */
template <bool APPROXIMATION_MODE, bool IS_LOWER_BOUND, int ITERATIONS = SFPU_ITERATIONS>
inline void relu_clamp_int(const std::uint32_t threshold) {
    const sfpi::vInt t = static_cast<std::int32_t>(threshold);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vInt x = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        if constexpr (IS_LOWER_BOUND) {
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = sfpi::max(x, t);
        } else {
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = sfpi::max(sfpi::min(x, t), sfpi::vInt(0));
        }
        sfpi::dst_reg++;
    }
}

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

/** @brief Math of op::ReluMin on Dest and SrcS; value: the lower bound as an fp32 bit pattern. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::ReluMin, LAYOUT> {
    using type = ReluMinMath;
};

// ReLU-min of a Dest span in place; threshold is a float or its fp32 bit pattern.
// VectorType sfpi::vInt is relu_tile_int32's two's-complement path (relu_clamp_int, uint32_t threshold).
template <
    typename VectorType,
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    typename T,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _relu_min_(T threshold) {
    static_assert(ITERATIONS == SFPU_ITERATIONS);
    static_assert(
        std::is_same_v<VectorType, sfpi::vFloat> || std::is_same_v<VectorType, sfpi::vInt>,
        "VectorType must be sfpi::vFloat or sfpi::vInt");
    if constexpr (std::is_same_v<VectorType, sfpi::vInt>) {
        static_assert(std::is_same_v<T, std::uint32_t>, "An int32 relu_min takes a uint32_t threshold");
        relu_clamp_int<APPROXIMATION_MODE, true /*IS_LOWER_BOUND*/, ITERATIONS>(threshold);
    } else {
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<ReluMinMath>(_relu_threshold_bits_(threshold));
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<ReluMinMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
}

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

/** @brief Math of op::ReluMax on Dest and SrcS; value: the upper bound as an fp32 bit pattern. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::ReluMax, LAYOUT> {
    using type = ReluMaxMath;
};

// ReLU-max of a Dest span in place; threshold is a float or its fp32 bit pattern.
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
        calculate_operands<ReluMaxMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel

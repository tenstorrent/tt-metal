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

// Calculates RELU for number of rows of output SFPU ops (Quasar = 2 rows)
inline void _calculate_relu_sfp_rows_() {
    TTI_SFPLOAD(
        p_sfpu::LREG0,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0,
        0);  // load from dest into lreg[0], uses ADDR_MOD_7 (set to all zeroes)

    // SFPARECIP with RELU_MODE does relu eltwise
    TTI_SFPNONLINEAR(
        p_sfpu::LREG0,
        p_sfpu::LREG1,
        p_sfpnonlinear::RELU_MODE);  // Read value from lreg[0], get relu value, load back into lreg[1]

    // Store from lreg[1] into dest register
    TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, 0);
}

// Implements standard relu which does max(0, x)
template <int ITERATIONS = SFPU_ITERATIONS>
inline void _calculate_relu_() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        _calculate_relu_sfp_rows_();
        ckernel::math::_incr_counters_<0x0, 0x0, ckernel::math::SFP_ROWS, 0x0>();  // does the dest_reg++ (increments by
                                                                                   // 2 rows)
    }
}

inline void _relu_load_threshold_(const std::uint32_t threshold) {
    TT_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_LOWER, threshold & 0xFFFF);
    TT_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, threshold >> 16);
}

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

// Calculates Leaky RELU for number of rows of output SFPU ops (Quasar = 2 rows)
inline void _calculate_lrelu_sfp_rows_() {
    TTI_SFPLOAD(
        p_sfpu::LREG0,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0,
        0);  // load from dest into lreg[0], uses ADDR_MOD_7 (set to all zeroes)

    TTI_SFPSETCC(0, p_sfpu::LREG0, 0);  // condition - if value in LREG0 is negative //will set cc result reg

    TTI_SFPMAD(
        p_sfpu::LREG0,
        p_sfpu::LREG2,
        p_sfpu::LCONST_0,
        p_sfpu::LREG0,
        0);  // Multiply and add - LREG0 * LREG2 + LCONST_0 (x * slope + 0)

    TTI_SFPENCC(0, 0);  // clear cc result reg

    // Store from lreg0 into dest register
    TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, 0);
}

// Implements leaky relu which return x when x > 0 and x*slope when x < 0.
template <int ITERATIONS = SFPU_ITERATIONS>
inline void _calculate_lrelu_(const std::uint32_t slope) {
    _relu_load_threshold_(slope);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        _calculate_lrelu_sfp_rows_();
        ckernel::math::_incr_counters_<0x0, 0x0, ckernel::math::SFP_ROWS, 0x0>();  // does the dest_reg++ (increments by
                                                                                   // 2 rows)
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

// Calculates RELU MIN for number of rows of output SFPU ops (Quasar = 2 rows)
inline void _calculate_relu_min_sfp_rows_() {
    TTI_SFPLOAD(
        p_sfpu::LREG0,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0,
        0);  // load from dest into lreg[0], uses ADDR_MOD_7 (set to all zeroes)

    TTI_SFPGT(p_sfpgt::IMM12_FP32, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpgt::MOD1_SET_CC);
    TTI_SFPMOV(p_sfpu::LREG2 /*src*/, p_sfpu::LREG0 /*dest*/, 0);
    TTI_SFPENCC(0, 0);

    // Store from lreg0 into dest register
    TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, 0);
}

// VectorType = sfpi::vInt is relu_tile_int32's two's-complement path (relu_clamp_int); vFloat runs
// the SFPGT kernel above.
template <typename VectorType, bool APPROXIMATION_MODE, int ITERATIONS, typename T>
inline void _relu_min_(T threshold) {
    static_assert(ITERATIONS == SFPU_ITERATIONS);
    static_assert(
        std::is_same_v<VectorType, sfpi::vFloat> || std::is_same_v<VectorType, sfpi::vInt>,
        "VectorType must be sfpi::vFloat or sfpi::vInt");
    if constexpr (std::is_same_v<VectorType, sfpi::vInt>) {
        static_assert(std::is_same_v<T, std::uint32_t>, "An int32 relu_min takes a uint32_t threshold");
        relu_clamp_int<APPROXIMATION_MODE, true /*IS_LOWER_BOUND*/, ITERATIONS>(threshold);
    } else {
        _relu_load_threshold_(_relu_threshold_bits_(threshold));
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            _calculate_relu_min_sfp_rows_();
            ckernel::math::_incr_counters_<0x0, 0x0, ckernel::math::SFP_ROWS, 0x0>();  // does the dest_reg++
                                                                                       // (increments by 2 rows)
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

// Calculates RELU MAX for number of rows of output SFPU ops (Quasar = 2 rows)
inline void _calculate_relu_max_sfp_rows_() {
    TTI_SFPLOAD(
        p_sfpu::LREG0,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0,
        0);  // load from dest into lreg[0], uses ADDR_MOD_7 (set to all zeroes)

    TTI_SFPGT(p_sfpgt::IMM12_FP32, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpgt::MOD1_SET_CC);
    TTI_SFPMOV(p_sfpu::LREG2 /*src*/, p_sfpu::LREG0 /*dest*/, 0);
    TTI_SFPENCC(0, 0);

    TTI_SFPNONLINEAR(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpnonlinear::RELU_MODE);

    TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, 0);
}

template <typename VectorType, bool APPROXIMATION_MODE, int ITERATIONS, typename T>
inline void _relu_max_(T threshold) {
    static_assert(ITERATIONS == SFPU_ITERATIONS);
    static_assert(std::is_same_v<VectorType, sfpi::vFloat>, "Quasar relu_max is float-only");
    _relu_load_threshold_(_relu_threshold_bits_(threshold));
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        _calculate_relu_max_sfp_rows_();
        ckernel::math::_incr_counters_<0x0, 0x0, ckernel::math::SFP_ROWS, 0x0>();  // does the dest_reg++ (increments by
                                                                                   // 2 rows)
    }
}

}  // namespace sfpu
}  // namespace ckernel

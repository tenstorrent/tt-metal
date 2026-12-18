// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_trisc_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "cmath_common.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

/** @brief Clamp math policy, out = min(max(x, min_val), max_val), two SFPSWAPs per row; shared by Dest and SrcS. */
struct ClampMath {
    using value_type = sfpi::vFloat;

    // The bounds, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat min_val;
        sfpi::vFloat max_val;
    };

    // min_val / max_val: the bounds as fp32 bit patterns.
    sfpi_inline static Setup setup(const std::uint32_t min_val, const std::uint32_t max_val) {
        return {Converter::as_float(min_val), Converter::as_float(max_val)};
    }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat v) {
        return sfpi::clamp(v, setup.min_val, setup.max_val);
    }
};

/** @brief Math of op::Clamp on Dest and SrcS; values: min_val, max_val as fp32 bit patterns. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Clamp, LAYOUT> {
    using type = ClampMath;
};

/**
 * @brief Element-wise clamp: out = min(max(x, min_val), max_val).
 *
 * Bounds are enforced with v_if/v_elseif compares; min_val/max_val are reinterpreted from their raw
 * 32-bit word to fp32.
 *
 * @tparam APPROXIMATION_MODE: accepted for ABI parity but ignored (clamp is exact).
 * @tparam ITERATIONS: number of SFPU passes over the tile.
 * @param min_val: lower bound as an fp32 bit pattern.
 * @param max_val: upper bound as an fp32 bit pattern.
 * @note The compares lower to SFPMAD against vConstNeg1 (LREG11), so LREG11 must hold -1.0;
 *       @ref _init_sfpu_config_reg_ re-establishes it per SFPU launch.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_clamp(std::uint32_t min_val, std::uint32_t max_val) {
    sfpi::vFloat min_bound = sfpi::as<sfpi::vFloat>(sfpi::vUInt(min_val));
    sfpi::vFloat max_bound = sfpi::as<sfpi::vFloat>(sfpi::vUInt(max_val));
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];

        v_if(val < min_bound) { val = min_bound; }
        v_elseif(val >= max_bound) { val = max_bound; }
        v_endif;

        sfpi::dst_reg[0] = val;
        sfpi::dst_reg++;
    }
}

/**
 * @brief Element-wise int32 clamp on two's-complement Dest: out = min(max(x, min_val), max_val).
 *
 * Same order as Blackhole's calculate_clamp_int32, so min_val > max_val yields max_val. sfpi::max/min
 * on vInt lower to SFPSWAP with a true two's-complement compare (see ckernel_sfpu_unary_max_min.h).
 *
 * @tparam APPROXIMATION_MODE: accepted for ABI parity but ignored (clamp is exact).
 * @param min_val: lower bound as a two's-complement int32.
 * @param max_val: upper bound as a two's-complement int32.
 * @note No SFPNOP after SFPSWAP: SFPSWAP always stalls the next SFPU instruction.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_clamp_int32(const std::uint32_t min_val, const std::uint32_t max_val) {
    const sfpi::vInt lo = static_cast<std::int32_t>(min_val);
    const sfpi::vInt hi = static_cast<std::int32_t>(max_val);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vInt x = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = sfpi::min(sfpi::max(x, lo), hi);
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel

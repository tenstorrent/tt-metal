// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_trisc_common.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "cmath_common.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

/** @brief Clamp math policy, out = min(max(x, min_val), max_val), shared by Dest and SrcS. */
struct ClampMath {
    using value_type = sfpi::vFloat;

    // The bounds, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat min_bound;
        sfpi::vFloat max_bound;
    };

    // min_val / max_val: the bounds as fp32 bit patterns.
    sfpi_inline static Setup setup(const std::uint32_t min_val, const std::uint32_t max_val) {
        return {sfpi::as<sfpi::vFloat>(sfpi::vUInt(min_val)), sfpi::as<sfpi::vFloat>(sfpi::vUInt(max_val))};
    }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat val) {
        v_if(val < setup.min_bound) { val = setup.min_bound; }
        v_elseif(val >= setup.max_bound) { val = setup.max_bound; }
        v_endif;
        return val;
    }
};

/**
 * @brief Element-wise clamp of a Dest span in place.
 *
 * @tparam APPROXIMATION_MODE: accepted for ABI parity but ignored (clamp is exact).
 * @tparam ITERATIONS: number of SFPU passes over the tile.
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param min_val: lower bound as an fp32 bit pattern.
 * @param max_val: upper bound as an fp32 bit pattern.
 * @note The compares lower to SFPMAD against vConstNeg1 (LREG11), so LREG11 must hold -1.0;
 *       @ref _init_sfpu_config_reg_ re-establishes it per SFPU launch.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_clamp(std::uint32_t min_val, std::uint32_t max_val) {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<ClampMath>(min_val, max_val);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<ClampMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS clamp op type, run(num_tiles, min_val, max_val); Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using ClampSrcs = SrcsUnary<ClampMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel

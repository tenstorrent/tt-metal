// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_trisc_common.h"
#include "ckernel_sfpu_dest.h"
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

/** @brief Math of op::Clamp on Dest and SrcS; values: min_val, max_val as fp32 bit patterns. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Clamp, LAYOUT> {
    using type = ClampMath;
};

// Clamp of a Dest span in place. The compares lower to SFPMAD against vConstNeg1, so LREG11 must hold -1.0.
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_clamp(std::uint32_t min_val, std::uint32_t max_val) {
    SfpuDestOp<ClampMath, LAYOUT, ITERATIONS>::calculate(min_val, max_val);
}

}  // namespace sfpu
}  // namespace ckernel

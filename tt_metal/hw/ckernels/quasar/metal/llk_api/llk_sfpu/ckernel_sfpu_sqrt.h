// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

/** @brief Square root math policy, through SFPNONLINEAR's SQRT mode; shared by Dest and SrcS. */
struct SqrtMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in) { return sfpi::approx_sqrt(in); }
};

/** @brief Math of op::Sqrt on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Sqrt, LAYOUT> {
    using type = SqrtMath;
};

// Calculates SQRT for number of rows of output SFPU ops (Quasar = 2 rows)
template <bool APPROXIMATION_MODE>
inline void _calculate_sqrt_sfp_rows_() {
    TTI_SFPLOAD(
        p_sfpu::LREG0,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0,
        0);  // load from dest into lreg[0], uses ADDR_MOD_7 (set to all zeroes)

    TTI_SFPNONLINEAR(
        p_sfpu::LREG0,
        p_sfpu::LREG1,
        p_sfpnonlinear::SQRT_MODE);  // Read value from lreg[0], approximate sqrt, load back into lreg[1]

    // Store from lreg[1] into dest register
    TTI_SFPSTORE(p_sfpu::LREG1, 0, ADDR_MOD_7, 0, 0);
}

template <bool APPROXIMATION_MODE, int ITERATIONS = SFPU_ITERATIONS>
inline void _calculate_sqrt_() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        _calculate_sqrt_sfp_rows_<APPROXIMATION_MODE>();
        ckernel::math::_incr_counters_<0x0, 0x0, ckernel::math::SFP_ROWS, 0x0>();  // does the dest_reg++ (increments by
                                                                                   // 2 rows)
    }
}

// Whether BF16 DEST runs the generated sqrt kernel as one call over the whole tile.
inline constexpr bool sqrt_bf16_whole_tile = false;

template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    bool EN_32BIT_DEST /*maybe_unused*/,
    bool FAST_APPROX /*maybe_unused*/ = false>
inline void calculate_sqrt() {
    static_assert(FAST_APPROX == false, "Non-default FAST_APPROX (true) not supported in Quasar sqrt");
    _calculate_sqrt_<APPROXIMATION_MODE, ITERATIONS>();
}

template <bool APPROXIMATION_MODE /*maybe_unused*/>
void sqrt_init() {
    // Empty function kept for backwards compatibility
}

}  // namespace sfpu
}  // namespace ckernel

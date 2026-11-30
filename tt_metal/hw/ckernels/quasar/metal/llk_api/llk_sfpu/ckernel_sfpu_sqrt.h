// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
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

/**
 * @brief Square root of a Dest span in place.
 *
 * @tparam APPROXIMATION_MODE: accepted and ignored; SFPNONLINEAR has one SQRT mode.
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_sqrt_() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<SqrtMath, 1 /*ITERATIONS*/>(Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/**
 * @brief Square root of a Dest span in place; the compute-API entry of @ref _calculate_sqrt_.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    bool EN_32BIT_DEST /*maybe_unused*/,
    bool FAST_APPROX /*maybe_unused*/ = false,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_sqrt() {
    static_assert(FAST_APPROX == false, "Non-default FAST_APPROX (true) not supported in Quasar sqrt");
    _calculate_sqrt_<APPROXIMATION_MODE, ITERATIONS, LAYOUT>();
}

/** @brief SrcS square root op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using SqrtSrcs = SrcsUnary<SqrtMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

template <bool APPROXIMATION_MODE /*maybe_unused*/>
void sqrt_init() {
    // Empty function kept for backwards compatibility
}

}  // namespace sfpu
}  // namespace ckernel

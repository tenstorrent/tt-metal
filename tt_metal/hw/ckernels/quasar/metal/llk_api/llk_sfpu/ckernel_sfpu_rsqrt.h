// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

// Full-precision 1 / sqrt(x): the SQRT_23-bits algorithm (https://doi.org/10.1007/s11075-024-01932-7), ported from
// Blackhole. Reads the seed and the two refinement constants _init_rsqrt_ programs.
sfpi_inline sfpi::vFloat _sfpu_rsqrt_body_(const sfpi::vFloat x) {
    sfpi::vInt i = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i);

    sfpi::vFloat xy = x * y;
    sfpi::vFloat negative_y = -y;
    sfpi::vFloat c = negative_y * xy;
    sfpi::vFloat infinity = sfpi::sFloat16b(std::numeric_limits<float>::infinity());
    sfpi::vInt infinity_bits = sfpi::as<sfpi::vInt>(infinity);

    y = y * (sfpi::vConstFloatPrgm1 + c * (sfpi::vConstFloatPrgm2 + c));
    xy = x * y;
    negative_y = -y;
    sfpi::vFloat one_minus_xyy = 1.0f + (negative_y * xy);
    sfpi::vFloat half_y = sfpi::addexp(y, -1);
    sfpi::vInt x_bits = sfpi::as<sfpi::vInt>(x);
    sfpi::vInt infinity_minus_x_bits = infinity_bits - x_bits;

    // If x != inf and x != 0, refine with one Newton-Raphson step.
    v_if(infinity_minus_x_bits != 0 && x_bits != 0) { y = one_minus_xyy * half_y + y; }
    // Otherwise, if x = 0 then y = inf; if x = inf then y = 0.
    v_else { y = sfpi::as<sfpi::vFloat>(infinity_minus_x_bits); }
    v_endif;

    v_if(x < 0.0f) { y = std::numeric_limits<float>::quiet_NaN(); }
    v_endif;

    return y;
}

// Programs the seed (vConstIntPrgm0) and refinement constants (vConstFloatPrgm1/2) of the full-precision path.
template <bool APPROXIMATION_MODE>
inline void _init_rsqrt_() {
    if constexpr (!APPROXIMATION_MODE) {
        sfpi::vConstIntPrgm0 = 0x5f1110a0;
        sfpi::vConstFloatPrgm1 = 2.2825186f;
        sfpi::vConstFloatPrgm2 = 2.2533049f;
    }
}

/** @brief 1 / sqrt(x) math policy, shared by Dest and SrcS: full precision on a 32-bit register unless
 *         APPROXIMATION_MODE, else the hardware LUT alone (about 1 ULP in bf16). */
template <bool APPROXIMATION_MODE, bool EN_32BIT_DEST>
struct RsqrtMath {
    using value_type = sfpi::vFloat;

    static void init_op() { _init_rsqrt_<APPROXIMATION_MODE>(); }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat val) {
        if constexpr (!EN_32BIT_DEST || APPROXIMATION_MODE) {
            return sfpi::approx_recip(sfpi::approx_sqrt(val));
        } else {
            return _sfpu_rsqrt_body_(val);
        }
    }
};

/** @brief Math of op::Rsqrt on Dest and SrcS. */
template <bool APPROXIMATION_MODE, sfpi::DataLayout LAYOUT>
struct math_for<op::Rsqrt<APPROXIMATION_MODE>, LAYOUT> {
    using type = RsqrtMath<APPROXIMATION_MODE, LAYOUT == sfpi::DataLayout::F32>;
};

// 1 / sqrt(x) of a Dest span in place; template order as on Blackhole. Call rsqrt_init<APPROXIMATION_MODE> first.
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    bool EN_32BIT_DEST = false,
    bool FAST_APPROX /*maybe_unused*/ = false,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_rsqrt() {
    static_assert(!FAST_APPROX, "Non-default FAST_APPROX (true) not supported in Quasar rsqrt");
    SfpuDestOp<RsqrtMath<APPROXIMATION_MODE, EN_32BIT_DEST>, LAYOUT, ITERATIONS>::calculate();
}

// The init does not depend on the Dest width.
template <bool APPROXIMATION_MODE>
void rsqrt_init() {
    llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>();
    _init_rsqrt_<APPROXIMATION_MODE>();
}

}  // namespace sfpu
}  // namespace ckernel

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <type_traits>

#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

/** @brief Float negate math policy, shared by Dest and SrcS. */
struct NegativeMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) { return -x; }
};

// Float negate of a Dest span in place; only the shared SFPU init is needed. APPROXIMATION_MODE is ignored.
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_negative_() {
    SfpuDestOp<NegativeMath, LAYOUT, ITERATIONS>::calculate();
}

// Int32 negate math policy, shared by Dest and SrcS. SIGN_MAGNITUDE_FORMAT casts to 2's complement around the negate.
template <bool SIGN_MAGNITUDE_FORMAT = false>
struct NegativeIntMath {
    using value_type = sfpi::vInt;
    sfpi_inline static sfpi::vInt apply(sfpi::vInt val) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            val = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(val));
        }
        sfpi::vInt result = -val;
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

// Two's-complement Int32 negate of a Dest span in place; -INT_MIN wraps to INT_MIN.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_negative_int_() {
    SfpuDestOp<NegativeIntMath<>, sfpi::DataLayout::I32, ITERATIONS>::calculate();
}

// Math of op::Negative: float layouts negate a float, I32 a two's-complement Int32, SM32 a sign-magnitude one.
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Negative, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        NegativeIntMath<LAYOUT == sfpi::DataLayout::SM32>,
        std::conditional_t<std::is_same_v<layout_value_t<LAYOUT>, sfpi::vFloat>, NegativeMath, NoMath>>;
};

}  // namespace sfpu
}  // namespace ckernel

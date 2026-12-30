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

namespace ckernel {
namespace sfpu {

/** @brief Float negate math policy, shared by Dest and SrcS. */
struct NegativeMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) { return -x; }
};

// Element-wise negate for floats: out = -x. Identical to the Blackhole kernel: the plain sfpi store
// writes through the default (no-increment) address mode and dst_reg++ advances the Dest write
// counter by SFP_DESTREG_STRIDE (== SFP_ROWS == 2 on Quasar), so only the shared SFPU init is needed
// (no op-specific ADDR_MOD). There is no approximate variant (sign flip is exact), so
// APPROXIMATION_MODE is accepted for ABI parity but ignored.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_negative_() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = -val;
        sfpi::dst_reg++;
    }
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

// Element-wise negate for int32: out = -x (two's-complement negate, -INT_MIN wraps to INT_MIN), for the
// negative_tile_int32 path.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_negative_int_() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt val = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = -val;
        sfpi::dst_reg++;
    }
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

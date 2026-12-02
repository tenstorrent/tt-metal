// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

/** @brief Integer reverse-subtract math policy, out = b - a in two's complement; SIGN_MAGNITUDE_FORMAT (Int32 only)
 *         casts sign-magnitude operands and result around the subtract. Shared by Dest and SrcS. */
template <typename VALUE = sfpi::vInt, bool SIGN_MAGNITUDE_FORMAT = false>
struct RsubIntMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;
    sfpi_inline static VALUE apply(VALUE a, VALUE b) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
            b = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(b));
        }
        VALUE result = b - a;
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

/** @brief Math of op::RsubInt: I32 and U16 two's complement, SM32 sign-magnitude (SrcS Int32). */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::RsubInt, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::SM32,
        RsubIntMath<sfpi::vInt, true /*SIGN_MAGNITUDE_FORMAT*/>,
        std::conditional_t<
            LAYOUT == sfpi::DataLayout::I32,
            RsubIntMath<sfpi::vInt>,
            std::conditional_t<LAYOUT == sfpi::DataLayout::U16, RsubIntMath<sfpi::vUInt>, NoMath>>>;
};

// out = in1 - in0 over Dest tiles; UINT16 loads U16, the Int32 modes load raw I32 (two's complement).
template <bool APPROXIMATION_MODE, InstrModLoadStore INSTRUCTION_MODE, int ITERATIONS>
inline void calculate_rsub_int(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        is_valid_instruction_mode(INSTRUCTION_MODE), "INSTRUCTION_MODE must be one of: INT32_2S_COMP, INT32, UINT16.");
    constexpr sfpi::DataLayout layout =
        (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    SfpuDestOp<RsubIntMath<layout_value_t<layout>>, layout, ITERATIONS>::calculate(
        dst_index_in0, dst_index_in1, dst_index_out);
}

/** @brief Int32 reverse subtract from a scalar math policy, out = scalar - x in two's complement;
 *         SIGN_MAGNITUDE_FORMAT casts a sign-magnitude operand and result, the scalar stays two's complement. */
template <bool SIGN_MAGNITUDE_FORMAT = false>
struct RsubScalarIntMath {
    using value_type = sfpi::vInt;

    // The scalar, kept in a register across the rows.
    struct Setup {
        sfpi::vInt s;
    };

    // scalar: int32 scalar encoded as uint32.
    sfpi_inline static Setup setup(const std::uint32_t scalar) { return {static_cast<int>(scalar)}; }

    sfpi_inline static sfpi::vInt apply(const Setup& setup, sfpi::vInt a) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
        }
        sfpi::vInt result = setup.s - a;
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

/** @brief Math of op::RsubScalarInt: I32 two's complement, SM32 sign-magnitude (SrcS Int32); value: the scalar. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::RsubScalarInt, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::SM32,
        RsubScalarIntMath<true /*SIGN_MAGNITUDE_FORMAT*/>,
        std::conditional_t<LAYOUT == sfpi::DataLayout::I32, RsubScalarIntMath<>, NoMath>>;
};

// out = scalar - x of an Int32 (two's complement) Dest span in place.
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_rsub_scalar_int32(std::uint32_t scalar) {
    SfpuDestOp<RsubScalarIntMath<>, sfpi::DataLayout::I32, ITERATIONS>::calculate(scalar);
}

}  // namespace ckernel::sfpu

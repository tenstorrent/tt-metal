// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

// Sign-magnitude has no encoding for INT32_MIN (0x80000000 is -0 there).
constexpr std::uint32_t UNARY_MAX_MIN_INT32_MIN_BITS = 0x80000000u;

/** @brief Float max(x, value) or min(x, value) math policy, one SFPSWAP per row; shared by Dest and SrcS. */
template <bool IS_MAX_OP>
struct UnaryMaxMinFloatMath {
    using value_type = sfpi::vFloat;

    // The scalar, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat s;
    };

    // value: the scalar as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t value) { return {sfpi::as<sfpi::vFloat>(sfpi::vUInt(value))}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat x) {
        if constexpr (IS_MAX_OP) {
            return sfpi::max(x, setup.s);
        } else {
            return sfpi::min(x, setup.s);
        }
    }
};

// Int32 max(x, value) or min(x, value) math policy, one SFPSWAP per row; shared by Dest and SrcS.
// SIGN_MAGNITUDE_FORMAT: operand and result are sign-magnitude, cast to two's complement around the compare.
template <bool IS_MAX_OP, bool SIGN_MAGNITUDE_FORMAT = false>
struct UnaryMaxMinIntMath {
    using value_type = sfpi::vInt;

    // The scalar, kept in a register across the rows.
    struct Setup {
        sfpi::vInt s;
    };

    // value: the scalar as a two's-complement int32 (not INT32_MIN with SIGN_MAGNITUDE_FORMAT).
    sfpi_inline static Setup setup(const std::uint32_t value) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            LLK_ASSERT(
                value != UNARY_MAX_MIN_INT32_MIN_BITS,
                "calculate_unary_max_min: INT32_MIN has no sign-magnitude encoding");
        }
        return {static_cast<std::int32_t>(value)};
    }

    sfpi_inline static sfpi::vInt apply(const Setup& setup, sfpi::vInt x) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            x = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(x));
        }
        sfpi::vInt result;
        if constexpr (IS_MAX_OP) {
            result = sfpi::max(x, setup.s);
        } else {
            result = sfpi::min(x, setup.s);
        }
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

/** @brief Math of op::UnaryMax: float, I32 two's complement, SM32 sign-magnitude; value: fp32 bits or an int32. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::UnaryMax, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        UnaryMaxMinIntMath<true /*IS_MAX_OP*/, LAYOUT == sfpi::DataLayout::SM32>,
        UnaryMaxMinFloatMath<true /*IS_MAX_OP*/>>;
};

/** @brief Math of op::UnaryMin, as op::UnaryMax. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::UnaryMin, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        UnaryMaxMinIntMath<false /*IS_MAX_OP*/, LAYOUT == sfpi::DataLayout::SM32>,
        UnaryMaxMinFloatMath<false /*IS_MAX_OP*/>>;
};

// out = max(x, value) or min(x, value) over a Dest span, in place. FMT Int32 takes the integer path (value: a
// two's-complement int32), any float format the fp32 path (value: fp32 bits); LAYOUT applies to float FMT only.
// sfpi >= 7.83 picks the SFPSWAP compare from the vector type: fp32 for vFloat, two's-complement int32 for vInt.
// No SFPNOP after SFPSWAP: SFPSWAP always stalls the next SFPU instruction (TEN-4581).
template <
    bool IS_MAX_OP,
    DataFormat FMT,
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    bool SIGN_MAGNITUDE_FORMAT = false,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_unary_max_min(const std::uint32_t value) {
    static_assert(
        FMT == DataFormat::Float16 || FMT == DataFormat::Float16_b || FMT == DataFormat::Float32 ||
            FMT == DataFormat::Tf32 || FMT == DataFormat::MxFp8R || FMT == DataFormat::MxFp8P ||
            FMT == DataFormat::Int32,
        "Unsupported DataFormat for calculate_unary_max_min().");
    static_assert(!SIGN_MAGNITUDE_FORMAT || FMT == DataFormat::Int32, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");
    static_assert(LAYOUT == sfpi::DataLayout::Default || FMT != DataFormat::Int32, "LAYOUT applies to float FMT only.");

    if constexpr (FMT == DataFormat::Int32) {
        // The I32 layout loads and stores the word as it is; the math casts a sign-magnitude one.
        using Math = UnaryMaxMinIntMath<IS_MAX_OP, SIGN_MAGNITUDE_FORMAT>;
        SfpuDestOp<Math, sfpi::DataLayout::I32, ITERATIONS>::calculate(value);
    } else {
        SfpuDestOp<UnaryMaxMinFloatMath<IS_MAX_OP>, LAYOUT, ITERATIONS>::calculate(value);
    }
}

}  // namespace sfpu
}  // namespace ckernel

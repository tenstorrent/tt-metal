// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel {
namespace sfpu {

inline void left_shift_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// Left shift by a scalar amount math policy; an amount >= 32 gives 0. SIGN_MAGNITUDE_FORMAT: sign-magnitude Int32.
template <typename VALUE = sfpi::vInt, bool SIGN_MAGNITUDE_FORMAT = false>
struct LeftShiftMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;

    // Scalars, not registers: the amount is each row's shift immediate. With a bool member the pair stays on the stack.
    struct Setup {
        unsigned out_of_range;
        unsigned amt;
    };

    sfpi_inline static Setup setup(const std::uint32_t shift_amt) {
        // SFPI overloads both `vInt << unsigned` and `vUInt << unsigned`, so the shift amount's type is
        // independent of the element type being shifted. Cast to a 32-bit `unsigned` so shift is chosen exactly.
        return {shift_amt >= 32, static_cast<unsigned>(shift_amt)};
    }

    sfpi_inline static VALUE apply(const Setup& setup, VALUE v) {
        if constexpr (std::is_same_v<VALUE, sfpi::vUInt>) {
            return setup.out_of_range ? sfpi::vUInt(0u) : (v << setup.amt);
        } else if constexpr (SIGN_MAGNITUDE_FORMAT) {
            // 0 is the same word in both encodings: only a shifted value takes the casts.
            if (setup.out_of_range) {
                return sfpi::vInt(0);
            }
            v = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(v));
            return sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(v << setup.amt));
        } else {
            return setup.out_of_range ? sfpi::vInt(0) : (v << setup.amt);
        }
    }
};

// Left shift by an immediate scalar amount. If shift amount is >= 32, the result is 0.
template <bool APPROXIMATION_MODE, DataFormat DATA_FORMAT = DataFormat::Int32, int ITERATIONS = 8>
inline void calculate_left_shift(const uint shift_amt) {
    // Quasar has no UInt32 data format, so only Int32 and UInt16 remain.
    static_assert(
        DATA_FORMAT == DataFormat::Int32 || DATA_FORMAT == DataFormat::UInt16,
        "Unsupported data format for shift operation. Supported data formats are: Int32, UInt16");
    const bool out_of_range = shift_amt >= 32;
    // SFPI overloads both `vInt << unsigned` and `vUInt << unsigned`, so the shift amount's type is
    // independent of the element type being shifted. Cast to a 32-bit `unsigned` so shift is chosen exactly.
    const unsigned amt = static_cast<unsigned>(shift_amt);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        if constexpr (DATA_FORMAT == DataFormat::UInt16) {
            sfpi::vUInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>();
            sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>() = out_of_range ? sfpi::vUInt(0u) : (v << amt);
        } else {
            sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = out_of_range ? sfpi::vInt(0) : (v << amt);
        }
        sfpi::dst_reg++;
    }
}

/** @brief Math of op::LeftShift: I32 two's complement, SM32 sign-magnitude, U16; value: the shift amount. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::LeftShift, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        LeftShiftMath<sfpi::vInt, LAYOUT == sfpi::DataLayout::SM32>,
        std::conditional_t<LAYOUT == sfpi::DataLayout::U16, LeftShiftMath<sfpi::vUInt>, NoMath>>;
};

inline void right_shift_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// Right shift by a scalar amount math policy: arithmetic if signed, logical if unsigned; an amount >= 32 shifts by 31.
template <typename VALUE = sfpi::vInt, bool SIGN_MAGNITUDE_FORMAT = false>
struct RightShiftMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;

    // Scalars, not registers: the shift immediate and the sign-fill mask of a negative operand.
    struct Setup {
        unsigned eff;
        unsigned sign_mask;
    };

    sfpi_inline static Setup setup(const std::uint32_t shift_amt) {
        // SFPI overloads both `vInt << unsigned` and `vUInt << unsigned`, so the shift amount's type is
        // independent of the element type being shifted. Cast to a 32-bit `unsigned` so shift is chosen exactly.
        const unsigned eff = (shift_amt >= 32) ? 31u : static_cast<unsigned>(shift_amt);
        const unsigned sign_mask = (eff > 0) ? (~0u << (32 - eff)) : 0u;
        return {eff, sign_mask};
    }

    sfpi_inline static VALUE apply(const Setup& setup, VALUE v) {
        if constexpr (std::is_same_v<VALUE, sfpi::vUInt>) {
            return v >> setup.eff;
        } else {
            if constexpr (SIGN_MAGNITUDE_FORMAT) {
                v = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(v));
            }
            sfpi::vUInt res = sfpi::as<sfpi::vUInt>(v) >> setup.eff;
            v_if(v < 0) { res = res | setup.sign_mask; }
            v_endif;
            if constexpr (SIGN_MAGNITUDE_FORMAT) {
                return sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(sfpi::as<sfpi::vInt>(res)));
            } else {
                return sfpi::as<sfpi::vInt>(res);
            }
        }
    }
};

// Right shift by an immediate scalar amount. Signed data uses an arithmetic
// shift; unsigned data uses a logical shift.
// A shift amount >= 32 saturates to 31.
template <bool APPROXIMATION_MODE, DataFormat DATA_FORMAT = DataFormat::Int32, int ITERATIONS = 8>
inline void calculate_right_shift(const uint shift_amt) {
    // Quasar has no UInt32 data format, so only Int32 and UInt16 remain.
    static_assert(
        DATA_FORMAT == DataFormat::Int32 || DATA_FORMAT == DataFormat::UInt16,
        "Unsupported data format for shift operation. Supported data formats are: Int32, UInt16");
    // SFPI overloads both `vInt << unsigned` and `vUInt << unsigned`, so the shift amount's type is
    // independent of the element type being shifted. Cast to a 32-bit `unsigned` so shift is chosen exactly.
    const unsigned eff = (shift_amt >= 32) ? 31u : static_cast<unsigned>(shift_amt);
    const unsigned sign_mask = (eff > 0) ? (~0u << (32 - eff)) : 0u;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        if constexpr (DATA_FORMAT == DataFormat::UInt16) {
            sfpi::vUInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>();
            sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>() = v >> eff;
        } else {
            sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
            sfpi::vUInt res = sfpi::as<sfpi::vUInt>(v) >> eff;
            if constexpr (DATA_FORMAT == DataFormat::Int32) {
                v_if(v < 0) { res = res | sign_mask; }
                v_endif;
            }
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = sfpi::as<sfpi::vInt>(res);
        }
        sfpi::dst_reg++;
    }
}

/** @brief Math of op::RightShift: I32 two's complement, SM32 sign-magnitude, U16; value: the shift amount. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::RightShift, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        RightShiftMath<sfpi::vInt, LAYOUT == sfpi::DataLayout::SM32>,
        std::conditional_t<LAYOUT == sfpi::DataLayout::U16, RightShiftMath<sfpi::vUInt>, NoMath>>;
};

}  // namespace sfpu
}  // namespace ckernel

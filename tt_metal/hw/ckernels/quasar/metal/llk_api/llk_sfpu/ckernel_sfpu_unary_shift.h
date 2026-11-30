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
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

inline void left_shift_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/**
 * @brief Left shift by a scalar amount math policy; an amount >= 32 gives 0. Shared by Dest and SrcS.
 *
 * @tparam VALUE: sfpi::vInt for the I32 layout, sfpi::vUInt for U16.
 * @tparam SIGN_MAGNITUDE_FORMAT: The operand and the result are sign-magnitude; cast to 2's complement around the
 *         shift. Int32 only.
 */
template <typename VALUE = sfpi::vInt, bool SIGN_MAGNITUDE_FORMAT = false>
struct LeftShiftMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;

    // Scalars, not registers: the amount is the immediate of each row's shift. Both are 32-bit: with a bool
    // member the compiler keeps the pair on the stack.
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
inline void calculate_left_shift(const std::uint32_t shift_amt) {
    // Quasar has no UInt32 data format, so only Int32 and UInt16 remain.
    static_assert(
        DATA_FORMAT == DataFormat::Int32 || DATA_FORMAT == DataFormat::UInt16,
        "Unsupported data format for shift operation. Supported data formats are: Int32, UInt16");
    constexpr sfpi::DataLayout layout =
        (DATA_FORMAT == DataFormat::UInt16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    using vType = std::conditional_t<layout == sfpi::DataLayout::U16, sfpi::vUInt, sfpi::vInt>;
    using Math = LeftShiftMath<vType>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, vType>>;
    const auto setup = math_setup<Math>(shift_amt);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/**
 * @brief SrcS Int32 left shift by a scalar amount op type, run(num_tiles, shift_amt); SrcS holds sign-magnitude
 *        Int32. Sfpi only.
 */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using LeftShiftSrcs = SrcsUnary<
    LeftShiftMath<sfpi::vInt, true /*SIGN_MAGNITUDE_FORMAT*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

inline void right_shift_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/**
 * @brief Right shift by a scalar amount math policy: arithmetic for signed data, logical for unsigned; an amount
 * >= 32 saturates to 31. Shared by Dest and SrcS.
 *
 * @tparam VALUE: sfpi::vInt for the I32 layout, sfpi::vUInt for U16.
 * @tparam SIGN_MAGNITUDE_FORMAT: The operand and the result are sign-magnitude; cast to 2's complement around the
 *         shift. Int32 only.
 */
template <typename VALUE = sfpi::vInt, bool SIGN_MAGNITUDE_FORMAT = false>
struct RightShiftMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;

    // Scalars, not registers: the amount is the immediate of each row's shift, the mask the sign fill of a
    // negative operand.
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
inline void calculate_right_shift(const std::uint32_t shift_amt) {
    // Quasar has no UInt32 data format, so only Int32 and UInt16 remain.
    static_assert(
        DATA_FORMAT == DataFormat::Int32 || DATA_FORMAT == DataFormat::UInt16,
        "Unsupported data format for shift operation. Supported data formats are: Int32, UInt16");
    constexpr sfpi::DataLayout layout =
        (DATA_FORMAT == DataFormat::UInt16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    using vType = std::conditional_t<layout == sfpi::DataLayout::U16, sfpi::vUInt, sfpi::vInt>;
    using Math = RightShiftMath<vType>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, vType>>;
    const auto setup = math_setup<Math>(shift_amt);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/**
 * @brief SrcS Int32 arithmetic right shift by a scalar amount op type, run(num_tiles, shift_amt); SrcS holds
 *        sign-magnitude Int32. Sfpi only.
 */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using RightShiftSrcs = SrcsUnary<
    RightShiftMath<sfpi::vInt, true /*SIGN_MAGNITUDE_FORMAT*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
